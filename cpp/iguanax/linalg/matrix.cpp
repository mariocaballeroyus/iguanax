/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/linalg/matrix.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "iguanax/dofs/index_map.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
Matrix::Matrix(const FunctionSpace<d>& rows, const FunctionSpace<d>& columns)
    : comm_(MPI_COMM_NULL),
      mat_(nullptr),
      diagonal_(nullptr),
      off_diagonal_(nullptr),
      diagonal_values_(nullptr),
      off_diagonal_values_(nullptr)
{
    // The answer is the same on every rank, so that all of them throw alike
    if (!rows.has_elements_of(columns)) {
        throw std::invalid_argument(
            "Matrix: "
            "the two spaces must have the same elements");
    }

    const IndexMap& row_map = rows.index_map();
    const IndexMap& column_map = columns.index_map();

    // The communicator of the matrix is that of its rows: that of the
    // columns has the same ranks in the same order
    comm_ = row_map.comm();

    // Sizes as PETSc takes them, which may be narrower
    PetscInt num_owned_rows = 0;
    PetscInt num_owned_columns = 0;
    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscInt num_local_rows = 0;
    PetscInt num_local_columns = 0;
    PetscInt first_row = 0;
    PetscCallAbort(comm_, PetscIntCast(row_map.num_owned(), &num_owned_rows));
    PetscCallAbort(comm_,
                   PetscIntCast(column_map.num_owned(), &num_owned_columns));
    PetscCallAbort(comm_, PetscIntCast(row_map.num_global(), &num_rows));
    PetscCallAbort(comm_, PetscIntCast(column_map.num_global(), &num_columns));
    PetscCallAbort(comm_, PetscIntCast(row_map.num_local(), &num_local_rows));
    PetscCallAbort(comm_,
                   PetscIntCast(column_map.num_local(), &num_local_columns));
    PetscCallAbort(comm_, PetscIntCast(row_map.owned_range()[0], &first_row));

    // Local indices of rows and columns go to their global indices, which
    // fit since the sizes do
    const std::span<const std::int64_t> row_global = row_map.local_to_global();
    const std::span<const std::int64_t> column_global =
        column_map.local_to_global();
    std::vector<PetscInt> global(row_global.size());
    ISLocalToGlobalMapping row_mapping = nullptr;
    ISLocalToGlobalMapping column_mapping = nullptr;

    for (std::size_t l = 0; l < row_global.size(); ++l) {
        global[l] = static_cast<PetscInt>(row_global[l]);
    }

    PetscCallAbort(comm_, ISLocalToGlobalMappingCreate(
                              comm_, 1, num_local_rows, global.data(),
                              PETSC_COPY_VALUES, &row_mapping));

    global.resize(column_global.size());

    for (std::size_t l = 0; l < column_global.size(); ++l) {
        global[l] = static_cast<PetscInt>(column_global[l]);
    }

    PetscCallAbort(comm_, ISLocalToGlobalMappingCreate(
                              comm_, 1, num_local_columns, global.data(),
                              PETSC_COPY_VALUES, &column_mapping));

    // Nonzeros of every row that the rank owns: those of its stencil in the
    // columns that the rank owns, and those in the other columns, as PETSc
    // preallocates
    const std::array<std::int64_t, 2> owned_columns = column_map.owned_range();
    std::vector<PetscInt> diagonal(row_map.num_owned());
    std::vector<PetscInt> off_diagonal(row_map.num_owned());
    std::vector<std::int64_t> stencil;

    // Loop over the rows r that the rank owns
    for (std::int32_t r = 0; r < row_map.num_owned(); ++r) {
        rows.stencil_of(r, columns, {}, stencil);

        PetscInt num_own = 0;

        // Loop over the columns of the stencil
        for (const std::int64_t column : stencil) {
            if (column >= owned_columns[0] && column < owned_columns[1]) {
                ++num_own;
            }
        }

        diagonal[r] = num_own;
        off_diagonal[r] = static_cast<PetscInt>(stencil.size()) - num_own;
    }

    PetscCallAbort(comm_, MatCreate(comm_, &mat_));
    PetscCallAbort(comm_, MatSetSizes(mat_, num_owned_rows, num_owned_columns,
                                      num_rows, num_columns));
    PetscCallAbort(comm_, MatSetType(mat_, MATAIJ));
    PetscCallAbort(comm_, MatSetFromOptions(mat_));
    PetscCallAbort(comm_, MatXAIJSetPreallocation(mat_, 1, diagonal.data(),
                                                  off_diagonal.data(), nullptr,
                                                  nullptr));
    PetscCallAbort(
        comm_, MatSetLocalToGlobalMapping(mat_, row_mapping, column_mapping));

    // A zero in every nonzero, so that the pattern is complete whatever is
    // assembled first
    std::vector<PetscInt> columns_of_row;
    std::vector<PetscScalar> zeros;

    // Loop over the rows r that the rank owns
    for (std::int32_t r = 0; r < row_map.num_owned(); ++r) {
        rows.stencil_of(r, columns, {}, stencil);

        assert(off_diagonal[r] > 0 || std::ranges::is_sorted(stencil));

        columns_of_row.resize(stencil.size());
        zeros.assign(stencil.size(), 0.0);

        for (std::size_t c = 0; c < stencil.size(); ++c) {
            columns_of_row[c] = static_cast<PetscInt>(stencil[c]);
        }

        const PetscInt row = first_row + r;

        PetscCallAbort(
            comm_,
            MatSetValues(mat_, 1, &row, static_cast<PetscInt>(stencil.size()),
                         columns_of_row.data(), zeros.data(), INSERT_VALUES));
    }

    PetscCallAbort(comm_, MatAssemblyBegin(mat_, MAT_FINAL_ASSEMBLY));
    PetscCallAbort(comm_, MatAssemblyEnd(mat_, MAT_FINAL_ASSEMBLY));

    // From now on PETSc refuses any other nonzero, and keeps every one in
    // its place when rows are zeroed, as MatrixBlock::add_row() relies on
    PetscCallAbort(
        comm_, MatSetOption(mat_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));
    PetscCallAbort(comm_,
                   MatSetOption(mat_, MAT_KEEP_NONZERO_PATTERN, PETSC_TRUE));

    // Blocks of values are read column by column, as Eigen stores them
    PetscCallAbort(comm_, MatSetOption(mat_, MAT_ROW_ORIENTED, PETSC_FALSE));

    // The matrix keeps its own references to the mappings
    PetscCallAbort(comm_, ISLocalToGlobalMappingDestroy(&row_mapping));
    PetscCallAbort(comm_, ISLocalToGlobalMappingDestroy(&column_mapping));

    // Whole rows are written to the two blocks of an AIJ matrix, which on a
    // single rank is its own diagonal block
    PetscBool is_sequential = PETSC_FALSE;
    PetscBool is_distributed = PETSC_FALSE;
    const PetscInt* ghost_columns = nullptr;
    PetscInt num_ghost_columns = 0;
    PetscCallAbort(comm_,
                   PetscObjectTypeCompare(reinterpret_cast<PetscObject>(mat_),
                                          MATSEQAIJ, &is_sequential));
    PetscCallAbort(comm_,
                   PetscObjectTypeCompare(reinterpret_cast<PetscObject>(mat_),
                                          MATMPIAIJ, &is_distributed));

    if (is_sequential) {
        diagonal_ = mat_;
    }
    else if (is_distributed) {
        PetscCallAbort(comm_,
                       MatMPIAIJGetSeqAIJ(mat_, &diagonal_, &off_diagonal_,
                                          &ghost_columns));
        PetscCallAbort(comm_,
                       MatGetSize(off_diagonal_, nullptr, &num_ghost_columns));
    }

    places_begin_.resize(row_map.num_owned() + 1);

    // Nonzeros of every row, and of the rows that have some in the columns
    // of other ranks
    std::size_t num_nonzeros = 0;
    std::size_t num_places = 0;

    for (std::int32_t r = 0; r < row_map.num_owned(); ++r) {
        num_nonzeros += diagonal[r] + off_diagonal[r];

        if (off_diagonal[r] > 0) {
            num_places += diagonal[r] + off_diagonal[r];
        }
    }

    if (diagonal_ == nullptr) {
        // A matrix of another type takes its rows through PETSc, which
        // needs their global columns
        columns_.reserve(num_nonzeros);

        for (std::int32_t r = 0; r < row_map.num_owned(); ++r) {
            rows.stencil_of(r, columns, {}, stencil);

            places_begin_[r] = std::ssize(columns_);

            for (const std::int64_t column : stencil) {
                columns_.push_back(static_cast<PetscInt>(column));
            }
        }

        places_begin_[row_map.num_owned()] = std::ssize(columns_);
    }
    else {
        // First nonzero of every row and column of every nonzero, in each
        // block
        PetscInt num_block_rows = 0;
        PetscBool done = PETSC_FALSE;
        const PetscInt* diagonal_starts = nullptr;
        const PetscInt* diagonal_columns = nullptr;
        const PetscInt* off_diagonal_starts = nullptr;
        const PetscInt* off_diagonal_columns = nullptr;
        PetscCallAbort(comm_,
                       MatGetRowIJ(diagonal_, 0, PETSC_FALSE, PETSC_FALSE,
                                   &num_block_rows, &diagonal_starts,
                                   &diagonal_columns, &done));

        if (off_diagonal_ != nullptr) {
            PetscCallAbort(comm_, MatGetRowIJ(off_diagonal_, 0, PETSC_FALSE,
                                              PETSC_FALSE, &num_block_rows,
                                              &off_diagonal_starts,
                                              &off_diagonal_columns, &done));
        }

        diagonal_begin_.assign(diagonal_starts,
                               diagonal_starts + row_map.num_owned() + 1);
        places_.reserve(num_places);

        // PETSc sorts the columns of a row in each block, and the columns
        // of a stencil that one rank owns increase along it. So a row whose
        // columns the rank owns lies in the diagonal block in the order of
        // its stencil, and the others need the place of each nonzero

        // Loop over the rows r that the rank owns
        for (std::int32_t r = 0; r < row_map.num_owned(); ++r) {
            assert(diagonal_starts[r + 1] - diagonal_starts[r] == diagonal[r]);

            places_begin_[r] = std::ssize(places_);

            if (off_diagonal[r] > 0) {
                rows.stencil_of(r, columns, {}, stencil);

                // Columns of the row in each block. Those of the diagonal
                // one are met in order, and those of the off-diagonal one
                // mostly: the place after the last one found is tried
                // before searching
                const PetscInt* const first_ghost =
                    off_diagonal_columns + off_diagonal_starts[r];
                const PetscInt* const last_ghost =
                    off_diagonal_columns + off_diagonal_starts[r + 1];
                const PetscInt* place = diagonal_columns + diagonal_starts[r];
                const PetscInt* ghost_place = first_ghost;

                // Loop over the columns of the stencil
                for (const std::int64_t column : stencil) {
                    if (column >= owned_columns[0]
                        && column < owned_columns[1]) {
                        // The diagonal block numbers its columns from the
                        // first one that the rank owns
                        assert(*place == column - owned_columns[0]);

                        places_.push_back(
                            static_cast<PetscInt>(place - diagonal_columns));
                        ++place;
                    }
                    else {
                        // The off-diagonal block numbers the columns it
                        // holds in increasing order of their global indices
                        if (ghost_place == last_ghost
                            || ghost_columns[*ghost_place] != column) {
                            const PetscInt* const ghost = std::lower_bound(
                                ghost_columns,
                                ghost_columns + num_ghost_columns, column);

                            ghost_place = std::lower_bound(
                                first_ghost, last_ghost, ghost - ghost_columns);
                        }

                        assert(ghost_place != last_ghost
                               && ghost_columns[*ghost_place] == column);

                        places_.push_back(
                            -static_cast<PetscInt>(ghost_place
                                                   - off_diagonal_columns)
                            - 1);
                        ++ghost_place;
                    }
                }
            }
        }

        places_begin_[row_map.num_owned()] = std::ssize(places_);

        if (off_diagonal_ != nullptr) {
            PetscCallAbort(comm_,
                           MatRestoreRowIJ(off_diagonal_, 0, PETSC_FALSE,
                                           PETSC_FALSE, &num_block_rows,
                                           &off_diagonal_starts,
                                           &off_diagonal_columns, &done));
        }

        PetscCallAbort(comm_,
                       MatRestoreRowIJ(diagonal_, 0, PETSC_FALSE, PETSC_FALSE,
                                       &num_block_rows, &diagonal_starts,
                                       &diagonal_columns, &done));
    }
}

Matrix::~Matrix()
{
    // The values that MatrixBlock::add_row() holds go back to PETSc
    if (diagonal_values_ != nullptr) {
        PetscCallAbort(comm_,
                       MatSeqAIJRestoreArray(diagonal_, &diagonal_values_));

        if (off_diagonal_ != nullptr) {
            PetscCallAbort(comm_, MatSeqAIJRestoreArray(off_diagonal_,
                                                        &off_diagonal_values_));
        }
    }

    PetscCallAbort(comm_, MatDestroy(&mat_));
}

void Matrix::finalize()
{
    // The values that MatrixBlock::add_row() holds go back to PETSc
    if (diagonal_values_ != nullptr) {
        PetscCallAbort(comm_,
                       MatSeqAIJRestoreArray(diagonal_, &diagonal_values_));

        if (off_diagonal_ != nullptr) {
            PetscCallAbort(comm_, MatSeqAIJRestoreArray(off_diagonal_,
                                                        &off_diagonal_values_));
        }
    }

    PetscCallAbort(comm_, MatAssemblyBegin(mat_, MAT_FINAL_ASSEMBLY));
    PetscCallAbort(comm_, MatAssemblyEnd(mat_, MAT_FINAL_ASSEMBLY));
}

MatrixBlock::MatrixBlock(Matrix& matrix)
    : matrix_(&matrix), num_rows_(0), num_columns_(0)
{
    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscCallAbort(matrix.comm_,
                   MatGetSize(matrix.mat_, &num_rows, &num_columns));

    num_rows_ = num_rows;
    num_columns_ = num_columns;
}

void MatrixBlock::add(std::span<const std::int32_t> rows,
                      std::span<const std::int32_t> columns,
                      const Eigen::MatrixXd& values)
{
    assert(values.rows() == std::ssize(rows));
    assert(values.cols() == std::ssize(columns));

    Matrix& matrix = *matrix_;

    // Local indices as PETSc takes them, the rows and then the columns
    std::vector<PetscInt>& indices = matrix.indices_;
    indices.resize(rows.size() + columns.size());
    std::ranges::copy(rows, indices.begin());
    std::ranges::copy(columns, indices.begin() + std::ssize(rows));

    const PetscInt num_rows = static_cast<PetscInt>(rows.size());
    const PetscInt num_columns = static_cast<PetscInt>(columns.size());

    // PETSc adds to the rows that the rank owns and keeps the others
    PetscCallAbort(matrix.comm_,
                   MatSetValuesLocal(matrix.mat_, num_rows, indices.data(),
                                     num_columns, indices.data() + num_rows,
                                     values.data(), ADD_VALUES));
}

void MatrixBlock::add_row(std::int32_t row, std::span<const double> values)
{
    Matrix& matrix = *matrix_;

    const std::size_t r = static_cast<std::size_t>(row);
    const std::int64_t first_place = matrix.places_begin_[r];

    if (matrix.diagonal_ == nullptr) {
        // A matrix of another type takes the row through PETSc, with the
        // global columns of its stencil
        assert(std::ssize(values) == matrix.places_begin_[r + 1] - first_place);

        PetscInt first_row = 0;
        PetscCallAbort(matrix.comm_,
                       MatGetOwnershipRange(matrix.mat_, &first_row, nullptr));

        const PetscInt global_row = first_row + row;
        const PetscInt num_columns = static_cast<PetscInt>(values.size());

        PetscCallAbort(matrix.comm_,
                       MatSetValues(matrix.mat_, 1, &global_row, num_columns,
                                    matrix.columns_.data() + first_place,
                                    values.data(), ADD_VALUES));

        return;
    }

    // The values of the two blocks are taken from PETSc at the first row
    // added, and go back to it in Matrix::finalize()
    if (matrix.diagonal_values_ == nullptr) {
        PetscCallAbort(
            matrix.comm_,
            MatSeqAIJGetArray(matrix.diagonal_, &matrix.diagonal_values_));

        if (matrix.off_diagonal_ != nullptr) {
            PetscCallAbort(matrix.comm_,
                           MatSeqAIJGetArray(matrix.off_diagonal_,
                                             &matrix.off_diagonal_values_));
        }
    }

    if (first_place == matrix.places_begin_[r + 1]) {
        // The nonzeros of the row follow one another in the diagonal block,
        // in the order of its stencil
        assert(std::ssize(values)
               == matrix.diagonal_begin_[r + 1] - matrix.diagonal_begin_[r]);

        PetscScalar* const nonzeros =
            matrix.diagonal_values_ + matrix.diagonal_begin_[r];

        for (std::size_t c = 0; c < values.size(); ++c) {
            nonzeros[c] += values[c];
        }
    }
    else {
        assert(std::ssize(values) == matrix.places_begin_[r + 1] - first_place);

        const PetscInt* const places = matrix.places_.data() + first_place;
        PetscScalar* const diagonal_values = matrix.diagonal_values_;
        PetscScalar* const off_diagonal_values = matrix.off_diagonal_values_;

        // Loop over the columns c of the stencil, each with the place of
        // its nonzero in one of the two blocks
        for (std::size_t c = 0; c < values.size(); ++c) {
            if (places[c] >= 0) {
                diagonal_values[places[c]] += values[c];
            }
            else {
                off_diagonal_values[-(places[c] + 1)] += values[c];
            }
        }
    }
}

template Matrix::Matrix(const FunctionSpace<1>&, const FunctionSpace<1>&);
template Matrix::Matrix(const FunctionSpace<2>&, const FunctionSpace<2>&);
template Matrix::Matrix(const FunctionSpace<3>&, const FunctionSpace<3>&);

} // namespace iguanax

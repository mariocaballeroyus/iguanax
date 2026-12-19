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
#include <vector>

#include <Eigen/Core>

#include "iguanax/dofs/index_map.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
Matrix::Matrix(const FunctionPartition<d>& rows,
               const FunctionPartition<d>& columns)
    : comm_(MPI_COMM_NULL), mat_(nullptr)
{
    const IndexMap row_map = rows.index_map();
    const IndexMap column_map = columns.index_map();

    // The communicator of the matrix is that of its index maps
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
        rows.stencil_of(r, columns, stencil);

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
        rows.stencil_of(r, columns, stencil);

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

    // From now on PETSc refuses any other nonzero
    PetscCallAbort(
        comm_, MatSetOption(mat_, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));

    // Blocks of values are read column by column, as Eigen stores them
    PetscCallAbort(comm_, MatSetOption(mat_, MAT_ROW_ORIENTED, PETSC_FALSE));

    // The matrix keeps its own references to the mappings
    PetscCallAbort(comm_, ISLocalToGlobalMappingDestroy(&row_mapping));
    PetscCallAbort(comm_, ISLocalToGlobalMappingDestroy(&column_mapping));
}

Matrix::~Matrix()
{
    PetscCallAbort(comm_, MatDestroy(&mat_));
}

void Matrix::add(std::span<const std::int32_t> rows,
                 std::span<const std::int32_t> columns,
                 const Eigen::MatrixXd& values)
{
    assert(values.rows() == std::ssize(rows));
    assert(values.cols() == std::ssize(columns));

    // Local indices as PETSc takes them, the rows and then the columns
    indices_.resize(rows.size() + columns.size());
    std::ranges::copy(rows, indices_.begin());
    std::ranges::copy(columns, indices_.begin() + std::ssize(rows));

    const PetscInt num_rows = static_cast<PetscInt>(rows.size());
    const PetscInt num_columns = static_cast<PetscInt>(columns.size());

    // PETSc adds to the rows that the rank owns and keeps the others
    PetscCallAbort(comm_,
                   MatSetValuesLocal(mat_, num_rows, indices_.data(),
                                     num_columns, indices_.data() + num_rows,
                                     values.data(), ADD_VALUES));
}

void Matrix::finalize()
{
    PetscCallAbort(comm_, MatAssemblyBegin(mat_, MAT_FINAL_ASSEMBLY));
    PetscCallAbort(comm_, MatAssemblyEnd(mat_, MAT_FINAL_ASSEMBLY));
}

template Matrix::Matrix(const FunctionPartition<1>&,
                        const FunctionPartition<1>&);
template Matrix::Matrix(const FunctionPartition<2>&,
                        const FunctionPartition<2>&);
template Matrix::Matrix(const FunctionPartition<3>&,
                        const FunctionPartition<3>&);

} // namespace iguanax

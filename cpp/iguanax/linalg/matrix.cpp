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
#include "iguanax/dofs/pattern.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
Matrix::Matrix(const FunctionSpace<d>& rows,
               const FunctionSpace<d>& columns,
               Pattern pattern)
    : comm_(MPI_COMM_NULL),
      mat_(nullptr),
      pattern_(pattern),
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

    // One field each way, whose indices are those of the matrix, and one
    // block
    const FunctionSpace<d>* const row_field = &rows;
    const FunctionSpace<d>* const column_field = &columns;
    const std::span<const std::int64_t> no_shifts;
    const std::array<int, 2> pair{0, 0};

    create<d>(rows.index_map(), columns.index_map(), {&row_field, 1},
              {&column_field, 1}, {&no_shifts, 1}, {&pair, 1}, pattern);
}

template<int d> requires(d >= 1 && d <= 3)
Matrix::Matrix(const MixedFunctionSpace<d>& space,
               const std::vector<std::array<int, 2>>& coupled,
               Pattern pattern)
    : comm_(MPI_COMM_NULL),
      mat_(nullptr),
      pattern_(pattern),
      diagonal_(nullptr),
      off_diagonal_(nullptr),
      diagonal_values_(nullptr),
      off_diagonal_values_(nullptr)
{
    const int num_fields = space.num_fields();

    // The pairs by the field of their rows and then by that of their
    // columns, which is the order of the blocks
    std::vector<std::array<int, 2>> pairs = coupled;
    std::ranges::sort(pairs);

    // The pairs are the same on every rank, so that all of them throw alike
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto [f, g] = pairs[pair];

        if (f < 0 || f >= num_fields || g < 0 || g >= num_fields) {
            throw std::invalid_argument(
                "Matrix: "
                "the fields of a pair must be fields of the space");
        }

        if (pair > 0 && pairs[pair] == pairs[pair - 1]) {
            throw std::invalid_argument("Matrix: "
                                        "a pair of fields must be listed once");
        }
    }

    // The fields are those of the rows and of the columns alike
    std::vector<const FunctionSpace<d>*> fields(num_fields);
    std::vector<std::span<const std::int64_t>> shifts(num_fields);

    for (int f = 0; f < num_fields; ++f) {
        fields[f] = &space.field(f);
        shifts[f] = space.shifts_of(f);
    }

    create<d>(space.index_map(), space.index_map(), fields, fields, shifts,
              pairs, pattern);
}

template<int d> requires(d >= 1 && d <= 3)
void Matrix::create(const IndexMap& row_map,
                    const IndexMap& column_map,
                    std::span<const FunctionSpace<d>* const> row_fields,
                    std::span<const FunctionSpace<d>* const> column_fields,
                    std::span<const std::span<const std::int64_t>> shifts,
                    std::span<const std::array<int, 2>> coupled,
                    Pattern pattern)
{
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

    const std::size_t num_row_fields = row_fields.size();
    const std::size_t num_column_fields = column_fields.size();

    // First pair of each field of the rows, followed by their number: the
    // pairs of a field are its blocks, in the order of their columns
    std::vector<std::size_t> pairs_begin(num_row_fields + 1, 0);

    for (const std::array<int, 2>& pair : coupled) {
        ++pairs_begin[static_cast<std::size_t>(pair[0]) + 1];
    }

    for (std::size_t f = 0; f < num_row_fields; ++f) {
        pairs_begin[f + 1] += pairs_begin[f];
    }

    // The local functions of the fields follow one another in the index
    // map of the matrix, and so do the ones that the rank owns
    std::vector<std::int32_t> first_local_column(num_column_fields);
    std::int32_t num_local_before = 0;

    for (std::size_t g = 0; g < num_column_fields; ++g) {
        first_local_column[g] = num_local_before;
        num_local_before += column_fields[g]->index_map().num_local();
    }

    // A piece is a row that the rank owns with one of its blocks. The
    // pieces follow one another row after row, and in a row in the order
    // of its blocks
    blocks_.reserve(coupled.size());
    num_local_before = 0;

    std::int32_t num_owned_before = 0;
    std::int64_t num_pieces = 0;

    // Loop over the fields f of the rows
    for (std::size_t f = 0; f < num_row_fields; ++f) {
        const IndexMap& field_map = row_fields[f]->index_map();
        const std::size_t first_pair = pairs_begin[f];
        const std::size_t pairs_end = pairs_begin[f + 1];
        const std::int64_t num_pieces_per_row =
            static_cast<std::int64_t>(pairs_end - first_pair);

        // Loop over the pairs of field f
        for (std::size_t pair = first_pair; pair < pairs_end; ++pair) {
            const std::size_t g = static_cast<std::size_t>(coupled[pair][1]);

            blocks_.push_back(
                {.row_field = coupled[pair][0],
                 .column_field = coupled[pair][1],
                 .num_rows = field_map.num_global(),
                 .num_columns = column_fields[g]->index_map().num_global(),
                 .first_local_row = num_local_before,
                 .first_local_column = first_local_column[g],
                 .first_owned_row = num_owned_before,
                 .first_piece =
                     num_pieces + static_cast<std::int64_t>(pair - first_pair),
                 .num_pieces_per_row = num_pieces_per_row});
        }

        num_local_before += field_map.num_local();
        num_owned_before += field_map.num_owned();
        num_pieces += num_pieces_per_row * field_map.num_owned();
    }

    // Nonzeros of every piece: those of its stencil in the columns that
    // the rank owns, and those in the other columns. A column belongs to
    // the rank in the matrix when it does in the space of its field, so the
    // stencils need no shifts here. Those of a row add up to what PETSc
    // preallocates
    std::vector<PetscInt> piece_diagonal(num_pieces);
    std::vector<PetscInt> piece_off_diagonal(num_pieces);
    std::vector<PetscInt> diagonal(row_map.num_owned(), 0);
    std::vector<PetscInt> off_diagonal(row_map.num_owned(), 0);
    std::vector<std::int64_t> stencil;
    std::size_t piece = 0;
    std::size_t row = 0;

    // A whole row writes the nonzeros of the functions that share an
    // element with it, the first of its stencil. Their number over every
    // piece, and over the pieces that keep the place of each one: those
    // with columns of other ranks, and all of them when the matrix couples
    // the faces, whose other nonzeros lie among them
    const bool couples_faces = pattern == Pattern::faces;
    std::size_t num_shared_nonzeros = 0;
    std::size_t num_places = 0;

    // Loop over the fields f of the rows
    for (std::size_t f = 0; f < num_row_fields; ++f) {
        const std::int32_t num_owned = row_fields[f]->index_map().num_owned();
        const std::size_t first_pair = pairs_begin[f];
        const std::size_t pairs_end = pairs_begin[f + 1];

        // Loop over the rows r_f of field f that the rank owns
        for (std::int32_t r_f = 0; r_f < num_owned; ++r_f) {
            // Loop over the pairs of field f
            for (std::size_t pair = first_pair; pair < pairs_end; ++pair) {
                const FunctionSpace<d>& columns =
                    *column_fields[static_cast<std::size_t>(coupled[pair][1])];
                const std::array<std::int64_t, 2> owned =
                    columns.index_map().owned_range();

                const std::size_t num_shared = row_fields[f]->stencil_of(
                    r_f, columns, pattern, {}, stencil);

                PetscInt num_own = 0;

                // Loop over the columns of the stencil
                for (const std::int64_t column : stencil) {
                    if (column >= owned[0] && column < owned[1]) {
                        ++num_own;
                    }
                }

                const PetscInt num_others =
                    static_cast<PetscInt>(stencil.size()) - num_own;

                piece_diagonal[piece] = num_own;
                piece_off_diagonal[piece] = num_others;
                diagonal[row] += num_own;
                off_diagonal[row] += num_others;
                num_shared_nonzeros += num_shared;

                if (couples_faces || num_others > 0) {
                    num_places += num_shared;
                }

                ++piece;
            }

            ++row;
        }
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
    // assembled first. The columns of a row are the stencils of its
    // blocks, one after another, each with the shifts of its field
    std::vector<PetscInt> columns_of_row;
    std::vector<PetscScalar> zeros;

    piece = 0;
    row = 0;

    // Loop over the fields f of the rows
    for (std::size_t f = 0; f < num_row_fields; ++f) {
        const std::int32_t num_owned = row_fields[f]->index_map().num_owned();
        const std::size_t first_pair = pairs_begin[f];
        const std::size_t pairs_end = pairs_begin[f + 1];

        // Loop over the rows r_f of field f that the rank owns
        for (std::int32_t r_f = 0; r_f < num_owned; ++r_f) {
            columns_of_row.clear();

            // Loop over the pairs of field f
            for (std::size_t pair = first_pair; pair < pairs_end; ++pair) {
                const std::size_t g =
                    static_cast<std::size_t>(coupled[pair][1]);

                [[maybe_unused]] const std::size_t num_shared =
                    row_fields[f]->stencil_of(r_f, *column_fields[g], pattern,
                                              shifts[g], stencil);

                assert(piece_off_diagonal[piece] > 0
                       || std::ranges::is_sorted(
                           std::span(stencil).first(num_shared)));

                // Loop over the columns of the stencil
                for (const std::int64_t column : stencil) {
                    columns_of_row.push_back(static_cast<PetscInt>(column));
                }

                ++piece;
            }

            zeros.assign(columns_of_row.size(), 0.0);

            const PetscInt global_row = first_row + static_cast<PetscInt>(row);

            PetscCallAbort(
                comm_, MatSetValues(
                           mat_, 1, &global_row,
                           static_cast<PetscInt>(columns_of_row.size()),
                           columns_of_row.data(), zeros.data(), INSERT_VALUES));
            ++row;
        }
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

    places_begin_.resize(num_pieces + 1);

    piece = 0;
    row = 0;

    if (diagonal_ == nullptr) {
        // A matrix of another type takes its rows through PETSc, which
        // needs the global columns of the functions that share an element
        // with each
        columns_.reserve(num_shared_nonzeros);

        // Loop over the fields f of the rows
        for (std::size_t f = 0; f < num_row_fields; ++f) {
            const std::int32_t num_owned =
                row_fields[f]->index_map().num_owned();
            const std::size_t first_pair = pairs_begin[f];
            const std::size_t pairs_end = pairs_begin[f + 1];

            // Loop over the rows r_f of field f that the rank owns
            for (std::int32_t r_f = 0; r_f < num_owned; ++r_f) {
                // Loop over the pairs of field f
                for (std::size_t pair = first_pair; pair < pairs_end; ++pair) {
                    const std::size_t g =
                        static_cast<std::size_t>(coupled[pair][1]);

                    row_fields[f]->stencil_of(r_f, *column_fields[g],
                                              Pattern::elements, shifts[g],
                                              stencil);

                    places_begin_[piece] = std::ssize(columns_);

                    // Loop over the columns of the stencil
                    for (const std::int64_t column : stencil) {
                        columns_.push_back(static_cast<PetscInt>(column));
                    }

                    ++piece;
                }
            }
        }

        places_begin_[piece] = std::ssize(columns_);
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

        const std::array<std::int64_t, 2> owned_columns =
            column_map.owned_range();

        diagonal_begin_.resize(num_pieces + 1);
        places_.reserve(num_places);

        // PETSc sorts the columns of a row in each block. The columns that
        // the rank owns lie field after field, and those of the functions
        // that share an element with the row increase along their stencil.
        // So the nonzeros of a row in the diagonal block are those of its
        // pieces, one piece after another, each in the order of that
        // stencil, and only the pieces with columns of other ranks need
        // the place of each nonzero. When the matrix couples the faces,
        // the nonzeros of the other functions lie among them, so every
        // piece needs the places

        // Loop over the fields f of the rows
        for (std::size_t f = 0; f < num_row_fields; ++f) {
            const std::int32_t num_owned =
                row_fields[f]->index_map().num_owned();
            const std::size_t first_pair = pairs_begin[f];
            const std::size_t pairs_end = pairs_begin[f + 1];

            // Loop over the rows r_f of field f that the rank owns
            for (std::int32_t r_f = 0; r_f < num_owned; ++r_f) {
                assert(diagonal_starts[row + 1] - diagonal_starts[row]
                       == diagonal[row]);

                // Place in the diagonal block of the first nonzero of the
                // next piece of the row
                PetscInt diagonal_place = diagonal_starts[row];

                // Loop over the pairs of field f
                for (std::size_t pair = first_pair; pair < pairs_end; ++pair) {
                    diagonal_begin_[piece] = diagonal_place;
                    places_begin_[piece] = std::ssize(places_);

                    if (couples_faces || piece_off_diagonal[piece] > 0) {
                        const std::size_t g =
                            static_cast<std::size_t>(coupled[pair][1]);

                        row_fields[f]->stencil_of(r_f, *column_fields[g],
                                                  Pattern::elements, shifts[g],
                                                  stencil);

                        // Columns of the row in each block. Those of the
                        // diagonal one are met in order, and those of the
                        // off-diagonal one mostly: the place after the
                        // last one found is tried before searching. A
                        // single rank has no off-diagonal block
                        const bool has_ghosts = off_diagonal_ != nullptr;
                        const PetscInt* const first_ghost =
                            has_ghosts ? off_diagonal_columns
                                             + off_diagonal_starts[row]
                                       : nullptr;
                        const PetscInt* const last_ghost =
                            has_ghosts ? off_diagonal_columns
                                             + off_diagonal_starts[row + 1]
                                       : nullptr;
                        const PetscInt* place =
                            diagonal_columns + diagonal_place;
                        [[maybe_unused]] const PetscInt* const last_place =
                            place + piece_diagonal[piece];
                        const PetscInt* ghost_place = first_ghost;

                        // Loop over the columns of the stencil
                        for (const std::int64_t column : stencil) {
                            if (column >= owned_columns[0]
                                && column < owned_columns[1]) {
                                // The diagonal block numbers its columns
                                // from the first one that the rank owns
                                const PetscInt own_column =
                                    static_cast<PetscInt>(column
                                                          - owned_columns[0]);

                                assert(couples_faces || *place == own_column);

                                // The columns of the piece and those of the
                                // stencil both increase, so the ones across
                                // the faces that lie between are passed
                                while (*place != own_column) {
                                    ++place;

                                    assert(place != last_place);
                                }

                                places_.push_back(static_cast<PetscInt>(
                                    place - diagonal_columns));
                                ++place;
                            }
                            else {
                                // The off-diagonal block numbers the
                                // columns it holds in increasing order of
                                // their global indices
                                if (ghost_place == last_ghost
                                    || ghost_columns[*ghost_place] != column) {
                                    const PetscInt* const ghost =
                                        std::lower_bound(
                                            ghost_columns,
                                            ghost_columns + num_ghost_columns,
                                            column);

                                    ghost_place = std::lower_bound(
                                        first_ghost, last_ghost,
                                        ghost - ghost_columns);
                                }

                                assert(ghost_place != last_ghost
                                       && ghost_columns[*ghost_place]
                                              == column);

                                places_.push_back(
                                    -static_cast<PetscInt>(
                                        ghost_place - off_diagonal_columns)
                                    - 1);
                                ++ghost_place;
                            }
                        }
                    }

                    diagonal_place += piece_diagonal[piece];
                    ++piece;
                }

                ++row;
            }
        }

        diagonal_begin_[piece] = diagonal_starts[row];
        places_begin_[piece] = std::ssize(places_);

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

MatrixBlock Matrix::block(int f, int g)
{
    // The blocks are the same on every rank, so that all of them throw
    // alike
    for (const Block& block : blocks_) {
        if (block.row_field == f && block.column_field == g) {
            return MatrixBlock(*this, block);
        }
    }

    throw std::invalid_argument(
        "Matrix: "
        "the matrix has no block of that pair of fields");
}

MatrixBlock::MatrixBlock(Matrix& matrix)
    : matrix_(&matrix), block_{}
{
    // The blocks are the same on every rank, so that all of them throw
    // alike
    if (matrix.blocks_.size() != 1) {
        throw std::invalid_argument("MatrixBlock: "
                                    "the matrix must have one block");
    }

    block_ = matrix.blocks_.front();
}

void MatrixBlock::add(std::span<const std::int32_t> rows,
                      std::span<const std::int32_t> columns,
                      const Eigen::MatrixXd& values)
{
    assert(values.rows() == std::ssize(rows));
    assert(values.cols() == std::ssize(columns));

    Matrix& matrix = *matrix_;

    // Local indices in the matrix as PETSc takes them, the rows and then
    // the columns: those of the two fields, past the local functions of
    // the fields before each
    std::vector<PetscInt>& indices = matrix.indices_;
    indices.resize(rows.size() + columns.size());

    const PetscInt num_rows = static_cast<PetscInt>(rows.size());
    const PetscInt num_columns = static_cast<PetscInt>(columns.size());

    for (std::size_t r = 0; r < rows.size(); ++r) {
        indices[r] = block_.first_local_row + rows[r];
    }

    for (std::size_t c = 0; c < columns.size(); ++c) {
        indices[rows.size() + c] = block_.first_local_column + columns[c];
    }

    // PETSc adds to the rows that the rank owns and keeps the others
    PetscCallAbort(matrix.comm_,
                   MatSetValuesLocal(matrix.mat_, num_rows, indices.data(),
                                     num_columns, indices.data() + num_rows,
                                     values.data(), ADD_VALUES));
}

void MatrixBlock::add_row(std::int32_t row, std::span<const double> values)
{
    Matrix& matrix = *matrix_;

    // Piece of the row with this block
    const std::size_t piece = static_cast<std::size_t>(
        block_.first_piece + block_.num_pieces_per_row * row);
    const std::int64_t first_place = matrix.places_begin_[piece];

    if (matrix.diagonal_ == nullptr) {
        // A matrix of another type takes the row through PETSc, with the
        // global columns of its stencil
        assert(std::ssize(values)
               == matrix.places_begin_[piece + 1] - first_place);

        PetscInt first_row = 0;
        PetscCallAbort(matrix.comm_,
                       MatGetOwnershipRange(matrix.mat_, &first_row, nullptr));

        const PetscInt global_row = first_row + block_.first_owned_row + row;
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

    if (first_place == matrix.places_begin_[piece + 1]) {
        // The nonzeros of the piece follow one another in the diagonal
        // block, in the order of its stencil
        assert(std::ssize(values)
               == matrix.diagonal_begin_[piece + 1]
                      - matrix.diagonal_begin_[piece]);

        PetscScalar* const nonzeros =
            matrix.diagonal_values_ + matrix.diagonal_begin_[piece];

        for (std::size_t c = 0; c < values.size(); ++c) {
            nonzeros[c] += values[c];
        }
    }
    else {
        assert(std::ssize(values)
               == matrix.places_begin_[piece + 1] - first_place);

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

template Matrix::Matrix(const FunctionSpace<1>&,
                        const FunctionSpace<1>&,
                        Pattern);
template Matrix::Matrix(const FunctionSpace<2>&,
                        const FunctionSpace<2>&,
                        Pattern);
template Matrix::Matrix(const FunctionSpace<3>&,
                        const FunctionSpace<3>&,
                        Pattern);
template Matrix::Matrix(const MixedFunctionSpace<1>&,
                        const std::vector<std::array<int, 2>>&,
                        Pattern);
template Matrix::Matrix(const MixedFunctionSpace<2>&,
                        const std::vector<std::array<int, 2>>&,
                        Pattern);
template Matrix::Matrix(const MixedFunctionSpace<3>&,
                        const std::vector<std::array<int, 2>>&,
                        Pattern);

} // namespace iguanax

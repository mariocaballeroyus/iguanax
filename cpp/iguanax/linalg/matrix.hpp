/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_MATRIX_HPP
#define IGUANAX_LINALG_MATRIX_HPP

#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <mpi.h>
#include <petscmat.h>

#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

class MatrixBlock;

/**
 * @brief Sparse matrix between two spaces, distributed among the ranks as
 *        their functions are
 *
 * Each rank owns the rows of the functions it owns. A row has a nonzero in
 * every column of its stencil, the functions of the columns that share an
 * element with its own. No other can be added, and none is removed when
 * rows are zeroed through PETSc. The matrix owns its PETSc handle, which it
 * destroys with itself
 *
 * Values are added through the block of the matrix, a MatrixBlock, to
 * which the matrix converts, and finalize() then brings them to the ranks
 * that own them. PETSc reads a block of values column by column, also in
 * calls on mat()
 *
 * PETSc holds the rows of a rank in two blocks, the diagonal one with the
 * columns that the rank owns and the off-diagonal one with the others, each
 * row with its columns in increasing order
 *
 * A PETSc call that fails aborts every rank, since its error is known to
 * the calling rank alone
 *
 * Distributed: each rank holds its own rows
 */
class Matrix
{
public:
    /**
     * @brief Creates the matrix of two function spaces, assembled with a
     *        zero in every nonzero
     *
     * The nonzeros of every row are counted from its stencil, so the matrix
     * is preallocated exactly and nothing is communicated. The local
     * indices of its rows and columns are those of the index maps of the
     * two spaces. Its type is AIJ unless the PETSc options choose another
     *
     * For MatrixBlock::add_row(), the place of each nonzero is kept for the
     * rows with nonzeros in the columns of other ranks, which PETSc does
     * not hold in the order of their stencils
     *
     * @tparam d Number of parametric directions, from 1 to 3
     *
     * @param rows Space of the rows
     * @param columns Space of the columns
     *
     * @throws std::invalid_argument If the two spaces do not have the same
     *         elements, partitioned alike
     *
     * @pre PETSc is initialized, and the communicator of @p rows, on which
     *      the matrix lives, stays valid for its lifetime
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    Matrix(const FunctionSpace<d>& rows, const FunctionSpace<d>& columns);

    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    /**
     * @brief Destroys the PETSc matrix
     *
     * @pre PETSc is not finalized
     *
     * @note Collective
     */
    ~Matrix();

    /**
     * @brief Sends the values added to the rows of other ranks to their
     *        owners, which add them, and leaves the matrix ready for use
     *
     * @note Collective
     */
    void finalize();

    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm() const noexcept { return comm_; }

    /// @brief PETSc handle of the matrix, which stays owned by it
    Mat mat() const noexcept { return mat_; }

private:
    friend class MatrixBlock;

    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the matrix
    Mat mat_;

    /// @brief Rows and then columns of the block being added, as PETSc
    ///        takes them, kept between calls
    std::vector<PetscInt> indices_;

    /// @brief Diagonal block of PETSc, which stays owned by its matrix. It
    ///        is null when the type of the matrix is not AIJ
    Mat diagonal_;

    /// @brief Off-diagonal block of PETSc, which stays owned by its matrix.
    ///        It is null when the type is not AIJ, and on a single rank
    Mat off_diagonal_;

    /// @brief Values of the diagonal block, held from the first row that a
    ///        block adds until finalize()
    PetscScalar* diagonal_values_;

    /// @brief Values of the off-diagonal block, held as those of the
    ///        diagonal one
    PetscScalar* off_diagonal_values_;

    /// @brief Place among the values of the diagonal block of the first
    ///        nonzero of each row that the rank owns, followed by their
    ///        number
    std::vector<PetscInt> diagonal_begin_;

    /// @brief First index in places_, or in columns_, of each row that the
    ///        rank owns, followed by their number. A row whose columns all
    ///        belong to the rank has no places
    std::vector<std::int64_t> places_begin_;

    /// @brief Place of each nonzero of the rows with columns of other
    ///        ranks, in the order of the stencil: p >= 0 among the values
    ///        of the diagonal block, and -(p + 1) for the place p among
    ///        those of the off-diagonal one
    std::vector<PetscInt> places_;

    /// @brief Global column of each nonzero of every row, in the order of
    ///        the stencil, when the type of the matrix is not AIJ
    std::vector<PetscInt> columns_;
};

/**
 * @brief Block of a matrix, through which values are added to it
 *
 * Values are added by blocks of rows and columns with add(), from any rank
 * that holds the rows, and Matrix::finalize() then brings them to the ranks
 * that own them
 *
 * A rank adds a whole row that it owns with add_row(), which writes to the
 * storage of PETSc when the type of the matrix is AIJ
 *
 * A block keeps a reference to its matrix and nothing else of its own, so
 * it is copied freely
 *
 * Rank-local: a handle on the share of the matrix of the calling rank
 */
class MatrixBlock
{
public:
    /**
     * @brief Takes the block of a matrix, so that a matrix is given where
     *        its block is expected
     *
     * @param matrix Matrix of two spaces
     *
     * @pre @p matrix outlives the block
     */
    MatrixBlock(Matrix& matrix);

    /// @brief Number of rows of the block, on all the ranks
    std::int64_t num_rows() const noexcept { return num_rows_; }

    /// @brief Number of columns of the block, on all the ranks
    std::int64_t num_columns() const noexcept { return num_columns_; }

    /**
     * @brief Adds a block of values to the nonzeros of some rows and columns
     *
     * The values added to rows that other ranks own are kept, and reach
     * their owners with Matrix::finalize()
     *
     * @param rows Local index of each row, as the index map of the rows
     *        numbers it
     * @param columns Local index of each column, as the index map of the
     *        columns numbers it
     * @param values Block of size (rows.size(),columns.size())
     *
     * @pre Every pair of a row and a column is a nonzero of the matrix
     * @pre Matrix::finalize() is called before the matrix is used
     */
    void add(std::span<const std::int32_t> rows,
             std::span<const std::int32_t> columns,
             const Eigen::MatrixXd& values);

    /**
     * @brief Adds a value to every nonzero of a row that the calling rank
     *        owns
     *
     * A row whose columns all belong to the rank has its nonzeros in the
     * diagonal block of PETSc in the order of its stencil, and takes its
     * values in one pass. Any other row takes each value at the place of
     * its nonzero, which the matrix found at construction. A matrix of a
     * type other than AIJ takes the row through PETSc
     *
     * @param row Number of the row among those that the calling rank owns,
     *        in the order of their global indices
     * @param values Value for each column of the stencil of the row, in the
     *        order of FunctionSpace::stencil_of()
     *
     * @pre @p row lies in [0, number of rows that the calling rank owns)
     * @pre @p values has the size of the stencil of the row
     * @pre Matrix::finalize() is called before the matrix is used
     */
    void add_row(std::int32_t row, std::span<const double> values);

private:
    /// @brief Matrix of the block
    Matrix* matrix_;

    /// @brief Number of rows of the block, on all the ranks
    std::int64_t num_rows_;

    /// @brief Number of columns of the block, on all the ranks
    std::int64_t num_columns_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_MATRIX_HPP

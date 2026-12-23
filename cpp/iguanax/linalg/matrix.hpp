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

#include "iguanax/dofs/function_partition.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Sparse matrix between two spaces, distributed among the ranks as
 *        the partitions of their functions say
 *
 * Each rank owns the rows of the functions it owns. A row has a nonzero in
 * every column of its stencil, the functions of the columns that share an
 * element with its own. No other can be added, and none is removed when
 * rows are zeroed through PETSc. The matrix owns its PETSc handle, which it
 * destroys with itself
 *
 * Values are added by blocks with add(), from any rank that holds the rows,
 * and finalize() then brings them to the ranks that own them. PETSc reads a
 * block of values column by column, also in calls on mat()
 *
 * A rank adds a whole row that it owns with add_row(), which writes to the
 * storage of PETSc when the type of the matrix is AIJ. PETSc holds the rows
 * of a rank in two blocks, the diagonal one with the columns that the rank
 * owns and the off-diagonal one with the others, each row with its columns
 * in increasing order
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
     * @brief Creates the matrix of a pair of tensor-product spline spaces,
     *        assembled with a zero in every nonzero
     *
     * The nonzeros of every row are counted from its stencil, so the matrix
     * is preallocated exactly and nothing is communicated. The local
     * indices of its rows and columns are those of the index maps of the
     * two partitions. Its type is AIJ unless the PETSc options choose
     * another
     *
     * For add_row(), the place of each nonzero is kept for the rows with
     * nonzeros in the columns of other ranks, which PETSc does not hold in
     * the order of their stencils
     *
     * @tparam d Number of parametric directions, from 1 to 3
     *
     * @param rows Partition of the functions of the space of the rows
     * @param columns Partition of the functions of the space of the columns
     *
     * @pre @p rows and @p columns partition their functions after the same
     *      elements
     * @pre PETSc is initialized, and the communicator stays valid for the
     *      lifetime of the matrix
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    Matrix(const FunctionPartition<d>& rows,
           const FunctionPartition<d>& columns);

    /**
     * @brief Creates the matrix of two function spaces, assembled with a
     *        zero in every nonzero
     *
     * The nonzeros of every row are counted from its stencil, so the matrix
     * is preallocated exactly and nothing is communicated. The local
     * indices of its rows and columns are those of the index maps of the
     * two spaces. Its type is AIJ unless the PETSc options choose another
     *
     * For add_row(), the place of each nonzero is kept for the rows with
     * nonzeros in the columns of other ranks, which PETSc does not hold in
     * the order of their stencils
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
     * @brief Adds a block of values to the nonzeros of some rows and columns
     *
     * The values added to rows that other ranks own are kept, and reach
     * their owners with finalize()
     *
     * @param rows Local index of each row, as the index map of the rows
     *        numbers it
     * @param columns Local index of each column, as the index map of the
     *        columns numbers it
     * @param values Block of size (rows.size(),columns.size())
     *
     * @pre Every pair of a row and a column is a nonzero of the matrix
     * @pre finalize() is called before the matrix is used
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
     *        order of FunctionPartition::stencil_of()
     *
     * @pre @p row lies in [0, number of rows that the calling rank owns)
     * @pre @p values has the size of the stencil of the row
     * @pre finalize() is called before the matrix is used
     */
    void add_row(std::int32_t row, std::span<const double> values);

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
    /**
     * @brief Creates the PETSc matrix of some rows and columns
     *
     * @tparam Rows Source of the rows, which gives their index map and the
     *         stencil of each one in the columns
     * @tparam Columns Source of the columns, which gives their index map
     */
    template<typename Rows, typename Columns>
    void create(const Rows& rows, const Columns& columns);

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

    /// @brief Values of the diagonal block, held from the first row added
    ///        until finalize()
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

} // namespace iguanax

#endif // IGUANAX_LINALG_MATRIX_HPP

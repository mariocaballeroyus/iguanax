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

namespace iguanax
{

/**
 * @brief Sparse matrix between two spaces, distributed among the ranks as
 *        the partitions of their functions say
 *
 * Each rank owns the rows of the functions it owns. A row has a nonzero in
 * every column of its stencil, the functions of the columns that share an
 * element with its own, and no other can be added. The matrix owns its
 * PETSc handle, which it destroys with itself
 *
 * Values are added by blocks with add(), from any rank that holds the rows,
 * and finalize() then brings them to the ranks that own them. PETSc reads a
 * block of values column by column, also in calls on mat()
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
     * @brief Sends the values added to the rows of other ranks to their
     *        owners, which add them, and leaves the matrix ready for use
     *
     * @note Collective
     */
    void finalize();

    /// @brief PETSc handle of the matrix, which stays owned by it
    Mat mat() const noexcept { return mat_; }

private:
    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the matrix
    Mat mat_;

    /// @brief Rows and then columns of the block being added, as PETSc
    ///        takes them, kept between calls
    std::vector<PetscInt> indices_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_MATRIX_HPP

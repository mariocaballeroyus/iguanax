/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_MATRIX_HPP
#define IGUANAX_LINALG_MATRIX_HPP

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

    /// @brief PETSc handle of the matrix, which stays owned by it
    Mat mat() const noexcept { return mat_; }

private:
    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the matrix
    Mat mat_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_MATRIX_HPP

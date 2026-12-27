/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_LINEAR_SOLVER_HPP
#define IGUANAX_LINALG_LINEAR_SOLVER_HPP

#include <mpi.h>
#include <petscksp.h>

#include "iguanax/linalg/matrix.hpp"
#include "iguanax/linalg/vector.hpp"

namespace iguanax
{

/**
 * @brief Solver of the linear systems of a matrix, by a sparse direct
 *        method unless the PETSc options choose another
 *
 * The solver owns its PETSc handle, which it destroys with itself. It keeps
 * its factorization or preconditioner between solves, and PETSc builds it
 * again when the values of the matrix change
 *
 * The options have no prefix, so every solver of a program reads the same
 * ones. A direct solve does not scale to large problems in three
 * directions, for which the options should choose an iterative method
 *
 * A PETSc call that fails aborts every rank, since its error is known to
 * the calling rank alone
 *
 * Distributed: each rank holds its share of the solver
 */
class LinearSolver
{
public:
    /**
     * @brief Creates the solver of a matrix and reads its options
     *
     * When the options name neither a method (-ksp_type) nor a
     * preconditioner (-pc_type), the systems are solved by an LU
     * factorization, of MUMPS when PETSc has it. Otherwise the options and
     * the defaults of PETSc decide both
     *
     * MUMPS, when the solver picks it, is left three times the workspace
     * that it estimates, in place of its default. It delays the pivots that
     * it finds too small, of which a matrix with zeros on its diagonal, such
     * as that of a saddle point, has many, and its default leaves too little
     * room for them on some partitions, where the factorization fails. The
     * option -mat_mumps_icntl_14 replaces that value
     *
     * The options of the method and of the preconditioner are read here.
     * Those of the solvers that PETSc creates inside them, such as the
     * blocks of a preconditioner or the package of a factorization, are
     * read at the first solve()
     *
     * @param matrix Matrix of the systems, which may be assembled later
     *
     * @throws std::invalid_argument If the matrix is not square
     *
     * @pre PETSc is initialized, and its options are the same on every rank
     * @pre The rows and the columns of @p matrix have the same partition
     * @pre The communicator of @p matrix stays valid for the lifetime of
     *      the solver
     * @pre Without such options, PETSc has a package that factorizes the
     *      matrix on its communicator, as MUMPS does on several ranks:
     *      otherwise the constructor aborts with MUMPS, which is given the
     *      matrix here, and the first solve() without it
     *
     * @note Collective
     */
    explicit LinearSolver(const Matrix& matrix);

    LinearSolver(const LinearSolver&) = delete;
    LinearSolver& operator=(const LinearSolver&) = delete;

    /**
     * @brief Destroys the PETSc solver
     *
     * @pre PETSc is not finalized
     *
     * @note Collective
     */
    ~LinearSolver();

    /**
     * @brief Solves the system of a right-hand side
     *
     * The values of the solution on entry are ignored, unless a nonzero
     * initial guess is asked for, by the options or through ksp(). Its
     * ghosts are not updated
     *
     * @param right_hand_side Right-hand side b
     * @param solution Solution x of A x = b
     *
     * @throws std::runtime_error On every rank, if the solve did not
     *         converge or its factorization failed on any of them, and the
     *         solution then holds no meaningful values. A direct solve is
     *         not checked by its residual
     *
     * @pre The matrix and @p right_hand_side are finalized
     * @pre Both vectors have the index map of the rows of the matrix, and
     *      are not the same vector
     *
     * @note Collective
     */
    void solve(const Vector& right_hand_side, Vector& solution);

    /// @brief PETSc handle of the solver, which stays owned by it
    KSP ksp() const noexcept { return ksp_; }

private:
    /// @brief Communicator among whose ranks the solver is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the solver
    KSP ksp_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_LINEAR_SOLVER_HPP

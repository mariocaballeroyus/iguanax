/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/linalg/linear_solver.hpp"

#include <stdexcept>
#include <string>

namespace iguanax
{

LinearSolver::LinearSolver(const Matrix& matrix)
    : comm_(matrix.comm()), ksp_(nullptr)
{
    // The sizes are the same on every rank, so that all of them throw alike
    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscCallAbort(comm_, MatGetSize(matrix.mat(), &num_rows, &num_columns));

    if (num_rows != num_columns) {
        throw std::invalid_argument("LinearSolver: "
                                    "the matrix must be square");
    }

    PetscCallAbort(comm_, KSPCreate(comm_, &ksp_));
    PetscCallAbort(comm_, KSPSetOperators(ksp_, matrix.mat(), matrix.mat()));

    // A direct solve is set only when the options name neither a method
    // nor a preconditioner. A preconditioner named alone would be applied
    // once and taken for the solution, and a method named alone would
    // iterate on an exact factorization, so with either one PETSc decides
    // both
    PetscBool has_method = PETSC_FALSE;
    PetscBool has_preconditioner = PETSC_FALSE;
    PetscCallAbort(
        comm_, PetscOptionsHasName(nullptr, nullptr, "-ksp_type", &has_method));
    PetscCallAbort(comm_, PetscOptionsHasName(nullptr, nullptr, "-pc_type",
                                              &has_preconditioner));

    PC pc = nullptr;
    PetscBool has_mumps = PETSC_FALSE;
    PetscCallAbort(comm_, KSPGetPC(ksp_, &pc));

    if (has_method == PETSC_FALSE && has_preconditioner == PETSC_FALSE) {
        PetscCallAbort(comm_, KSPSetType(ksp_, KSPPREONLY));
        PetscCallAbort(comm_, PCSetType(pc, PCLU));

        // Without MUMPS, PETSc picks a package that factorizes the matrix,
        // if it has one
        PetscCallAbort(comm_, PetscHasExternalPackage("mumps", &has_mumps));

        if (has_mumps == PETSC_TRUE) {
            PetscCallAbort(comm_, PCFactorSetMatSolverType(pc, MATSOLVERMUMPS));
        }
    }

    PetscCallAbort(comm_, KSPSetFromOptions(ksp_));

    // MUMPS delays the pivots that it finds too small, of which a matrix
    // with zeros on its diagonal, such as that of a saddle point, has many.
    // The room that it leaves for them by default, a fraction of the
    // workspace that it estimates, is too little on some partitions, and
    // the factorization then fails. ICNTL(14) is that room, in hundredths
    // of the estimate. The options are read by MUMPS after this value, so
    // -mat_mumps_icntl_14 replaces it
    if (has_mumps == PETSC_TRUE) {
        MatSolverType package = nullptr;
        PetscBool is_mumps = PETSC_FALSE;
        PetscCallAbort(comm_, PCFactorGetMatSolverType(pc, &package));
        PetscCallAbort(comm_, PetscStrcmp(package, MATSOLVERMUMPS, &is_mumps));

        // The options may have named another package
        if (is_mumps == PETSC_TRUE) {
            Mat factor = nullptr;
            PetscCallAbort(comm_, PCFactorSetUpMatSolverType(pc));
            PetscCallAbort(comm_, PCFactorGetMatrix(pc, &factor));
            PetscCallAbort(comm_, MatMumpsSetIcntl(factor, 14, 200));
        }
    }
}

LinearSolver::~LinearSolver()
{
    PetscCallAbort(comm_, KSPDestroy(&ksp_));
}

void LinearSolver::solve(const Vector& right_hand_side, Vector& solution)
{
    PetscCallAbort(comm_,
                   KSPSolve(ksp_, right_hand_side.vec(), solution.vec()));

    KSPConvergedReason reason = KSP_CONVERGED_ITERATING;
    PetscCallAbort(comm_, KSPGetConvergedReason(ksp_, &reason));

    // A factorization that fails on some ranks leaves its reason on those
    // ranks only, which PETSc does not share, and a rank that threw alone
    // would leave the others waiting. Reasons of failure are negative, so
    // every rank takes the smallest
    int smallest = static_cast<int>(reason);
    PetscCallMPIAbort(comm_, MPI_Allreduce(MPI_IN_PLACE, &smallest, 1, MPI_INT,
                                           MPI_MIN, comm_));

    if (smallest < 0) {
        throw std::runtime_error(
            std::string("LinearSolver: "
                        "the solve did not converge, with the reason ")
            + KSPConvergedReasons[smallest]);
    }
}

} // namespace iguanax

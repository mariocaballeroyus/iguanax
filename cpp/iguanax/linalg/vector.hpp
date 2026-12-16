/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_VECTOR_HPP
#define IGUANAX_LINALG_VECTOR_HPP

#include <cstddef>
#include <span>
#include <vector>

#include <mpi.h>
#include <petscsf.h>
#include <petscvec.h>

#include "iguanax/dofs/index_map.hpp"

namespace iguanax
{

/**
 * @brief Vector of the values of a set of indices, distributed among the
 *        ranks as an index map says
 *
 * Each rank owns the values of the indices it owns, in a PETSc vector. It
 * also holds the values of all its local indices, owned and ghost, in the
 * local order of the index map, which update_ghosts() brings from their
 * owners. The vector owns its PETSc handles, which it destroys with itself
 *
 * A PETSc call that fails aborts every rank, since its error is known to
 * the calling rank alone
 *
 * Distributed: each rank holds its own values and those of its ghosts
 */
class Vector
{
public:
    /**
     * @brief Creates the vector of an index map, with every value zero
     *
     * The local indices of the PETSc vector are those of the index map, so
     * that values can be added by local index. Its type is the standard one
     * unless the PETSc options choose another
     *
     * @param index_map Distribution of the indices among the ranks
     *
     * @pre PETSc is initialized, and the communicator of @p index_map stays
     *      valid for the lifetime of the vector
     *
     * @note Collective
     */
    explicit Vector(const IndexMap& index_map);

    Vector(const Vector&) = delete;
    Vector& operator=(const Vector&) = delete;

    /**
     * @brief Destroys the PETSc vector and its star forest
     *
     * @pre PETSc is not finalized
     *
     * @note Collective
     */
    ~Vector();

    /**
     * @brief Creates another vector of the same index map, with every value
     *        zero
     *
     * The two vectors share the star forest and the local-to-global
     * mapping, which PETSc destroys with the last vector that holds them,
     * so neither is built again
     *
     * @return Vector with values of its own
     *
     * @note Collective
     */
    Vector duplicate() const;

    /// @brief PETSc handle of the vector of the owned values, which stays
    ///        owned by it
    Vec vec() const noexcept { return vec_; }

    /**
     * @brief Brings to the local indices of every rank, owned and ghost,
     *        the values that their owners hold
     *
     * @pre The PETSc vector is assembled
     *
     * @note Collective
     */
    void update_ghosts();

    /// @brief Values of the local indices of the calling rank, owned and
    ///        ghost, in the local order of the index map, as the last
    ///        update_ghosts() left them
    std::span<const double> local_values() const noexcept
    {
        return local_values_;
    }

private:
    /// @brief Takes a PETSc vector and a star forest, which it then owns,
    ///        with the local values zero
    Vector(MPI_Comm comm, Vec vec, PetscSF star_forest, std::size_t num_local);

    /// @brief Communicator among whose ranks the vector is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the vector of the owned values
    Vec vec_;

    /// @brief Star forest whose leaves are the local indices of every rank
    ///        and whose roots are the values that their owners hold, shared
    ///        with the duplicates of the vector
    PetscSF star_forest_;

    /// @brief Values of the local indices of the calling rank
    std::vector<double> local_values_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_VECTOR_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_VECTOR_HPP
#define IGUANAX_LINALG_VECTOR_HPP

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <mpi.h>
#include <petscsf.h>
#include <petscvec.h>

#include "iguanax/dofs/index_map.hpp"

namespace iguanax
{

class VectorBlock;

/**
 * @brief Vector of the values of a set of indices, distributed among the
 *        ranks as an index map says
 *
 * Each rank owns the values of the indices it owns, in a PETSc vector. It
 * also holds the values of all its local indices, owned and ghost, in the
 * local order of the index map, which update_ghosts() brings from their
 * owners. The vector owns its PETSc handles, which it destroys with itself
 *
 * Values are added through the block of the vector, a VectorBlock, to
 * which the vector converts, and finalize() then brings them to the PETSc
 * vectors of the ranks that own them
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

    /**
     * @brief Adds to the PETSc vector the values added to every local index,
     *        those of the ghosts on the ranks that own them
     *
     * @note Collective
     */
    void finalize();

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
    friend class VectorBlock;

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

    /// @brief Values added to the local indices of the calling rank since
    ///        the last finalize(), empty until the first one is added
    std::vector<double> added_;
};

/**
 * @brief Block of a vector, through which values are added to it
 *
 * Values are added by local index with add(), to owned and ghost indices
 * alike, and Vector::finalize() then brings them to the PETSc vectors of
 * the ranks that own them
 *
 * A block keeps a reference to its vector and nothing else of its own, so
 * it is copied freely
 *
 * Rank-local: a handle on the share of the vector of the calling rank
 */
class VectorBlock
{
public:
    /**
     * @brief Takes the block of a vector, so that a vector is given where
     *        its block is expected
     *
     * @param vector Vector of an index map
     *
     * @pre @p vector outlives the block
     */
    VectorBlock(Vector& vector);

    /// @brief Number of values of the block, on all the ranks
    std::int64_t num_global() const noexcept { return num_global_; }

    /**
     * @brief Adds values to some local indices, owned or ghost
     *
     * The values are kept by the calling rank, and reach the PETSc vector
     * with Vector::finalize()
     *
     * @param indices Local index of each value, as the index map numbers it
     * @param values Value added to each index
     *
     * @pre @p values has as many entries as @p indices
     * @pre Vector::finalize() is called before the vector is used
     */
    void add(std::span<const std::int32_t> indices,
             const Eigen::VectorXd& values);

private:
    /// @brief Vector of the block
    Vector* vector_;

    /// @brief Number of values of the block, on all the ranks
    std::int64_t num_global_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_VECTOR_HPP

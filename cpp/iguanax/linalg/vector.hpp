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
#include "iguanax/spaces/mixed_function_space.hpp"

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
 * The vector is made of blocks: one for an index map, and one for each
 * field of a space of several, with the values of the functions of that
 * field. Values are added through a block, a VectorBlock, which block()
 * gives and to which a vector of one block converts, and finalize() then
 * brings them to the PETSc vectors of the ranks that own them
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

    /**
     * @brief Creates the vector of a space of several fields, with a block
     *        for each field and every value zero
     *
     * It is the vector of the index map of the space, whose local indices
     * hold the functions of the fields one field after another
     *
     * @tparam d Number of parametric directions, from 1 to 3
     *
     * @param space Space of the fields
     *
     * @pre PETSc is initialized, and the communicator of @p space stays
     *      valid for the lifetime of the vector
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    explicit Vector(const MixedFunctionSpace<d>& space);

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
     * @return Vector with values of its own, and the same blocks
     *
     * @note Collective
     */
    Vector duplicate() const;

    /**
     * @brief Block of the values of a field
     *
     * The only block of the vector of an index map is that of the field 0
     *
     * @param f Place of the field in the list of the space
     * @return Block, which keeps a reference to the vector
     *
     * @throws std::invalid_argument If the vector has no block of that
     *         field, which every rank finds alike
     *
     * @pre The vector outlives the block
     */
    VectorBlock block(int f);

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

    /// @brief Where a block lies in the vector, for the calling rank
    struct Block
    {
        /// @brief Number of values of the block, on all the ranks
        std::int64_t num_global;

        /// @brief Local index in the vector of the first local value of
        ///        the block
        std::int32_t first_local;
    };

    /// @brief Takes a PETSc vector and a star forest, which it then owns,
    ///        with the local values zero, and the blocks of another vector
    Vector(MPI_Comm comm,
           Vec vec,
           PetscSF star_forest,
           std::size_t num_local,
           const std::vector<Block>& blocks);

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

    /// @brief Blocks of the vector, one per field
    std::vector<Block> blocks_;
};

/**
 * @brief Block of a vector, with the values of one field, through which
 *        values are added to it
 *
 * Values are added by local index with add(), to owned and ghost indices
 * alike, and Vector::finalize() then brings them to the PETSc vectors of
 * the ranks that own them
 *
 * The indices are those of the space of the field, as it numbers its own
 * functions: the block finds them in the vector
 *
 * A block keeps a reference to its vector and where it lies in it, so it
 * is copied freely
 *
 * Rank-local: a handle on the share of the vector of the calling rank
 */
class VectorBlock
{
public:
    /**
     * @brief Takes the only block of a vector, so that the vector of an
     *        index map is given where its block is expected
     *
     * @param vector Vector of one block
     *
     * @throws std::invalid_argument If the vector has not exactly one
     *         block, which every rank finds alike. The blocks of a vector
     *         of several are given by Vector::block()
     *
     * @pre @p vector outlives the block
     */
    VectorBlock(Vector& vector);

    /// @brief Number of values of the block, on all the ranks: the
    ///        functions of its field
    std::int64_t num_global() const noexcept { return block_.num_global; }

    /**
     * @brief Adds values to some local indices, owned or ghost
     *
     * The values are kept by the calling rank, and reach the PETSc vector
     * with Vector::finalize()
     *
     * @param indices Local index of each value, as the index map of the
     *        field of the block numbers it
     * @param values Value added to each index
     *
     * @pre @p values has as many entries as @p indices
     * @pre Vector::finalize() is called before the vector is used
     */
    void add(std::span<const std::int32_t> indices,
             const Eigen::VectorXd& values);

private:
    friend class Vector;

    /// @brief Takes a block of a vector
    VectorBlock(Vector& vector, const Vector::Block& block)
        : vector_(&vector), block_(block)
    {
    }

    /// @brief Vector of the block
    Vector* vector_;

    /// @brief Where the block lies in its vector
    Vector::Block block_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_VECTOR_HPP

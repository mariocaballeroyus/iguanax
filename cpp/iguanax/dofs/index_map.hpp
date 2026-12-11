/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_DOFS_INDEX_MAP_HPP
#define IGUANAX_DOFS_INDEX_MAP_HPP

#include <array>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <mpi.h>

namespace iguanax
{

/**
 * @brief Distribution of a set of indices, such as the unknowns of a
 *        problem, among the ranks of a communicator
 *
 * Each rank owns one contiguous block of global indices, in rank order. A
 * rank holds local indices: the ones it owns and, as ghosts, some that
 * other ranks own. The map gives the global index of every local index of
 * the calling rank, in whatever local order its builder chose
 *
 * The map does not know where the indices come from: the functions of a
 * space, several spaces one after another, or unknowns that no grid orders
 *
 * Distributed: each rank holds its own block and its own local indices
 */
class IndexMap
{
public:
    /**
     * @brief Constructs the map of the calling rank
     *
     * @param comm Communicator
     * @param num_global Number of indices among all the ranks
     * @param owned_range Global indices owned by the calling rank, from the
     *        first to one past the last
     * @param local_to_global Global index of each local index of the
     *        calling rank, owned or ghost
     *
     * @pre @p comm stays valid for the lifetime of the map
     * @pre The blocks of the ranks follow one another in rank order and add
     *      up to @p num_global
     * @pre @p local_to_global holds every index of @p owned_range once
     *
     * @note Collective
     */
    IndexMap(MPI_Comm comm,
             std::int64_t num_global,
             const std::array<std::int64_t, 2>& owned_range,
             std::vector<std::int64_t> local_to_global)
        : comm_(comm),
          num_global_(num_global),
          owned_range_(owned_range),
          local_to_global_(std::move(local_to_global))
    {
    }

    /// @brief Communicator among whose ranks the indices are distributed
    MPI_Comm comm() const noexcept { return comm_; }

    /// @brief Number of indices among all the ranks
    std::int64_t num_global() const noexcept { return num_global_; }

    /// @brief Number of indices owned by the calling rank
    std::int32_t num_owned() const noexcept
    {
        return static_cast<std::int32_t>(owned_range_[1] - owned_range_[0]);
    }

    /// @brief Number of indices the calling rank holds, owned and ghost
    std::int32_t num_local() const noexcept
    {
        return static_cast<std::int32_t>(local_to_global_.size());
    }

    /// @brief Global indices owned by the calling rank, from the first to
    ///        one past the last
    std::array<std::int64_t, 2> owned_range() const noexcept
    {
        return owned_range_;
    }

    /// @brief Global index of each local index of the calling rank
    std::span<const std::int64_t> local_to_global() const noexcept
    {
        return local_to_global_;
    }

private:
    /// @brief Communicator among whose ranks the indices are distributed
    MPI_Comm comm_;

    /// @brief Number of indices among all the ranks
    std::int64_t num_global_;

    /// @brief Global indices owned by the calling rank
    std::array<std::int64_t, 2> owned_range_;

    /// @brief Global index of each local index of the calling rank
    std::vector<std::int64_t> local_to_global_;
};

} // namespace iguanax

#endif // IGUANAX_DOFS_INDEX_MAP_HPP

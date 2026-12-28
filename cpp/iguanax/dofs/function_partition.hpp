/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_DOFS_FUNCTION_PARTITION_HPP
#define IGUANAX_DOFS_FUNCTION_PARTITION_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <mpi.h>

#include "iguanax/dofs/index_map.hpp"
#include "iguanax/dofs/pattern.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Partition of the functions of a tensor-product spline space among
 *        the ranks of a communicator
 *
 * The elements of the space are partitioned among the ranks, and a function
 * belongs to the rank that owns the last element of its support. In each
 * direction, the functions of a range of elements start at the first one
 * active on its first element and end where those of the next range start.
 * So each rank owns a box of functions, and global_index() numbers the
 * boxes one after another in rank order, each with direction 0 fastest
 *
 * A rank may hold more functions than it owns: besides those active on its
 * elements, those active on the elements just after them in each direction,
 * where the grid goes on, as index_map() details. A face between two
 * elements belongs to the rank of the element before it, which so holds the
 * functions of both
 *
 * Replicated: every rank builds it from the same arguments, without
 * communicating, although the functions it describes are distributed. It
 * keeps the knot vectors
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class FunctionPartition
{
public:
    /// @brief Index in each direction of a function
    using MultiIndex = std::array<int, d>;

    /// @brief Box of functions, with begin[k] <= i_k < end[k] in direction k
    struct Box
    {
        /// @brief First function in each direction
        MultiIndex begin;

        /// @brief One past the last function in each direction
        MultiIndex end;
    };

    /**
     * @brief Partitions the functions of a space after its elements
     *
     * @param knot_vectors Knot vector of each direction
     * @param elements Partition of the elements among the ranks
     *
     * @pre The communicator of @p elements stays valid for the lifetime of
     *      the partition
     *
     * @throws std::invalid_argument If a knot vector has not the number of
     *         elements of the partition in its direction
     * @throws std::invalid_argument If the functions are too many for 64-bit
     *         indices
     * @throws std::invalid_argument If a rank would hold more functions
     *         than a 32-bit index holds
     *
     * @note Collective
     */
    FunctionPartition(const std::array<KnotVector, d>& knot_vectors,
                      const CartesianPartition<d>& elements);

    /// @brief Box of the functions that the calling rank owns, which
    ///        global_index() numbers in order, with direction 0 fastest
    Box owned_box() const noexcept { return {begin_, owned_end_}; }

    /**
     * @brief Index map of the functions of the calling rank
     *
     * The rank holds the functions active on its elements and on the
     * elements just after them in each direction: the ones it owns and, as
     * ghosts, those of other ranks. In each direction they run from the
     * first function active on its first element to the last one active on
     * the element after its last one, so their box also takes the functions
     * of the elements diagonally after. The rank owns the block of global
     * indices of its box of functions, and its local indices number the box
     * of the functions it holds with direction 0 fastest, so that owned and
     * ghost functions interleave
     *
     * @return Index map, built at every call
     *
     * @note Collective
     */
    IndexMap index_map() const;

    /**
     * @brief First global index of the functions of a rank
     *
     * @param rank Rank of the communicator, or the number of ranks
     * @return First index of the block of the rank, which ends where that
     *         of the next rank starts, or the number of functions for the
     *         number of ranks
     *
     * @pre @p rank lies in [0, number of ranks]
     */
    std::int64_t first_index_of(int rank) const noexcept;

    /**
     * @brief Rank that owns a function, which the calling rank may not hold
     *
     * @param function Global index of the function
     *
     * @pre @p function lies in [0, number of functions)
     */
    int owner_of(std::int64_t function) const noexcept;

    /// @brief Largest number of functions that a rank holds, owned and
    ///        ghost, which is the same on every rank
    std::int32_t largest_num_local() const noexcept
    {
        return largest_num_local_;
    }

    /**
     * @brief Stencil of a function that the calling rank owns: the
     *        functions of another space that a pattern pairs with it
     *
     * The functions that share an element with it come first. In each
     * direction they are consecutive, from the first function of the other
     * space active on the first element of the support to the last one
     * active on its last element
     *
     * With Pattern::faces the stencil goes on with the functions active on
     * an element that shares a face with one of the support, and on none
     * of the support: for each direction k in order, those of the element
     * before the support along k and then those of the element after it,
     * where the grid goes on, each with the functions above in the other
     * directions
     *
     * A shift per rank can be added to the index of each function, that of
     * the rank that owns it, which numbers the functions among those of
     * several spaces. The stencil is walked range by range, so the rank
     * that owns a run of functions is known without a search
     *
     * @param row Number of the function among those that the calling rank
     *        owns, in the order of their global indices
     * @param columns Partition of the functions of the other space
     * @param pattern Pairs of functions that the stencil takes
     * @param shifts What is added to the index of a function of the
     *        stencil, for each rank that may own it, or nothing when it is
     *        empty
     * @param stencil Global index of each function of the stencil, plus
     *        the shift of its owner. The functions that share an element
     *        with the row run with direction 0 fastest, and so do those of
     *        each element before or after its support. It is resized when
     *        necessary
     * @return Number of functions that share an element with the row,
     *         which the stencil lists first
     *
     * @pre @p row lies in [0, number of functions that the calling rank
     *      owns)
     * @pre @p columns partitions its functions after the same elements
     * @pre @p shifts is empty, or has one value per rank
     */
    std::size_t stencil_of(std::int32_t row,
                           const FunctionPartition& columns,
                           Pattern pattern,
                           std::span<const std::int64_t> shifts,
                           std::vector<std::int64_t>& stencil) const;

private:
    /// @brief Communicator among whose ranks the functions are partitioned
    MPI_Comm comm_;

    /// @brief Knot vector of each direction
    std::array<KnotVector, d> knot_vectors_;

    /// @brief First function owned by each range of each direction, followed
    ///        by the number of functions of the direction
    std::array<std::vector<int>, d> cuts_;

    /// @brief First function that the calling rank holds in each direction,
    ///        which is the first one it owns
    MultiIndex begin_;

    /// @brief One past the last function that the calling rank owns in each
    ///        direction
    MultiIndex owned_end_;

    /// @brief One past the last function that the calling rank holds in each
    ///        direction: the last one active on the element after its last
    ///        one, or on its last one where the grid ends
    MultiIndex local_end_;

    /// @brief Largest number of functions that a rank holds
    std::int32_t largest_num_local_;
};

extern template class FunctionPartition<1>;
extern template class FunctionPartition<2>;
extern template class FunctionPartition<3>;

} // namespace iguanax

#endif // IGUANAX_DOFS_FUNCTION_PARTITION_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GRID_CARTESIAN_PARTITION_HPP
#define IGUANAX_GRID_CARTESIAN_PARTITION_HPP

#include <array>
#include <cstdint>
#include <vector>

#include <mpi.h>

#include "iguanax/grid/face.hpp"
#include "iguanax/tensor/global_index.hpp"

namespace iguanax
{

/**
 * @brief Partition of the elements of a tensor grid among the ranks of a
 *        communicator, cutting each direction
 *
 * The ranks form a grid, and the elements of each direction are split
 * evenly among the ranks of that direction, so that each rank owns a box
 * of elements. The global indices follow the ranks: each rank owns a
 * contiguous block, in rank order, and numbers the elements of its box
 * with direction 0 fastest, so they differ from the natural indices of the
 * whole grid
 *
 * A rank also lists the elements that other ranks own just after its box,
 * each joined by a face to one of its own. They follow its own elements:
 * for each direction k in order where the grid goes on, the layer of those
 * with the index of direction k one past the box and the other indices in
 * it, with the lowest of the other directions fastest. layer_after() gives
 * each layer, num_listed() the length of the list, and after() finds in it
 * the element after one of its own
 *
 * Replicated: every rank builds it from the same arguments, without
 * communicating, although the elements it describes are distributed
 *
 * @tparam d Number of directions of the grid, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class CartesianPartition
{
public:
    /// @brief One integer per direction: the index of an element, or a
    ///        number of elements or of ranks
    using MultiIndex = std::array<int, d>;

    /// @brief Box of elements, with begin[k] <= e_k < end[k] in direction k
    struct Box
    {
        /// @brief First element in each direction
        MultiIndex begin;

        /// @brief One past the last element in each direction
        MultiIndex end;
    };

    /**
     * @brief Partitions the elements among a given grid of ranks
     *
     * @param comm Communicator
     * @param num_elements Number of elements N_k in each direction
     * @param num_ranks Number of ranks n_k in each direction
     *
     * @pre @p comm stays valid for the lifetime of the partition
     *
     * @throws std::invalid_argument If a direction has no elements
     * @throws std::invalid_argument If the elements are too many for 64-bit
     *         indices
     * @throws std::invalid_argument If a direction has no ranks
     * @throws std::invalid_argument If the grid of ranks has not the size
     *         of the communicator
     * @throws std::invalid_argument If a direction has more ranks than
     *         elements
     * @throws std::invalid_argument If a rank would list more elements
     *         than a 32-bit index holds: its own and those of the layers
     *         after its box
     *
     * @note Collective
     */
    CartesianPartition(MPI_Comm comm,
                       const MultiIndex& num_elements,
                       const MultiIndex& num_ranks);

    /// @brief Communicator among whose ranks the elements are partitioned
    MPI_Comm comm() const noexcept { return comm_; }

    /**
     * @brief Whether another partition cuts the same grid among the same
     *        ranks: the same numbers of elements and of ranks in each
     *        direction, on communicators with the same ranks in the same
     *        order
     *
     * Such partitions give every rank the same elements, with the same
     * numbers. Every rank finds the same answer, since it compares
     * replicated data, so a collective function may throw on it
     *
     * @param other Partition to compare with
     */
    bool operator==(const CartesianPartition& other) const noexcept;

    /// @brief Number of elements, N_0 ... N_{d-1}
    std::int64_t num_elements() const noexcept;

    /**
     * @brief Number of elements N_k in a direction
     *
     * @param direction Direction index
     *
     * @pre @p direction lies in [0, d)
     */
    int num_elements(int direction) const noexcept
    {
        return num_elements_[direction];
    }

    /**
     * @brief Number of ranks n_k in a direction
     *
     * @param direction Direction index
     *
     * @pre @p direction lies in [0, d)
     */
    int num_ranks(int direction) const noexcept
    {
        return num_ranks_[direction];
    }

    /// @brief Box of the elements owned by the calling rank
    Box owned_box() const noexcept { return box_of(rank_); }

    /**
     * @brief Box of the elements owned by a rank
     *
     * @param rank Rank of the communicator
     *
     * @pre @p rank lies in [0, size of the communicator)
     */
    Box box_of(int rank) const noexcept;

    /**
     * @brief Box of the elements owned by the calling rank that touch a
     *        face of the grid
     *
     * It is the owned box cut, along the direction of the face, to the
     * first layer of elements of the grid or to the last one. On a rank
     * whose box does not reach that face it is empty, with
     * begin[k] == end[k] along that direction
     *
     * @param face Face of the grid
     *
     * @pre face.direction lies in [0, d)
     */
    Box owned_box_on(const Face& face) const noexcept;

    /**
     * @brief Box of the elements owned by the calling rank that have an
     *        element after them along a direction
     *
     * It is the owned box without the last layer of elements of the grid
     * along the direction, which a box that ends the grid holds. The faces
     * between those elements and the ones after them are the faces normal
     * to the direction that belong to the calling rank. On a rank that
     * owns the last layer alone it is empty, with begin[k] == end[k] along
     * the direction
     *
     * @param direction Direction k
     *
     * @pre @p direction lies in [0, d)
     */
    Box owned_box_before(int direction) const noexcept;

    /**
     * @brief Layer of elements just after the box of the calling rank along
     *        a direction, which another rank owns and the calling rank lists
     *        after its own
     *
     * It is the owned box moved along the direction to the one element past
     * its end. Where the box ends the grid along the direction there is no
     * such layer, and the box is empty, with begin[k] == end[k] along the
     * direction
     *
     * @param direction Direction k
     *
     * @pre @p direction lies in [0, d)
     */
    Box layer_after(int direction) const noexcept;

    /// @brief Number of elements owned by the calling rank
    std::int32_t num_owned() const noexcept;

    /// @brief Number of elements that the calling rank lists: its own and
    ///        those of the layers after its box
    std::int32_t num_listed() const noexcept;

    /**
     * @brief Element after one of the calling rank along a direction, by
     *        its number among the elements that the rank lists
     *
     * It is the next of its own elements along the direction, or one of
     * the layer of that direction when the element is the last of the box
     * along it. The face between the two belongs to the calling rank
     *
     * @param element Number of the element among those of the calling
     *        rank, in the order of their global indices
     * @param direction Direction k
     * @return Number of the element after it among those that the rank
     *         lists: its own and then the layers
     *
     * @pre @p element lies in [0, num_owned())
     * @pre @p direction lies in [0, d)
     * @pre The element is not the last of the grid along the direction
     */
    std::int32_t after(std::int32_t element, int direction) const noexcept;

    /// @brief Global indices owned by the calling rank, from the first to
    ///        one past the last
    std::array<std::int64_t, 2> owned_range() const noexcept;

    /**
     * @brief Rank that owns an element
     *
     * @param element Index of the element in each direction
     *
     * @pre element[k] lies in [0, num_elements(k))
     */
    int owner(const MultiIndex& element) const noexcept;

    /**
     * @brief Global index of an element, owned by the calling rank or not,
     *        as the free function global_index() numbers the grid cut into
     *        the boxes of the ranks
     *
     * @param element Index of the element in each direction
     *
     * @pre element[k] lies in [0, num_elements(k))
     */
    std::int64_t global_index(const MultiIndex& element) const noexcept
    {
        return iguanax::global_index<d>(cuts_, element);
    }

private:
    /// @brief Communicator among whose ranks the elements are partitioned
    MPI_Comm comm_;

    /// @brief Rank of the calling process in the communicator
    int rank_;

    /// @brief Number of elements N_k in each direction
    MultiIndex num_elements_;

    /// @brief Number of ranks n_k in each direction
    MultiIndex num_ranks_;

    /// @brief Start of the range of each rank of each direction, n_k + 1 values
    ///        to N_k
    std::array<std::vector<int>, d> cuts_;
};

extern template class CartesianPartition<1>;
extern template class CartesianPartition<2>;
extern template class CartesianPartition<3>;

} // namespace iguanax

#endif // IGUANAX_GRID_CARTESIAN_PARTITION_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/grid/cartesian_partition.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <mpi.h>

namespace iguanax
{

namespace
{

// Number of ranks of a communicator
int size_of(MPI_Comm comm)
{
    int size = 0;
    MPI_Comm_size(comm, &size);

    return size;
}

// Rank of the calling process in a communicator
int rank_in(MPI_Comm comm)
{
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    return rank;
}

// Range of a direction that holds an element, the last that starts at or
// before it
int find_range(const std::vector<int>& cuts, int element)
{
    const auto next = std::upper_bound(cuts.begin(), cuts.end(), element);

    return static_cast<int>(next - cuts.begin()) - 1;
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
CartesianPartition<d>::CartesianPartition(MPI_Comm comm,
                                          const MultiIndex& num_elements,
                                          const MultiIndex& num_ranks)
    : comm_(comm),
      rank_(rank_in(comm)),
      num_elements_(num_elements),
      num_ranks_(num_ranks)
{
    // Every N_k is positive, and N_0 ... N_{d-1} fits 64-bit indices
    const std::int64_t limit = std::numeric_limits<std::int64_t>::max();
    std::int64_t total = 1;

    for (int k = 0; k < d; ++k) {
        if (num_elements[k] < 1) {
            throw std::invalid_argument(
                "CartesianPartition: "
                "every direction must have at least one element");
        }

        if (total > limit / num_elements[k]) {
            throw std::invalid_argument("CartesianPartition: "
                                        "too many elements for 64-bit indices");
        }

        total *= num_elements[k];
    }

    // The grid of ranks has the size of the communicator
    const int size = size_of(comm);
    std::int64_t grid_size = 1;

    for (int k = 0; k < d; ++k) {
        if (num_ranks[k] < 1) {
            throw std::invalid_argument(
                "CartesianPartition: "
                "every direction must have at least one rank");
        }

        grid_size *= num_ranks[k];

        // Stop at once, before the product can overflow
        if (grid_size > size) {
            break;
        }
    }

    if (grid_size != size) {
        throw std::invalid_argument(
            "CartesianPartition: "
            "the grid of ranks must have the size of the communicator");
    }

    // Split each direction among its ranks evenly, the larger ranges first
    for (int k = 0; k < d; ++k) {
        if (num_ranks[k] > num_elements[k]) {
            throw std::invalid_argument(
                "CartesianPartition: "
                "no direction may have more ranks than elements");
        }

        // Every range has the quotient, and the first ones one more
        const int quotient = num_elements[k] / num_ranks[k];
        const int remainder = num_elements[k] % num_ranks[k];

        cuts_[k].resize(num_ranks[k] + 1);

        // Loop over the ranges of the direction, and the end of the last
        for (int range = 0; range <= num_ranks[k]; ++range) {
            cuts_[k][range] = range * quotient + std::min(range, remainder);
        }
    }

    // Rank 0 owns the first range of every direction, so the largest box
    std::int64_t largest_box = 1;

    for (int k = 0; k < d; ++k) {
        largest_box *= cuts_[k][1];
    }

    if (largest_box > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "CartesianPartition: "
            "too many elements per rank for 32-bit indices");
    }
}

template<int d> requires(d >= 1 && d <= 3)
std::int64_t CartesianPartition<d>::num_elements() const noexcept
{
    std::int64_t count = 1;

    for (int k = 0; k < d; ++k) {
        count *= num_elements_[k];
    }

    return count;
}

template<int d> requires(d >= 1 && d <= 3)
auto CartesianPartition<d>::box_of(int rank) const noexcept -> Box
{
    Box box;

    // Loop over the directions k, from the fastest in the grid of ranks
    for (int k = 0; k < d; ++k) {
        // Range of the rank in direction k
        const int range = rank % num_ranks_[k];
        rank /= num_ranks_[k];

        box.begin[k] = cuts_[k][range];
        box.end[k] = cuts_[k][range + 1];
    }

    return box;
}

template<int d> requires(d >= 1 && d <= 3)
std::int32_t CartesianPartition<d>::num_owned() const noexcept
{
    const auto [begin, end] = owned_box();
    std::int32_t count = 1;

    for (int k = 0; k < d; ++k) {
        count *= end[k] - begin[k];
    }

    return count;
}

template<int d> requires(d >= 1 && d <= 3)
std::array<std::int64_t, 2> CartesianPartition<d>::owned_range() const noexcept
{
    const std::int64_t first = global_index(owned_box().begin);

    return {first, first + num_owned()};
}

template<int d> requires(d >= 1 && d <= 3)
int CartesianPartition<d>::owner(const MultiIndex& element) const noexcept
{
    int rank = 0;

    // Loop over the directions k, from the slowest in the grid of ranks
    for (int k = d - 1; k >= 0; --k) {
        rank = rank * num_ranks_[k] + find_range(cuts_[k], element[k]);
    }

    return rank;
}

template<int d> requires(d >= 1 && d <= 3)
std::int64_t CartesianPartition<d>::global_index(
    const MultiIndex& element) const noexcept
{
    // Start s_k and width w_k of the box that holds the element, and
    // index l_k of the element inside it
    std::array<std::int64_t, d> start;
    std::array<std::int64_t, d> width;
    std::array<std::int64_t, d> inside;

    for (int k = 0; k < d; ++k) {
        const int range = find_range(cuts_[k], element[k]);

        start[k] = cuts_[k][range];
        width[k] = cuts_[k][range + 1] - start[k];
        inside[k] = element[k] - start[k];
    }

    // The elements of the lower ranks, which fill whole slabs, and then the
    // index inside the box, with direction 0 fastest
    if constexpr (d == 1) {
        // s_0 + l_0
        return start[0] + inside[0];
    }
    else if constexpr (d == 2) {
        const std::int64_t elements_0 = num_elements_[0];

        // s_1 N_0 + w_1 s_0 + l_0 + w_0 l_1
        return start[1] * elements_0 + width[1] * start[0] + inside[0]
               + width[0] * inside[1];
    }
    else {
        const std::int64_t elements_0 = num_elements_[0];
        const std::int64_t elements_1 = num_elements_[1];

        // s_2 N_0 N_1 + w_2 s_1 N_0 + w_2 w_1 s_0 + l_0 + w_0 (l_1 + w_1 l_2)
        return start[2] * elements_0 * elements_1
               + width[2] * start[1] * elements_0
               + width[2] * width[1] * start[0] + inside[0]
               + width[0] * (inside[1] + width[1] * inside[2]);
    }
}

template class CartesianPartition<1>;
template class CartesianPartition<2>;
template class CartesianPartition<3>;

} // namespace iguanax

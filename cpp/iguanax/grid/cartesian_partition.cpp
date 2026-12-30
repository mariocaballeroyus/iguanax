/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/grid/cartesian_partition.hpp"

#include <algorithm>
#include <array>
#include <cassert>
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

    // It also lists a layer after its box along every direction with other
    // ranks, each with the elements of the box across that direction, so no
    // rank lists more elements. They are no more than those of the grid, so
    // the sum does not overflow
    std::int64_t largest_list = largest_box;

    for (int k = 0; k < d; ++k) {
        if (num_ranks[k] > 1) {
            largest_list += largest_box / cuts_[k][1];
        }
    }

    if (largest_list > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "CartesianPartition: "
            "too many elements per rank for 32-bit indices");
    }
}

template<int d> requires(d >= 1 && d <= 3)
bool CartesianPartition<d>::operator==(
    const CartesianPartition& other) const noexcept
{
    // Communicators with the same ranks in the same order partition alike.
    // PETSc does not compare communicators, and this query is local
    int comparison = MPI_UNEQUAL;
    MPI_Comm_compare(comm_, other.comm_, &comparison);

    if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT) {
        return false;
    }

    // The elements and the ranks of a direction give its cuts
    return num_elements_ == other.num_elements_
           && num_ranks_ == other.num_ranks_;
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
auto CartesianPartition<d>::owned_box_on(const Face& face) const noexcept -> Box
{
    const int k = face.direction;

    assert(0 <= k && k < d);

    Box box = owned_box();

    // Along the direction of the face, a box that starts the grid keeps
    // its first element, and one that ends the grid keeps its last one.
    // Any other box reaches no element on that face, and is left empty
    if (face.side == Side::lower) {
        box.end[k] = box.begin[k] == 0 ? 1 : box.begin[k];
    }
    else {
        const int num_elements = num_elements_[k];

        box.begin[k] =
            box.end[k] == num_elements ? num_elements - 1 : box.end[k];
    }

    return box;
}

template<int d> requires(d >= 1 && d <= 3)
auto CartesianPartition<d>::owned_box_before(int direction) const noexcept
    -> Box
{
    assert(0 <= direction && direction < d);

    Box box = owned_box();

    // A box that ends the grid along the direction loses its last element
    box.end[direction] =
        std::min(box.end[direction], num_elements_[direction] - 1);

    return box;
}

template<int d> requires(d >= 1 && d <= 3)
auto CartesianPartition<d>::layer_after(int direction) const noexcept -> Box
{
    assert(0 <= direction && direction < d);

    Box box = owned_box();

    // The one element past the box along the direction, or none where the
    // box ends the grid: nothing is added to the last index there, which
    // may be the largest that an integer holds
    box.begin[direction] = box.end[direction];

    if (box.end[direction] < num_elements_[direction]) {
        ++box.end[direction];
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
std::int32_t CartesianPartition<d>::num_listed() const noexcept
{
    const auto [begin, end] = owned_box();
    const std::int32_t num_in_box = num_owned();
    std::int32_t count = num_in_box;

    // One layer for each direction where the grid goes on after the box,
    // with the elements of the box across that direction
    for (int k = 0; k < d; ++k) {
        if (end[k] < num_elements_[k]) {
            count += num_in_box / (end[k] - begin[k]);
        }
    }

    return count;
}

template<int d> requires(d >= 1 && d <= 3)
std::int32_t CartesianPartition<d>::after(std::int32_t element,
                                          int direction) const noexcept
{
    assert(0 <= direction && direction < d);

    const auto [begin, end] = owned_box();

    // Place of the element in the box along the direction, and among the
    // elements with that index, with the lowest of the other directions
    // fastest. The next element of the box along the direction lies a
    // stride further
    std::int32_t place = 0;
    std::int32_t place_across = 0;
    std::int32_t stride_across = 1;
    std::int32_t stride = 1;
    std::int32_t num_owned = 1;
    std::int32_t rest = element;

    for (int k = 0; k < d; ++k) {
        const std::int32_t width = end[k] - begin[k];
        const std::int32_t place_k = rest % width;

        if (k < direction) {
            stride *= width;
        }

        if (k == direction) {
            place = place_k;
        }
        else {
            place_across += stride_across * place_k;
            stride_across *= width;
        }

        num_owned *= width;
        rest /= width;
    }

    assert(begin[direction] + place + 1 < num_elements_[direction]);

    if (begin[direction] + place + 1 < end[direction]) {
        return element + stride;
    }

    // The layers follow the elements of the rank, one for each direction
    // where the grid goes on, so that of the direction comes after those of
    // the directions before it
    std::int32_t first_of_layer = num_owned;

    for (int k = 0; k < direction; ++k) {
        if (end[k] < num_elements_[k]) {
            first_of_layer += num_owned / (end[k] - begin[k]);
        }
    }

    return first_of_layer + place_across;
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

template class CartesianPartition<1>;
template class CartesianPartition<2>;
template class CartesianPartition<3>;

} // namespace iguanax

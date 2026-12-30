/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/element_weights.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::CartesianPartition;
using iguanax::ElementWeights;

namespace
{

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Rank of the calling process in the communicator of the tests
int rank_of_caller()
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    return rank;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Weight that the tests give to an element, from its index in each
///        direction: another one for every element of a grid with at most
///        16 elements per direction, and a number that a double holds
///        exactly
template<int d> double weight_of(const std::array<int, d>& element)
{
    double weight = 0.5;
    double stride = 1.0;

    for (int k = 0; k < d; ++k) {
        weight += stride * element[k];
        stride *= 16.0;
    }

    return weight;
}

/// @brief Index in each direction of an element of the calling rank, from
///        its number among them, which follow the order of their global
///        indices: the box of the rank with direction 0 fastest
template<int d>
std::array<int, d> owned_element(const CartesianPartition<d>& elements,
                                 std::int32_t e)
{
    const auto [begin, end] = elements.owned_box();
    std::array<int, d> element;
    std::int32_t rest = e;

    for (int k = 0; k < d; ++k) {
        const int width = end[k] - begin[k];

        element[k] = begin[k] + rest % width;
        rest /= width;
    }

    return element;
}

/// @brief Weights that the calling rank gives of its own elements, in the
///        order of their global indices
template<int d>
std::vector<double> owned_weights(const CartesianPartition<d>& elements)
{
    std::vector<double> owned(static_cast<std::size_t>(elements.num_owned()));

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        owned[static_cast<std::size_t>(e)] =
            weight_of<d>(owned_element<d>(elements, e));
    }

    return owned;
}

/// @brief Whether the calling rank holds, of each of its own elements, the
///        weight that it gave, and of the element after each of them along
///        every direction, where after() finds it, the weight that the
///        owner of that element gave. And whether it holds one weight per
///        element that it lists, each element of its layers being the one
///        after one of its own. The condition is reduced over the ranks
template<int d> bool weights_match(const CartesianPartition<d>& elements)
{
    const ElementWeights<d> weights(elements, owned_weights<d>(elements));
    const std::span<const double> values = weights.values();
    const std::int32_t num_owned = elements.num_owned();
    const std::int32_t num_listed = static_cast<std::int32_t>(values.size());

    bool match = num_listed == elements.num_listed() && num_listed >= num_owned
                 && weights.elements() == elements;

    // How many times the weight of each element listed was compared
    std::vector<int> num_compared(values.size(), 0);

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; match && e < num_owned; ++e) {
        const std::array<int, d> element = owned_element<d>(elements, e);

        match = match && values[e] == weight_of<d>(element);
        ++num_compared[e];

        // Loop over the directions k along which the grid may go on
        for (int k = 0; k < d; ++k) {
            if (element[k] + 1 == elements.num_elements(k)) {
                continue;
            }

            std::array<int, d> next = element;
            ++next[k];

            const std::int32_t after = elements.after(e, k);

            match = match && after >= 0 && after < num_listed
                    && values[after] == weight_of<d>(next);

            if (match && after >= num_owned) {
                ++num_compared[after];
            }
        }
    }

    // Every element of a layer is the one after one element of the rank
    for (std::size_t n = 0; match && n < num_compared.size(); ++n) {
        match = match && num_compared[n] == 1;
    }

    return on_every_rank(match);
}

} // namespace

TEST_CASE("A rank holds the weights of its own elements as it gave them, and "
          "those of the elements after them as their owners gave them",
          "[element_weights]")
{
    const int size = num_ranks();

    SECTION("In three directions, on every grid of ranks")
    {
        // Loop over the numbers of ranks n_0 of direction 0
        for (int n_0 = 1; n_0 <= size; ++n_0) {
            // Loop over the numbers of ranks n_1 of direction 1
            for (int n_1 = 1; n_0 * n_1 <= size; ++n_1) {
                const int n_2 = size / (n_0 * n_1);

                // Only the grids of the size of the communicator that fit
                // 5 x 4 x 6 elements
                if (n_0 * n_1 * n_2 != size || n_0 > 5 || n_1 > 4 || n_2 > 6) {
                    continue;
                }

                const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 4, 6},
                                                     {n_0, n_1, n_2});

                CAPTURE(n_0, n_1, n_2);
                REQUIRE(weights_match<3>(elements));
            }
        }
    }

    SECTION("In two directions, on every grid of ranks")
    {
        // Loop over the numbers of ranks n_0 of direction 0
        for (int n_0 = 1; n_0 <= size; ++n_0) {
            const int n_1 = size / n_0;

            // Only the grids of the size of the communicator that fit
            // 7 x 5 elements
            if (n_0 * n_1 != size || n_0 > 7 || n_1 > 5) {
                continue;
            }

            const CartesianPartition<2> elements(MPI_COMM_WORLD, {7, 5},
                                                 {n_0, n_1});

            CAPTURE(n_0, n_1);
            REQUIRE(weights_match<2>(elements));
        }
    }

    SECTION("In one direction, also with one element per rank")
    {
        const CartesianPartition<1> uneven(MPI_COMM_WORLD, {2 * size + 1},
                                           {size});
        const CartesianPartition<1> single(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(weights_match<1>(uneven));
        REQUIRE(weights_match<1>(single));
    }

    SECTION("On a communicator with the same ranks in the opposite order")
    {
        // The blocks of the ranks follow the order of the communicator of
        // the partition, not that of the world
        MPI_Comm reversed = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - rank_of_caller(),
                       &reversed);

        bool match = false;

        {
            const CartesianPartition<2> elements(reversed, {2 * size + 1, 3},
                                                 {size, 1});

            match = weights_match<2>(elements);
        }

        MPI_Comm_free(&reversed);

        REQUIRE(match);
    }
}

TEST_CASE("Weights that one rank gives wrong are refused on every rank",
          "[element_weights]")
{
    const int size = num_ranks();
    const int rank = rank_of_caller();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {2 * size + 1, 3},
                                         {size, 1});
    const std::vector<double> owned = owned_weights<2>(elements);

    // What the last rank alone gives wrong: every rank throws, also those
    // whose own weights are right
    const bool is_last = rank == size - 1;

    SECTION("One weight too few, or one too many")
    {
        std::vector<double> fewer = owned;
        std::vector<double> more = owned;

        if (is_last) {
            fewer.pop_back();
            more.push_back(1.0);
        }

        REQUIRE_THROWS_AS(ElementWeights<2>(elements, fewer),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(ElementWeights<2>(elements, more),
                          std::invalid_argument);
    }

    SECTION("A weight that is negative, or not finite")
    {
        std::vector<double> negative = owned;
        std::vector<double> not_a_number = owned;
        std::vector<double> infinite = owned;
        std::vector<double> minus_infinite = owned;

        if (is_last) {
            negative.back() = -0.25;
            not_a_number.front() = std::numeric_limits<double>::quiet_NaN();
            infinite.back() = std::numeric_limits<double>::infinity();
            minus_infinite.front() = -std::numeric_limits<double>::infinity();
        }

        REQUIRE_THROWS_AS(ElementWeights<2>(elements, negative),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(ElementWeights<2>(elements, not_a_number),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(ElementWeights<2>(elements, infinite),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(ElementWeights<2>(elements, minus_infinite),
                          std::invalid_argument);
    }

    SECTION("Weights of zero, and weights above one, are taken")
    {
        std::vector<double> zeros(owned.size(), 0.0);
        std::vector<double> large = owned;

        if (is_last) {
            large.back() = 1.0e6;
        }

        REQUIRE_NOTHROW(ElementWeights<2>(elements, zeros));
        REQUIRE_NOTHROW(ElementWeights<2>(elements, large));

        const ElementWeights<2> weights(elements, zeros);
        bool all_zero = std::ssize(weights.values()) == elements.num_listed();

        for (const double weight : weights.values()) {
            all_zero = all_zero && weight == 0.0;
        }

        REQUIRE(on_every_rank(all_zero));
    }
}

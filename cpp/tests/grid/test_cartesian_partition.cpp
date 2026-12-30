/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <array>
#include <cstdint>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscvec.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::KnotVector;
using iguanax::Side;
using iguanax::TensorBSpline;

namespace
{

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Sum over the elements of a box of the values of their active
///        functions at one point per element, each weighted by the index of
///        its function, so that the sum tells which elements were evaluated
double weighted_sum(const TensorBSpline<2>& basis,
                    const CartesianPartition<2>::Box& box)
{
    const KnotVector& knots_0 = basis.bspline(0).knot_vector();
    const KnotVector& knots_1 = basis.bspline(1).knot_vector();

    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd values;
    double sum = 0.0;

    const auto [begin, end] = box;

    // Loop over the elements e_1 of direction 1
    for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
        // Loop over the elements e_0 of direction 0
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            // A point off the center of the element [e_0, e_0 + 1] x
            // [e_1, e_1 + 1], so that no two functions have the same value
            const std::vector<double> points_0{e_0 + 0.25};
            const std::vector<double> points_1{e_1 + 0.75};

            basis.evaluate_on({e_0, e_1}, {points_0, points_1}, factors,
                              values);

            // Loop over the active functions r_1 of direction 1
            for (int r_1 = 0; r_1 < knots_1.num_active(); ++r_1) {
                // Loop over the active functions r_0 of direction 0
                for (int r_0 = 0; r_0 < knots_0.num_active(); ++r_0) {
                    const int function =
                        knots_0.first_active(e_0) + r_0
                        + knots_0.num_functions()
                              * (knots_1.first_active(e_1) + r_1);

                    sum +=
                        function * values(r_0 + knots_0.num_active() * r_1, 0);
                }
            }
        }
    }

    return sum;
}

/// @brief Whether after() gives, for every element of the calling rank and
///        every direction along which the grid goes on after it, the
///        element one further along that direction, in the list of the
///        rank: its own elements with direction 0 fastest and then, for each
///        direction in order where the grid goes on after its box, the
///        elements just after the box along it, with the lowest of the
///        other directions fastest. And whether owned_box_before() holds,
///        for each direction, those elements of the rank and no other. The
///        condition is reduced over the ranks
template<int d>
bool elements_after_match(const CartesianPartition<d>& partition)
{
    using MultiIndex = typename CartesianPartition<d>::MultiIndex;
    using Box = typename CartesianPartition<d>::Box;

    const auto [begin, end] = partition.owned_box();

    // Boxes of the elements that the rank lists: its own, and a layer one
    // element thick for each direction where the grid goes on
    std::vector<Box> boxes{{begin, end}};

    for (int k = 0; k < d; ++k) {
        if (end[k] < partition.num_elements(k)) {
            Box layer{begin, end};

            layer.begin[k] = end[k];
            layer.end[k] = end[k] + 1;
            boxes.push_back(layer);
        }
    }

    // Index in each direction of every element listed
    std::vector<MultiIndex> listed;

    // Loop over the boxes
    for (const Box& box : boxes) {
        int num_in_box = 1;

        for (int k = 0; k < d; ++k) {
            num_in_box *= box.end[k] - box.begin[k];
        }

        // Loop over the elements n of the box, with direction 0 fastest
        for (int n = 0; n < num_in_box; ++n) {
            MultiIndex element;
            int rest = n;

            for (int k = 0; k < d; ++k) {
                const int width = box.end[k] - box.begin[k];

                element[k] = box.begin[k] + rest % width;
                rest /= width;
            }

            listed.push_back(element);
        }
    }

    const std::int32_t num_listed = static_cast<std::int32_t>(listed.size());
    int match = 1;

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < partition.num_owned(); ++e) {
        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            const Box before = partition.owned_box_before(k);
            const bool has_after = listed[e][k] + 1 < partition.num_elements(k);
            bool is_before = true;

            for (int l = 0; l < d; ++l) {
                is_before = is_before && before.begin[l] <= listed[e][l]
                            && listed[e][l] < before.end[l];
            }

            match = match && is_before == has_after;

            // The grid goes on after the others
            if (!has_after) {
                continue;
            }

            MultiIndex expected = listed[e];
            ++expected[k];

            const std::int32_t after = partition.after(e, k);

            match = match && after >= 0 && after < num_listed
                    && listed[after] == expected;
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &match, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return match == 1;
}

/// @brief Whether layer_after() holds, for every direction, the elements
///        just after the box of the calling rank along it and no other:
///        those one past the box along the direction and inside it along
///        the others, found among all the elements of the grid, which other
///        ranks own. And whether num_listed() counts the elements of the
///        rank with those of its layers, and the layers of all the ranks
///        along a direction are the elements just after the cuts between
///        its ranks. The condition is reduced over the ranks
template<int d> bool layers_match(const CartesianPartition<d>& partition)
{
    using MultiIndex = typename CartesianPartition<d>::MultiIndex;
    using Box = typename CartesianPartition<d>::Box;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const auto [begin, end] = partition.owned_box();
    const std::int64_t num_in_grid = partition.num_elements();

    int match = 1;
    std::int32_t num_listed = partition.num_owned();
    std::array<std::int64_t, d> num_in_layer{};

    // Loop over the directions k
    for (int k = 0; k < d; ++k) {
        const Box layer = partition.layer_after(k);
        std::int64_t num_in_box = 1;

        for (int l = 0; l < d; ++l) {
            num_in_box *= layer.end[l] - layer.begin[l];
        }

        // Loop over the elements n of the grid, with direction 0 fastest
        for (std::int64_t n = 0; n < num_in_grid; ++n) {
            MultiIndex element;
            std::int64_t rest = n;

            for (int l = 0; l < d; ++l) {
                element[l] = static_cast<int>(rest % partition.num_elements(l));
                rest /= partition.num_elements(l);
            }

            // Just after the box along k: one past it along k, and inside
            // it along every other direction
            bool is_after = element[k] == end[k];
            bool is_in_layer = true;

            for (int l = 0; l < d; ++l) {
                if (l != k) {
                    is_after = is_after && begin[l] <= element[l]
                               && element[l] < end[l];
                }

                is_in_layer = is_in_layer && layer.begin[l] <= element[l]
                              && element[l] < layer.end[l];
            }

            match = match && is_after == is_in_layer;

            if (is_after) {
                match = match && partition.owner(element) != rank;
                ++num_in_layer[k];
                ++num_listed;
            }
        }

        // The box holds no element outside the grid, and where the grid
        // ends it starts where it ends
        match = match && num_in_box == num_in_layer[k];

        if (end[k] == partition.num_elements(k)) {
            match = match && layer.begin[k] == layer.end[k];
        }
    }

    match = match && partition.num_listed() == num_listed;

    MPI_Allreduce(MPI_IN_PLACE, &match, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, num_in_layer.data(), d, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);

    // Along direction k the ranks are cut n_k - 1 times, each time across
    // every element of the other directions
    for (int k = 0; k < d; ++k) {
        std::int64_t num_after_cuts = partition.num_ranks(k) - 1;

        for (int l = 0; l < d; ++l) {
            if (l != k) {
                num_after_cuts *= partition.num_elements(l);
            }
        }

        match = match && num_in_layer[k] == num_after_cuts;
    }

    return match == 1;
}

} // namespace

TEST_CASE("A direction is split evenly, with the larger ranges first",
          "[cartesian_partition]")
{
    const int size = num_ranks();

    // Start of the range of each rank of 10 elements, for each number of
    // ranks the tests run on, and their end
    const std::map<int, std::vector<int>> cuts{
        {1, {0, 10}},
        {2, {0, 5, 10}},
        {3, {0, 4, 7, 10}},
        {4, {0, 3, 6, 8, 10}},
        {8, {0, 2, 4, 5, 6, 7, 8, 9, 10}},
    };

    if (!cuts.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::vector<int>& expected = cuts.at(size);

    const CartesianPartition<1> partition(MPI_COMM_WORLD, {10}, {size});

    REQUIRE(partition.num_elements() == 10);
    REQUIRE(partition.num_ranks(0) == size);

    // Loop over the ranks
    for (int rank = 0; rank < size; ++rank) {
        const auto [begin, end] = partition.box_of(rank);

        REQUIRE(begin[0] == expected[rank]);
        REQUIRE(end[0] == expected[rank + 1]);

        // Loop over the elements e_0 of the box
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            REQUIRE(partition.owner({e_0}) == rank);
        }
    }
}

TEST_CASE("Each rank owns a box of elements", "[cartesian_partition]")
{
    using MultiIndex = CartesianPartition<2>::MultiIndex;

    const int size = num_ranks();

    // A grid of ranks on 5 x 3 elements for each number of ranks the tests
    // run on
    const std::map<int, MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Box of each rank, as its begin and its end, for each number of ranks.
    // On 8 ranks direction 0 is cut at 0, 2, 3, 4, 5 and direction 1 at
    // 0, 2, 3, and rank r has the range r % 4 of direction 0 and r / 4 of
    // direction 1
    const std::map<int, std::vector<std::array<MultiIndex, 2>>> boxes{
        {1, {{{{0, 0}, {5, 3}}}}},
        {2, {{{{0, 0}, {3, 3}}}, {{{3, 0}, {5, 3}}}}},
        {3, {{{{0, 0}, {2, 3}}}, {{{2, 0}, {4, 3}}}, {{{4, 0}, {5, 3}}}}},
        {4,
         {{{{0, 0}, {3, 2}}},
          {{{3, 0}, {5, 2}}},
          {{{0, 2}, {3, 3}}},
          {{{3, 2}, {5, 3}}}}},
        {8,
         {{{{0, 0}, {2, 2}}},
          {{{2, 0}, {3, 2}}},
          {{{3, 0}, {4, 2}}},
          {{{4, 0}, {5, 2}}},
          {{{0, 2}, {2, 3}}},
          {{{2, 2}, {3, 3}}},
          {{{3, 2}, {4, 3}}},
          {{{4, 2}, {5, 3}}}}},
    };
    const std::vector<std::array<MultiIndex, 2>>& expected = boxes.at(size);

    const CartesianPartition<2> partition(MPI_COMM_WORLD, {5, 3},
                                          grids.at(size));

    for (int rank = 0; rank < size; ++rank) {
        const auto [begin, end] = partition.box_of(rank);

        REQUIRE(begin == expected[rank][0]);
        REQUIRE(end == expected[rank][1]);
    }
}

TEST_CASE("The boxes tile the elements, numbered rank by rank",
          "[cartesian_partition]")
{
    const int size = num_ranks();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // 5 x 4 x 6 elements, by their natural index e_0 + 5 (e_1 + 4 e_2)
    const int num_elements = 5 * 4 * 6;

    // Loop over the numbers of ranks n_0 of direction 0
    for (int n_0 = 1; n_0 <= size; ++n_0) {
        // Loop over the numbers of ranks n_1 of direction 1
        for (int n_1 = 1; n_0 * n_1 <= size; ++n_1) {
            const int n_2 = size / (n_0 * n_1);

            // Only the grids of the size of the communicator that fit
            if (n_0 * n_1 * n_2 != size || n_0 > 5 || n_1 > 4 || n_2 > 6) {
                continue;
            }

            CAPTURE(n_0, n_1, n_2);

            const CartesianPartition<3> partition(MPI_COMM_WORLD, {5, 4, 6},
                                                  {n_0, n_1, n_2});

            // What each rank says of itself: the elements of its box, and
            // its range of global indices and number of elements
            std::vector<int> num_owners(num_elements, 0);
            std::vector<std::int64_t> ranges(3 * size, 0);

            const auto [owned_begin, owned_end] = partition.owned_box();

            // Loop over the elements e_2 of the owned box
            for (int e_2 = owned_begin[2]; e_2 < owned_end[2]; ++e_2) {
                // Loop over the elements e_1 of the owned box
                for (int e_1 = owned_begin[1]; e_1 < owned_end[1]; ++e_1) {
                    // Loop over the elements e_0 of the owned box
                    for (int e_0 = owned_begin[0]; e_0 < owned_end[0]; ++e_0) {
                        num_owners[e_0 + 5 * (e_1 + 4 * e_2)] = 1;
                    }
                }
            }

            ranges[3 * rank] = partition.owned_range()[0];
            ranges[3 * rank + 1] = partition.owned_range()[1];
            ranges[3 * rank + 2] = partition.num_owned();

            // Gathered on every rank, since each rank fills its own entries
            MPI_Allreduce(MPI_IN_PLACE, num_owners.data(), num_elements,
                          MPI_INT, MPI_SUM, MPI_COMM_WORLD);
            MPI_Allreduce(MPI_IN_PLACE, ranges.data(), 3 * size, MPI_INT64_T,
                          MPI_SUM, MPI_COMM_WORLD);

            // Every element is in the box of exactly one rank
            for (int element = 0; element < num_elements; ++element) {
                REQUIRE(num_owners[element] == 1);
            }

            // The ranks follow each other in the global indices
            std::int64_t next = 0;

            // Loop over the ranks, called owner
            for (int owner = 0; owner < size; ++owner) {
                const auto [begin, end] = partition.box_of(owner);

                REQUIRE(ranges[3 * owner] == next);

                // Loop over the elements e_2 of the box
                for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                    // Loop over the elements e_1 of the box
                    for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                        // Loop over the elements e_0 of the box
                        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                            REQUIRE(partition.owner({e_0, e_1, e_2}) == owner);
                            REQUIRE(partition.global_index({e_0, e_1, e_2})
                                    == next);

                            ++next;
                        }
                    }
                }

                REQUIRE(ranges[3 * owner + 1] == next);
                REQUIRE(ranges[3 * owner + 2] == next - ranges[3 * owner]);
            }

            REQUIRE(next == num_elements);
        }
    }
}

TEST_CASE("The layers of the ranks tile each face of the grid",
          "[cartesian_partition]")
{
    const int size = num_ranks();

    // 5 x 4 x 6 elements
    const std::array<int, 3> num_elements{5, 4, 6};

    // Loop over the numbers of ranks n_0 of direction 0
    for (int n_0 = 1; n_0 <= size; ++n_0) {
        // Loop over the numbers of ranks n_1 of direction 1
        for (int n_1 = 1; n_0 * n_1 <= size; ++n_1) {
            const int n_2 = size / (n_0 * n_1);

            // Only the grids of the size of the communicator that fit
            if (n_0 * n_1 * n_2 != size || n_0 > 5 || n_1 > 4 || n_2 > 6) {
                continue;
            }

            const CartesianPartition<3> partition(MPI_COMM_WORLD, {5, 4, 6},
                                                  {n_0, n_1, n_2});
            const CartesianPartition<3>::Box owned = partition.owned_box();

            // Loop over the directions k normal to the faces
            for (int k = 0; k < 3; ++k) {
                // Loop over the two sides of direction k
                for (const Side side : {Side::lower, Side::upper}) {
                    const CartesianPartition<3>::Box layer =
                        partition.owned_box_on({k, side});

                    // The first layer of the grid along k, or the last one
                    const int first =
                        side == Side::lower ? 0 : num_elements[k] - 1;
                    const bool reaches = side == Side::lower
                                             ? owned.begin[k] == 0
                                             : owned.end[k] == num_elements[k];

                    // Along k a rank that reaches the face holds that
                    // layer, and any other holds none, inside its own box.
                    // Along the other directions the layer is the owned box
                    int right = 1;
                    int num_faces = 1;

                    // Loop over the directions l of the layer
                    for (int l = 0; l < 3; ++l) {
                        if (l != k) {
                            right = right && layer.begin[l] == owned.begin[l]
                                    && layer.end[l] == owned.end[l];
                        }
                        else if (reaches) {
                            right = right && layer.begin[l] == first
                                    && layer.end[l] == first + 1;
                        }
                        else {
                            right = right && layer.begin[l] == layer.end[l]
                                    && owned.begin[l] <= layer.begin[l]
                                    && layer.end[l] <= owned.end[l];
                        }

                        num_faces *= layer.end[l] - layer.begin[l];
                    }

                    // Reduced across the ranks before asserting, so that
                    // all agree
                    MPI_Allreduce(MPI_IN_PLACE, &right, 1, MPI_INT, MPI_LAND,
                                  MPI_COMM_WORLD);
                    MPI_Allreduce(MPI_IN_PLACE, &num_faces, 1, MPI_INT, MPI_SUM,
                                  MPI_COMM_WORLD);

                    CAPTURE(n_0, n_1, n_2, k, side == Side::upper);

                    // The boxes of the ranks do not overlap, so the layers
                    // tile the face when they hold all its elements
                    REQUIRE(right == 1);
                    REQUIRE(num_faces == 5 * 4 * 6 / num_elements[k]);
                }
            }
        }
    }
}

TEST_CASE("The element after one of a rank is the next of its box, or one of "
          "the layer after the box along that direction",
          "[cartesian_partition]")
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

                const CartesianPartition<3> partition(MPI_COMM_WORLD, {5, 4, 6},
                                                      {n_0, n_1, n_2});

                CAPTURE(n_0, n_1, n_2);
                REQUIRE(elements_after_match<3>(partition));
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

            const CartesianPartition<2> partition(MPI_COMM_WORLD, {7, 5},
                                                  {n_0, n_1});

            CAPTURE(n_0, n_1);
            REQUIRE(elements_after_match<2>(partition));
        }
    }

    SECTION("In one direction, also with one element per rank")
    {
        const CartesianPartition<1> uneven(MPI_COMM_WORLD, {2 * size + 1},
                                           {size});
        const CartesianPartition<1> single(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(elements_after_match<1>(uneven));
        REQUIRE(elements_after_match<1>(single));
    }
}

TEST_CASE("A rank lists, after its own elements, the layer just after its box "
          "along each direction where the grid goes on",
          "[cartesian_partition]")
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

                const CartesianPartition<3> partition(MPI_COMM_WORLD, {5, 4, 6},
                                                      {n_0, n_1, n_2});

                CAPTURE(n_0, n_1, n_2);
                REQUIRE(layers_match<3>(partition));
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

            const CartesianPartition<2> partition(MPI_COMM_WORLD, {7, 5},
                                                  {n_0, n_1});

            CAPTURE(n_0, n_1);
            REQUIRE(layers_match<2>(partition));
        }
    }

    SECTION("In one direction, also with one element per rank")
    {
        const CartesianPartition<1> uneven(MPI_COMM_WORLD, {2 * size + 1},
                                           {size});
        const CartesianPartition<1> single(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(layers_match<1>(uneven));
        REQUIRE(layers_match<1>(single));
    }

    SECTION("With as many elements in a direction as an integer holds")
    {
        // The rank that ends the grid has no element after its box, and
        // one past its last index is more than an integer holds
        const int most = std::numeric_limits<int>::max();
        const CartesianPartition<1> partition(MPI_COMM_WORLD, {most}, {size});
        const auto [begin, end] = partition.owned_box();
        const CartesianPartition<1>::Box layer = partition.layer_after(0);
        const bool ends_grid = end[0] == most;

        REQUIRE(on_every_rank(layer.begin[0] == end[0]));
        REQUIRE(on_every_rank(layer.end[0] == (ends_grid ? most : end[0] + 1)));
        REQUIRE(on_every_rank(partition.num_listed()
                              == partition.num_owned() + (ends_grid ? 0 : 1)));
    }
}

TEST_CASE("Two partitions are equal when they cut the same elements among the "
          "same ranks in the same order",
          "[cartesian_partition]")
{
    using Partition2 = CartesianPartition<2>;

    const int size = num_ranks();
    const MPI_Comm comm = MPI_COMM_WORLD;

    // Elements that the ranks do not divide evenly, cut along direction 0
    const int num_0 = 2 * size + 1;
    const int num_1 = 2 * size + 2;
    const Partition2 partition(comm, {num_0, num_1}, {size, 1});
    const Partition2 rebuilt(comm, {num_0, num_1}, {size, 1});

    REQUIRE(on_every_rank(partition == partition));
    REQUIRE(on_every_rank(partition == rebuilt && rebuilt == partition));
    REQUIRE(on_every_rank(!(partition != rebuilt)));

    // A duplicate of the communicator has the same ranks in the same order
    MPI_Comm duplicate = MPI_COMM_NULL;
    MPI_Comm_dup(comm, &duplicate);

    bool same_on_duplicate = false;

    {
        const Partition2 on_duplicate(duplicate, {num_0, num_1}, {size, 1});

        same_on_duplicate =
            partition == on_duplicate && on_duplicate == partition;
    }

    MPI_Comm_free(&duplicate);
    REQUIRE(on_every_rank(same_on_duplicate));

    // The same ranks in the opposite order hold other elements, unless
    // there is one rank
    int rank = 0;
    MPI_Comm_rank(comm, &rank);

    MPI_Comm reversed = MPI_COMM_NULL;
    MPI_Comm_split(comm, 0, size - 1 - rank, &reversed);

    bool same_on_reversed = false;

    {
        const Partition2 on_reversed(reversed, {num_0, num_1}, {size, 1});

        same_on_reversed = partition == on_reversed || on_reversed == partition;
    }

    MPI_Comm_free(&reversed);
    REQUIRE(on_every_rank(same_on_reversed == (size == 1)));

    // One element more in a direction, and the elements of the two
    // directions exchanged, which are as many in all
    const Partition2 longer_0(comm, {num_0 + 1, num_1}, {size, 1});
    const Partition2 longer_1(comm, {num_0, num_1 + 1}, {size, 1});
    const Partition2 exchanged(comm, {num_1, num_0}, {size, 1});

    REQUIRE(on_every_rank(partition != longer_0 && longer_0 != partition));
    REQUIRE(on_every_rank(partition != longer_1 && longer_1 != partition));
    REQUIRE(on_every_rank(partition != exchanged && exchanged != partition));

    // The same elements cut along the other direction are other boxes,
    // unless there is one rank
    const Partition2 cut_along_1(comm, {num_0, num_1}, {1, size});

    REQUIRE(on_every_rank((partition == cut_along_1) == (size == 1)));
    REQUIRE(on_every_rank((cut_along_1 == partition) == (size == 1)));
}

TEST_CASE("A face of a grid in one direction is a point, and both faces of "
          "a direction with one element lie on the same elements",
          "[cartesian_partition]")
{
    const int size = num_ranks();

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    SECTION("In one direction")
    {
        // 8 elements: from 3 ranks on, some rank reaches neither end
        const CartesianPartition<1> partition(MPI_COMM_WORLD, {8}, {size});
        const CartesianPartition<1>::Box owned = partition.owned_box();
        const CartesianPartition<1>::Box lower =
            partition.owned_box_on({0, Side::lower});
        const CartesianPartition<1>::Box upper =
            partition.owned_box_on({0, Side::upper});

        int right =
            (owned.begin[0] == 0 ? lower.begin[0] == 0 && lower.end[0] == 1
                                 : lower.begin[0] == lower.end[0])
            && (owned.end[0] == 8 ? upper.begin[0] == 7 && upper.end[0] == 8
                                  : upper.begin[0] == upper.end[0]);
        std::array<int, 2> num_faces{lower.end[0] - lower.begin[0],
                                     upper.end[0] - upper.begin[0]};

        MPI_Allreduce(MPI_IN_PLACE, &right, 1, MPI_INT, MPI_LAND,
                      MPI_COMM_WORLD);
        MPI_Allreduce(MPI_IN_PLACE, num_faces.data(), 2, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);

        REQUIRE(right == 1);
        REQUIRE(num_faces[0] == 1);
        REQUIRE(num_faces[1] == 1);
    }

    SECTION("With one element in a direction")
    {
        // 8 x 1 elements: every rank reaches both faces of direction 1
        // with all its elements
        const CartesianPartition<2> partition(MPI_COMM_WORLD, {8, 1},
                                              {size, 1});
        const CartesianPartition<2>::Box owned = partition.owned_box();

        int right = 1;

        for (const Side side : {Side::lower, Side::upper}) {
            const CartesianPartition<2>::Box layer =
                partition.owned_box_on({1, side});

            right =
                right && layer.begin == owned.begin && layer.end == owned.end;
        }

        MPI_Allreduce(MPI_IN_PLACE, &right, 1, MPI_INT, MPI_LAND,
                      MPI_COMM_WORLD);

        REQUIRE(right == 1);
    }
}

TEST_CASE("Invalid partitions are rejected", "[cartesian_partition]")
{
    using Partition2 = CartesianPartition<2>;
    using Partition3 = CartesianPartition<3>;

    // Every rank passes the same arguments, so all of them throw alike
    const int size = num_ranks();
    const MPI_Comm comm = MPI_COMM_WORLD;

    // A direction without elements
    REQUIRE_THROWS_AS(Partition2(comm, {0, 4}, {size, 1}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Partition2(comm, {4, -1}, {size, 1}),
                      std::invalid_argument);

    // A direction without ranks
    REQUIRE_THROWS_AS(Partition2(comm, {8, 8}, {size, 0}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Partition2(comm, {8, 8}, {-1, -size}),
                      std::invalid_argument);

    // A grid of ranks that has not the size of the communicator
    REQUIRE_THROWS_AS(Partition2(comm, {8, 8}, {size + 1, 1}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Partition2(comm, {8, 8}, {size, 2}),
                      std::invalid_argument);

    // More ranks than elements in a direction
    REQUIRE_THROWS_AS(Partition2(comm, {size - 1, 8}, {size, 1}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Partition3(comm, {8, 8, size - 1}, {1, 1, size}),
                      std::invalid_argument);

    // As many ranks as elements in a direction
    REQUIRE_NOTHROW(Partition2(comm, {size, 8}, {size, 1}));
    REQUIRE_NOTHROW(Partition3(comm, {8, 8, size}, {1, 1, size}));

    // Too many elements for 64-bit indices, and per rank for 32-bit ones
    REQUIRE_THROWS_AS(
        Partition3(comm, {3'000'000, 3'000'000, 3'000'000}, {size, 1, 1}),
        std::invalid_argument);

    if (size <= 4) {
        REQUIRE_THROWS_AS(Partition2(comm, {2'000'000, 2'000'000}, {size, 1}),
                          std::invalid_argument);
    }

    // A rank lists the layer after its box too. When another rank follows
    // it along a direction, the layer has the elements of the box across
    // that direction: with a box one element thick, as many again. Twice
    // 2^30 elements are one more than a 32-bit index holds, and twice
    // 2^30 - 1 fit
    const int half = 1'073'741'824;

    if (size > 1) {
        REQUIRE_THROWS_AS(Partition2(comm, {size, half}, {size, 1}),
                          std::invalid_argument);
        REQUIRE_NOTHROW(Partition2(comm, {size, half - 1}, {size, 1}));
        REQUIRE_THROWS_AS(Partition2(comm, {half, size}, {1, size}),
                          std::invalid_argument);
        REQUIRE_NOTHROW(Partition2(comm, {half - 1, size}, {1, size}));
    }
    else {
        // A rank alone lists its own elements, as many as the index holds
        REQUIRE_NOTHROW(Partition2(comm, {1, 2 * (half - 1) + 1}, {1, 1}));
    }
}

TEST_CASE("Ranks evaluating their own elements cover the grid",
          "[cartesian_partition]")
{
    // Degrees 1 and 2 on 5 x 4 elements, with integer knots
    const TensorBSpline<2> basis(
        {BSpline(KnotVector(1, {0, 0, 1, 2, 3, 4, 5, 5})),
         BSpline(KnotVector(2, {0, 0, 0, 1, 2, 3, 4, 4, 4}))});

    const int size = num_ranks();

    // A grid of ranks on 5 x 4 elements for each number of ranks the tests
    // run on
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> partition(
        MPI_COMM_WORLD,
        {basis.bspline(0).knot_vector().num_elements(),
         basis.bspline(1).knot_vector().num_elements()},
        grids.at(size));

    REQUIRE(partition.num_elements() == basis.num_elements());

    // Each rank evaluates the elements of its own box only
    double sum = weighted_sum(basis, partition.owned_box());

    MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    // The same as one rank evaluating every element. The values are sums of
    // fractions of powers of two, so the comparison is exact in any order
    REQUIRE(sum == weighted_sum(basis, {{0, 0}, {5, 4}}));
}

TEST_CASE("The blocks of global indices are the ownership ranges of a PETSc "
          "vector",
          "[cartesian_partition]")
{
    const int size = num_ranks();

    // A grid of ranks on 5 x 4 elements for each number of ranks the tests
    // run on
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> partition(MPI_COMM_WORLD, {5, 4},
                                          grids.at(size));

    // A vector with one entry per element, each rank holding those it owns.
    // A PETSc call that fails aborts every rank
    PetscInt num_owned = 0;
    PetscInt num_elements = 0;
    PetscCallAbort(MPI_COMM_WORLD,
                   PetscIntCast(partition.num_owned(), &num_owned));
    PetscCallAbort(MPI_COMM_WORLD,
                   PetscIntCast(partition.num_elements(), &num_elements));

    Vec vector = nullptr;
    PetscCallAbort(MPI_COMM_WORLD, VecCreateMPI(partition.comm(), num_owned,
                                                num_elements, &vector));

    PetscInt begin = 0;
    PetscInt end = 0;
    PetscCallAbort(MPI_COMM_WORLD, VecGetOwnershipRange(vector, &begin, &end));

    // Destroying the vector is collective: every rank does it here
    PetscCallAbort(MPI_COMM_WORLD, VecDestroy(&vector));

    // Each rank compares its own range, and one that differs makes all fail
    const std::array<std::int64_t, 2> range = partition.owned_range();
    int same = (begin == range[0] && end == range[1]) ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &same, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    REQUIRE(same == 1);
}

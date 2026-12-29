/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/spaces/function_space.hpp>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::FunctionPartition;
using iguanax::FunctionSpace;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::Pattern;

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

/// @brief Whether the index map of a space is that of the partition of its
///        functions: the same number of functions, the same block of the
///        calling rank and the same global index of every function that the
///        rank holds
template<int d>
bool numbering_matches(const FunctionSpace<d>& space,
                       const FunctionPartition<d>& functions)
{
    const IndexMap expected = functions.index_map();
    const IndexMap& map = space.index_map();

    return map.num_global() == expected.num_global()
           && map.owned_range() == expected.owned_range()
           && std::ranges::equal(map.local_to_global(),
                                 expected.local_to_global());
}

/// @brief Whether the box of the functions that the calling rank owns in a
///        space is that of the partition of its functions
template<int d>
bool owned_functions_match(const FunctionSpace<d>& space,
                           const FunctionPartition<d>& functions)
{
    const typename FunctionPartition<d>::Box box = space.owned_functions();
    const typename FunctionPartition<d>::Box expected = functions.owned_box();

    return box.begin == expected.begin && box.end == expected.end;
}

/// @brief Whether a space lists, on every element of the calling rank and
///        on those just after them, the functions that its map lists
template<int d>
bool lists_match(const FunctionSpace<d>& space,
                 const DofMap<d>& dof_map,
                 const CartesianPartition<d>& elements)
{
    // After the elements of the rank comes, for each direction where the
    // grid goes on, the layer of elements one past its box
    const auto [begin, end] = elements.owned_box();
    std::int32_t num_elements = elements.num_owned();

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            num_elements += elements.num_owned() / (end[k] - begin[k]);
        }
    }

    bool match = true;

    for (std::int32_t e = 0; match && e < num_elements; ++e) {
        match = std::ranges::equal(space.dofs_on(e), dof_map.dofs_on(e));
    }

    return match;
}

/// @brief Whether the stencil of every function that the calling rank owns
///        in a space, among the functions of another space, is the one that
///        the partitions of their functions give, in the same order and
///        with the same number returned, for either pattern
template<int d>
bool stencils_match(const FunctionSpace<d>& rows,
                    const FunctionSpace<d>& columns,
                    const FunctionPartition<d>& row_functions,
                    const FunctionPartition<d>& column_functions)
{
    // The rows of the rank are the functions of its box
    const typename FunctionPartition<d>::Box box = row_functions.owned_box();
    std::int32_t num_rows = 1;

    for (int k = 0; k < d; ++k) {
        num_rows *= box.end[k] - box.begin[k];
    }

    std::vector<std::int64_t> stencil;
    std::vector<std::int64_t> expected;
    bool match = true;

    // Loop over the rows r of the rank
    for (std::int32_t r = 0; match && r < num_rows; ++r) {
        for (const Pattern pattern : {Pattern::elements, Pattern::faces}) {
            const std::size_t num_shared =
                rows.stencil_of(r, columns, pattern, {}, stencil);
            const std::size_t num_expected = row_functions.stencil_of(
                r, column_functions, pattern, {}, expected);

            match = match && num_shared == num_expected && stencil == expected;
        }
    }

    return match;
}

/// @brief Whether a space lists, for the face after every element of the
///        calling rank along every direction where the grid goes on, the
///        functions active on the element or on the one after it, once each
///        and ordered as their multi-indices with direction 0 fastest: along
///        the direction, from the first function of the element to the last
///        one of the element after it. Each is looked for by its place in
///        the box of the functions that the rank holds
template<int d>
bool faces_match(const FunctionSpace<d>& space,
                 const std::array<KnotVector, d>& knots,
                 const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();

    // Box of the functions that the rank holds: in each direction, from the
    // first one active on its first element to the last one active on the
    // element after its last one, or on its last one where the grid ends
    std::array<int, d> local_begin;
    std::array<int, d> local_width;

    for (int k = 0; k < d; ++k) {
        const int after = std::min(end[k], knots[k].num_elements() - 1);

        local_begin[k] = knots[k].first_active(begin[k]);
        local_width[k] = knots[k].element_span(after) + 1 - local_begin[k];
    }

    std::vector<std::int32_t> dofs;
    bool match = true;

    // Loop over the elements e of the rank, with direction 0 fastest
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        std::array<int, d> element;
        std::int32_t rest = e;

        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];

            element[k] = begin[k] + rest % width;
            rest /= width;
        }

        // Loop over the directions k along which the grid goes on
        for (int k = 0; k < d; ++k) {
            if (element[k] + 1 == knots[k].num_elements()) {
                continue;
            }

            space.dofs_across(e, k, dofs);

            // Functions of the face in each direction: the first one, and
            // their number
            std::array<int, d> first;
            std::array<int, d> width;
            std::int32_t size = 1;

            for (int l = 0; l < d; ++l) {
                const int last_element = l == k ? element[l] + 1 : element[l];

                first[l] = knots[l].first_active(element[l]);
                width[l] = knots[l].element_span(last_element) + 1 - first[l];
                size *= width[l];
            }

            match = match && static_cast<std::int32_t>(dofs.size()) == size;

            // Loop over the functions u of the face
            for (std::int32_t u = 0; match && u < size; ++u) {
                std::int32_t rest_of_u = u;
                std::int32_t expected = 0;
                std::int32_t stride = 1;

                for (int l = 0; l < d; ++l) {
                    const int i_l = first[l] + rest_of_u % width[l];

                    expected += stride * (i_l - local_begin[l]);
                    stride *= local_width[l];
                    rest_of_u /= width[l];
                }

                match = dofs[u] == expected;
            }
        }
    }

    return match;
}

} // namespace

TEST_CASE("A function space gives the numbering, the lists and the stencils "
          "of its parts",
          "[function_space]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degrees 3 and 2 on the same 8 elements, the second with a double
        // knot
        const KnotVector cubic(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
        const KnotVector quadratic(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0,
                                       5.0, 6.0, 7.0, 8.0, 8.0, 8.0});
        const std::array<KnotVector, 1> knots{cubic};
        const std::array<KnotVector, 1> other_knots{quadratic};

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
        const FunctionSpace<1> space(knots, elements);
        const FunctionSpace<1> other_space(other_knots, elements);

        // The parts of both spaces, built on their own
        const FunctionPartition<1> functions(knots, elements);
        const FunctionPartition<1> other_functions(other_knots, elements);
        const DofMap<1> dof_map(knots, elements);
        const DofMap<1> other_dof_map(other_knots, elements);

        // The index map and the box of the owned functions are those of
        // the partition of the functions
        REQUIRE(on_every_rank(numbering_matches(space, functions)));
        REQUIRE(on_every_rank(numbering_matches(other_space, other_functions)));
        REQUIRE(on_every_rank(owned_functions_match(space, functions)));
        REQUIRE(
            on_every_rank(owned_functions_match(other_space, other_functions)));

        // The functions of every element are those of the map
        REQUIRE(on_every_rank(lists_match(space, dof_map, elements)));
        REQUIRE(
            on_every_rank(lists_match(other_space, other_dof_map, elements)));

        // The stencils between two different spaces, both ways
        REQUIRE(on_every_rank(
            stencils_match(space, other_space, functions, other_functions)));
        REQUIRE(on_every_rank(
            stencils_match(other_space, space, other_functions, functions)));
    }

    SECTION("In two directions")
    {
        // Degree 2 with a double knot in direction 0 and degree 1 in
        // direction 1, on 5 x 3 elements of different lengths, and a space
        // of degree 3 in direction 0 with other repeated knots on the same
        // elements, so that the ranks cut its functions elsewhere
        const std::array<KnotVector, 2> knots{
            KnotVector(2,
                       {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
        const std::array<KnotVector, 2> other_knots{
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 4.0,
                           5.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
        const std::map<int, CartesianPartition<2>::MultiIndex> grids{
            {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));
        const FunctionSpace<2> space(knots, elements);
        const FunctionSpace<2> other_space(other_knots, elements);

        // The parts of both spaces, built on their own
        const FunctionPartition<2> functions(knots, elements);
        const FunctionPartition<2> other_functions(other_knots, elements);
        const DofMap<2> dof_map(knots, elements);
        const DofMap<2> other_dof_map(other_knots, elements);

        // The index map and the box of the owned functions are those of
        // the partition of the functions
        REQUIRE(on_every_rank(numbering_matches(space, functions)));
        REQUIRE(on_every_rank(numbering_matches(other_space, other_functions)));
        REQUIRE(on_every_rank(owned_functions_match(space, functions)));
        REQUIRE(
            on_every_rank(owned_functions_match(other_space, other_functions)));

        // The functions of every element are those of the map
        REQUIRE(on_every_rank(lists_match(space, dof_map, elements)));
        REQUIRE(
            on_every_rank(lists_match(other_space, other_dof_map, elements)));

        // The stencils between two different spaces, both ways
        REQUIRE(on_every_rank(
            stencils_match(space, other_space, functions, other_functions)));
        REQUIRE(on_every_rank(
            stencils_match(other_space, space, other_functions, functions)));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and
        // degree 1 in every direction on the same elements
        const std::array<KnotVector, 3> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::array<KnotVector, 3> other_knots{
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 2.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {2, 1, 2}},
            {8, {2, 2, 2}}};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));
        const FunctionSpace<3> space(knots, elements);
        const FunctionSpace<3> other_space(other_knots, elements);

        // The parts of both spaces, built on their own
        const FunctionPartition<3> functions(knots, elements);
        const FunctionPartition<3> other_functions(other_knots, elements);
        const DofMap<3> dof_map(knots, elements);
        const DofMap<3> other_dof_map(other_knots, elements);

        // The index map and the box of the owned functions are those of
        // the partition of the functions
        REQUIRE(on_every_rank(numbering_matches(space, functions)));
        REQUIRE(on_every_rank(numbering_matches(other_space, other_functions)));
        REQUIRE(on_every_rank(owned_functions_match(space, functions)));
        REQUIRE(
            on_every_rank(owned_functions_match(other_space, other_functions)));

        // The functions of every element are those of the map
        REQUIRE(on_every_rank(lists_match(space, dof_map, elements)));
        REQUIRE(
            on_every_rank(lists_match(other_space, other_dof_map, elements)));

        // The stencils between two different spaces, both ways
        REQUIRE(on_every_rank(
            stencils_match(space, other_space, functions, other_functions)));
        REQUIRE(on_every_rank(
            stencils_match(other_space, space, other_functions, functions)));
    }
}

TEST_CASE("A function space lists the functions of the face after each of "
          "its elements: those of the element and of the one after it, once "
          "each",
          "[function_space]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degree 3 with a double and a triple knot, degree 1 with a double
        // knot, which leaves two elements without a function in common, and
        // degree 0, on the same 8 elements
        const std::array<KnotVector, 1> cubic{
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0,
                           5.0, 5.0, 6.0, 7.0, 8.0, 8.0, 8.0, 8.0})};
        const std::array<KnotVector, 1> broken{KnotVector(
            1, {0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0})};
        const std::array<KnotVector, 1> constant{
            KnotVector(0, {0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0})};
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(on_every_rank(faces_match<1>(FunctionSpace<1>(cubic, elements),
                                             cubic, elements)));
        REQUIRE(on_every_rank(faces_match<1>(FunctionSpace<1>(broken, elements),
                                             broken, elements)));
        REQUIRE(on_every_rank(faces_match<1>(
            FunctionSpace<1>(constant, elements), constant, elements)));
    }

    SECTION("In two directions")
    {
        // Degree 2 with a double knot in direction 0 and degree 1 in
        // direction 1, on 5 x 3 elements of different lengths, and degree 1
        // with a double knot in each direction on the same elements
        const std::array<KnotVector, 2> knots{
            KnotVector(2,
                       {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
        const std::array<KnotVector, 2> broken{
            KnotVector(1, {0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 0.25, 2.0, 2.0})};
        const std::map<int, CartesianPartition<2>::MultiIndex> grids{
            {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(on_every_rank(faces_match<2>(FunctionSpace<2>(knots, elements),
                                             knots, elements)));
        REQUIRE(on_every_rank(faces_match<2>(FunctionSpace<2>(broken, elements),
                                             broken, elements)));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const std::array<KnotVector, 3> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::map<int, CartesianPartition<3>::MultiIndex> grids{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {2, 1, 2}},
            {8, {2, 2, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids.at(size));

        REQUIRE(on_every_rank(faces_match<3>(FunctionSpace<3>(knots, elements),
                                             knots, elements)));
    }
}

TEST_CASE("Spaces have the same elements when their partition and their "
          "breakpoints agree",
          "[function_space]")
{
    const int size = num_ranks();

    // Degree 3 in direction 0 and degree 2 with a double knot in direction
    // 1, on 8 x 8 elements, which every grid of ranks below can cut
    const KnotVector cubic(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                               7.0, 8.0, 8.0, 8.0, 8.0});
    const KnotVector quadratic(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0});
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 8},
                                         grids.at(size));
    const FunctionSpace<2> space({cubic, quadratic}, elements);

    // Every rank compares replicated data, so the answers agree on all of
    // them. They are reduced all the same, so that a wrong answer on one
    // rank fails on every rank
    REQUIRE(on_every_rank(space.has_elements_of(space)));

    // Other degrees and other repeated knots on the same breakpoints
    const FunctionSpace<2> other_degrees({quadratic, cubic}, elements);

    REQUIRE(on_every_rank(space.has_elements_of(other_degrees)
                          && other_degrees.has_elements_of(space)));

    // Another partition, built from the same arguments
    const CartesianPartition<2> same_elements(MPI_COMM_WORLD, {8, 8},
                                              grids.at(size));
    const FunctionSpace<2> rebuilt({cubic, quadratic}, same_elements);

    REQUIRE(on_every_rank(space.has_elements_of(rebuilt)
                          && rebuilt.has_elements_of(space)));

    // A duplicate of the communicator has the same ranks in the same
    // order. What is built on it is destroyed before it is freed
    MPI_Comm duplicate = MPI_COMM_NULL;
    MPI_Comm_dup(MPI_COMM_WORLD, &duplicate);

    bool same_on_duplicate = false;

    {
        const CartesianPartition<2> duplicate_elements(duplicate, {8, 8},
                                                       grids.at(size));
        const FunctionSpace<2> duplicate_space({cubic, quadratic},
                                               duplicate_elements);

        same_on_duplicate = space.has_elements_of(duplicate_space)
                            && duplicate_space.has_elements_of(space);
    }

    MPI_Comm_free(&duplicate);

    REQUIRE(on_every_rank(same_on_duplicate));

    // The same number of elements with one breakpoint moved: the one at 3
    // in direction 0, and the last one in direction 1
    const KnotVector shifted(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.5, 4.0, 5.0,
                                 6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
    const KnotVector stretched(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 9.0, 9.0, 9.0});
    const FunctionSpace<2> shifted_space({shifted, quadratic}, elements);
    const FunctionSpace<2> stretched_space({cubic, stretched}, elements);

    REQUIRE(on_every_rank(!space.has_elements_of(shifted_space)
                          && !shifted_space.has_elements_of(space)));
    REQUIRE(on_every_rank(!space.has_elements_of(stretched_space)
                          && !stretched_space.has_elements_of(space)));

    // The first breakpoint of a direction moved, which only its first
    // element tells
    const KnotVector early(3, {-1.0, -1.0, -1.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                               6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
    const FunctionSpace<2> early_space({early, quadratic}, elements);

    REQUIRE(on_every_rank(!space.has_elements_of(early_space)
                          && !early_space.has_elements_of(space)));

    // Fewer elements in direction 1, whose breakpoints are the first ones
    // of the space
    const KnotVector short_quadratic(
        2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0, 4.0});
    const CartesianPartition<2> fewer_elements(MPI_COMM_WORLD, {8, 4},
                                               grids.at(size));
    const FunctionSpace<2> shorter({cubic, short_quadratic}, fewer_elements);

    REQUIRE(on_every_rank(!space.has_elements_of(shorter)
                          && !shorter.has_elements_of(space)));

    // The same ranks in the opposite order partition otherwise, although
    // they are the same processes
    if (size > 1) {
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        MPI_Comm reversed = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - rank, &reversed);

        bool same_on_reversed = true;

        {
            const CartesianPartition<2> reversed_elements(reversed, {8, 8},
                                                          grids.at(size));
            const FunctionSpace<2> reversed_space({cubic, quadratic},
                                                  reversed_elements);

            same_on_reversed = space.has_elements_of(reversed_space)
                               || reversed_space.has_elements_of(space);
        }

        MPI_Comm_free(&reversed);

        REQUIRE(on_every_rank(!same_on_reversed));
    }

    // Another grid of ranks on the same elements, when the number of ranks
    // allows two grids
    const std::map<int, CartesianPartition<2>::MultiIndex> other_grids{
        {2, {1, 2}}, {3, {1, 3}}, {4, {4, 1}}, {8, {2, 4}}};

    if (other_grids.contains(size)) {
        const CartesianPartition<2> other_elements(MPI_COMM_WORLD, {8, 8},
                                                   other_grids.at(size));
        const FunctionSpace<2> regridded({cubic, quadratic}, other_elements);

        REQUIRE(on_every_rank(!space.has_elements_of(regridded)
                              && !regridded.has_elements_of(space)));
    }
}

TEST_CASE("A space whose knot vectors have not the elements of the partition "
          "is refused",
          "[function_space]")
{
    const int size = num_ranks();

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // A knot vector of 8 elements on a partition of 9: the arguments are
    // the same on every rank, so all of them throw alike
    const KnotVector cubic(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                               7.0, 8.0, 8.0, 8.0, 8.0});
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {9}, {size});

    REQUIRE_THROWS_AS(FunctionSpace<1>({cubic}, elements),
                      std::invalid_argument);

    // A degree above the largest one of a basis, on its 9 elements
    const KnotVector steep(11, {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0,
                                5.0, 6.0, 7.0, 8.0, 9.0, 9.0, 9.0, 9.0,
                                9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0});

    REQUIRE_THROWS_AS(FunctionSpace<1>({steep}, elements),
                      std::invalid_argument);
}

TEST_CASE("A space moved into a list keeps its numbering, its lists and its "
          "stencils",
          "[function_space]")
{
    const int size = num_ranks();
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // A list that grows moves its spaces, which it could not copy
    static_assert(std::is_nothrow_move_constructible_v<FunctionSpace<2>>);
    static_assert(!std::is_copy_constructible_v<FunctionSpace<2>>);

    // Two spaces on 5 x 3 elements, with other repeated knots
    const std::array<KnotVector, 2> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
        KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
    const std::array<KnotVector, 2> other_knots{
        KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 4.0, 5.0,
                       5.0, 5.0, 5.0}),
        KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));

    // The first space moves into the list, and again when the list grows
    FunctionSpace<2> space(knots, elements);
    std::vector<FunctionSpace<2>> spaces;
    spaces.push_back(std::move(space));
    spaces.reserve(spaces.capacity() + 1);
    spaces.emplace_back(other_knots, elements);

    // Their parts, built on their own
    const FunctionPartition<2> functions(knots, elements);
    const FunctionPartition<2> other_functions(other_knots, elements);
    const DofMap<2> dof_map(knots, elements);
    const DofMap<2> other_dof_map(other_knots, elements);

    REQUIRE(on_every_rank(spaces[0].has_elements_of(spaces[1])));
    REQUIRE(on_every_rank(numbering_matches(spaces[0], functions)));
    REQUIRE(on_every_rank(numbering_matches(spaces[1], other_functions)));
    REQUIRE(on_every_rank(owned_functions_match(spaces[0], functions)));
    REQUIRE(on_every_rank(lists_match(spaces[0], dof_map, elements)));
    REQUIRE(on_every_rank(lists_match(spaces[1], other_dof_map, elements)));
    REQUIRE(on_every_rank(
        stencils_match(spaces[0], spaces[1], functions, other_functions)));
    REQUIRE(on_every_rank(
        stencils_match(spaces[1], spaces[0], other_functions, functions)));
}

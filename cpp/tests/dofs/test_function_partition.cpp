/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscsf.h>
#include <petscvec.h>

using iguanax::CartesianPartition;
using iguanax::FunctionPartition;
using iguanax::IndexMap;
using iguanax::KnotVector;

namespace
{

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Stops every rank when a PETSc call fails
void check(PetscErrorCode code)
{
    PetscCallAbort(MPI_COMM_WORLD, code);
}

/// @brief Knot vectors of a space on 5 x 3 elements of different lengths:
///        degree 2 with a double knot in direction 0, and degree 1 in
///        direction 1
std::array<KnotVector, 2> space()
{
    return {
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
        KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
}

/// @brief Last element on which a function of a knot vector is active
int last_element(const KnotVector& knots, int function)
{
    int element = knots.num_elements() - 1;

    // Skip the elements whose first active function comes after it
    while (knots.first_active(element) > function) {
        --element;
    }

    return element;
}

/// @brief Functions that the calling rank holds, owned and ghost: those
///        active on its elements
template<int d>
typename CartesianPartition<d>::Box local_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = knots[k].element_span(end[k] - 1) + 1;
    }

    return box;
}

/// @brief Values of the local indices of the calling rank, owned and ghost,
///        from the values that every rank owns: a ghost update
std::vector<PetscScalar> update_ghosts(const IndexMap& map,
                                       const std::vector<PetscScalar>& owned)
{
    PetscInt num_owned = 0;
    PetscInt num_global = 0;
    PetscInt num_local = 0;
    check(PetscIntCast(map.num_owned(), &num_owned));
    check(PetscIntCast(map.num_global(), &num_global));
    check(PetscIntCast(map.num_local(), &num_local));

    // The owners, one block of global indices per rank
    PetscLayout layout = nullptr;
    check(PetscLayoutCreate(map.comm(), &layout));
    check(PetscLayoutSetLocalSize(layout, num_owned));
    check(PetscLayoutSetSize(layout, num_global));
    check(PetscLayoutSetUp(layout));

    // Every local index points at its owner through its global index, as
    // PETSc takes it, which may be narrower
    const std::span<const std::int64_t> global = map.local_to_global();
    std::vector<PetscInt> remote(global.size());

    for (std::size_t l = 0; l < global.size(); ++l) {
        check(PetscIntCast(global[l], &remote[l]));
    }

    PetscSF star_forest = nullptr;
    check(PetscSFCreate(map.comm(), &star_forest));
    check(PetscSFSetGraphLayout(star_forest, layout, num_local, nullptr,
                                PETSC_COPY_VALUES, remote.data()));

    std::vector<PetscScalar> local(map.num_local(), -1.0);
    check(PetscSFBcastBegin(star_forest, MPIU_SCALAR, owned.data(),
                            local.data(), MPI_REPLACE));
    check(PetscSFBcastEnd(star_forest, MPIU_SCALAR, owned.data(), local.data(),
                          MPI_REPLACE));

    check(PetscSFDestroy(&star_forest));
    check(PetscLayoutDestroy(&layout));

    return local;
}

/// @brief Whether every local index of the calling rank receives, in a
///        ghost update, the global index its map gives it
bool ghosts_match_owners(const IndexMap& map)
{
    // Every rank fills the indices it owns with their global indices
    const std::array<std::int64_t, 2> range = map.owned_range();
    std::vector<PetscScalar> owned(map.num_owned());

    for (std::size_t n = 0; n < owned.size(); ++n) {
        owned[n] = static_cast<PetscScalar>(range[0] + std::int64_t(n));
    }

    const std::vector<PetscScalar> local = update_ghosts(map, owned);
    const std::span<const std::int64_t> global = map.local_to_global();

    bool match = true;

    for (std::size_t l = 0; match && l < global.size(); ++l) {
        match = local[l] == static_cast<PetscScalar>(global[l]);
    }

    return match;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

} // namespace

TEST_CASE("Each function belongs to the rank of the last element of its "
          "support",
          "[function_partition]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // A grid of ranks on the 5 x 3 elements of the space for 1 to 4 ranks
    const std::array<KnotVector, 2> knots = space();
    const std::vector<CartesianPartition<2>::MultiIndex> grids{
        {1, 1}, {2, 1}, {3, 1}, {2, 2}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids[size - 1]);
    const IndexMap map = FunctionPartition<2>(knots, elements).index_map();

    const int n_0 = knots[0].num_functions();
    const int n_1 = knots[1].num_functions();

    // The numbering, worked out function by function on every rank: the
    // ranks in order, each numbering the functions whose last element it
    // owns, with direction 0 fastest
    std::vector<std::int64_t> expected(n_0 * n_1);
    std::vector<std::int64_t> first_of_rank(size + 1);
    std::int64_t next = 0;

    // Loop over the ranks
    for (int rank = 0; rank < size; ++rank) {
        first_of_rank[rank] = next;

        // Loop over the functions i_1 of direction 1
        for (int i_1 = 0; i_1 < n_1; ++i_1) {
            // Loop over the functions i_0 of direction 0
            for (int i_0 = 0; i_0 < n_0; ++i_0) {
                const int owner = elements.owner(
                    {last_element(knots[0], i_0), last_element(knots[1], i_1)});

                if (owner == rank) {
                    expected[i_0 + n_0 * i_1] = next;
                    ++next;
                }
            }
        }
    }

    first_of_rank[size] = next;

    // Each rank owns its block, and holds the functions active on its
    // elements, numbered locally with direction 0 fastest
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const std::array<std::int64_t, 2> range = map.owned_range();
    const std::span<const std::int64_t> global = map.local_to_global();
    const auto [begin, end] = local_functions<2>(knots, elements);

    bool consistent =
        map.num_global() == n_0 * n_1 && range[0] == first_of_rank[rank]
        && range[1] == first_of_rank[rank + 1]
        && map.num_owned() == range[1] - range[0]
        && map.num_local() == (end[0] - begin[0]) * (end[1] - begin[1])
        && std::ssize(global) == map.num_local();
    std::size_t l = 0;

    // Loop over the functions of the local box
    for (int i_1 = begin[1]; consistent && i_1 < end[1]; ++i_1) {
        for (int i_0 = begin[0]; consistent && i_0 < end[0]; ++i_0) {
            consistent = global[l] == expected[i_0 + n_0 * i_1];
            ++l;
        }
    }

    REQUIRE(on_every_rank(consistent));

    // A PETSc vector with these local sizes has these ownership ranges
    PetscInt num_owned = 0;
    PetscInt num_global = 0;
    check(PetscIntCast(map.num_owned(), &num_owned));
    check(PetscIntCast(map.num_global(), &num_global));

    Vec vector = nullptr;
    check(VecCreateMPI(map.comm(), num_owned, num_global, &vector));

    PetscInt first = 0;
    PetscInt last = 0;
    check(VecGetOwnershipRange(vector, &first, &last));
    check(VecDestroy(&vector));

    REQUIRE(on_every_rank(first == range[0] && last == range[1]));
}

TEST_CASE("In three directions, the functions are numbered by the same rule",
          "[function_partition]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and a
    // grid of ranks for 1 to 4 ranks
    const std::array<KnotVector, 3> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
        KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
        KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
    const std::vector<CartesianPartition<3>::MultiIndex> grids_3d{
        {1, 1, 1}, {1, 2, 1}, {3, 1, 1}, {2, 1, 2}};

    const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                         grids_3d[size - 1]);
    const IndexMap map = FunctionPartition<3>(knots, elements).index_map();

    const int n_0 = knots[0].num_functions();
    const int n_1 = knots[1].num_functions();
    const int n_2 = knots[2].num_functions();

    // The numbering, worked out function by function on every rank
    std::vector<std::int64_t> expected(n_0 * n_1 * n_2);
    std::vector<std::int64_t> first_of_rank(size + 1);
    std::int64_t next = 0;

    // Loop over the ranks, and over the functions with direction 0 fastest
    for (int rank = 0; rank < size; ++rank) {
        first_of_rank[rank] = next;

        for (int i_2 = 0; i_2 < n_2; ++i_2) {
            for (int i_1 = 0; i_1 < n_1; ++i_1) {
                for (int i_0 = 0; i_0 < n_0; ++i_0) {
                    const int owner =
                        elements.owner({last_element(knots[0], i_0),
                                        last_element(knots[1], i_1),
                                        last_element(knots[2], i_2)});

                    if (owner == rank) {
                        expected[i_0 + n_0 * (i_1 + n_1 * i_2)] = next;
                        ++next;
                    }
                }
            }
        }
    }

    first_of_rank[size] = next;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Each rank owns its block and holds the functions active on its
    // elements, numbered locally with direction 0 fastest
    const std::array<std::int64_t, 2> range = map.owned_range();
    const std::span<const std::int64_t> global = map.local_to_global();
    const auto [begin, end] = local_functions<3>(knots, elements);
    const int width_0 = end[0] - begin[0];
    const int width_1 = end[1] - begin[1];
    const int width_2 = end[2] - begin[2];

    bool numbered = map.num_global() == n_0 * n_1 * n_2
                    && range[0] == first_of_rank[rank]
                    && range[1] == first_of_rank[rank + 1]
                    && map.num_local() == width_0 * width_1 * width_2;
    std::size_t l = 0;

    // Loop over the functions of the local box
    for (int i_2 = begin[2]; numbered && i_2 < end[2]; ++i_2) {
        for (int i_1 = begin[1]; numbered && i_1 < end[1]; ++i_1) {
            for (int i_0 = begin[0]; numbered && i_0 < end[0]; ++i_0) {
                numbered = global[l] == expected[i_0 + n_0 * (i_1 + n_1 * i_2)];
                ++l;
            }
        }
    }

    REQUIRE(on_every_rank(numbered));
}

TEST_CASE("The ghost functions of a rank receive the values of their owners",
          "[function_partition]")
{
    const int size = num_ranks();

    SECTION("The functions of a space in two directions")
    {
        // On two rows of ranks when their number is even
        const int num_rows = (size % 2 == 0) ? 2 : 1;

        if (size / num_rows > 5) {
            SKIP("Written for at most 5 ranks in a row");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             {size / num_rows, num_rows});
        const IndexMap map =
            FunctionPartition<2>(space(), elements).index_map();

        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }

    SECTION("Ranges of one element, whose ghosts come from far ranks")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degree 3 on 8 elements: a function spans up to 4 ranks
        const KnotVector knots(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
        const IndexMap map =
            FunctionPartition<1>({knots}, elements).index_map();

        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }
}

TEST_CASE("A space that does not match the partition is rejected",
          "[function_partition]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // Every rank is given the same arguments, so every rank throws
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {4}, {size});
    const KnotVector four_elements(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0});
    const KnotVector five_elements(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0});

    REQUIRE_NOTHROW(FunctionPartition<1>({four_elements}, elements));
    REQUIRE_THROWS_AS(FunctionPartition<1>({five_elements}, elements),
                      std::invalid_argument);
}

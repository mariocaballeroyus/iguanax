/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::CartesianPartition;
using iguanax::DofMap;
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

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

} // namespace

TEST_CASE("Each element lists its functions by their place in the local box",
          "[dof_map]")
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
    const DofMap<3> dof_map(knots, elements);

    // The functions that the rank holds, those active on its elements
    const auto [begin, end] = local_functions<3>(knots, elements);
    const int width_0 = end[0] - begin[0];
    const int width_1 = end[1] - begin[1];

    // The elements of a rank follow their global indices, and the
    // functions of each are found by their place in the local box, in the
    // order of the rows of the basis: direction 0 fastest
    const auto [first, last] = elements.owned_box();
    const std::int64_t first_element = elements.owned_range()[0];
    bool found = true;

    // Loop over the elements of the rank
    for (int e_2 = first[2]; e_2 < last[2]; ++e_2) {
        for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
            for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
                const std::int64_t element =
                    elements.global_index({e_0, e_1, e_2}) - first_element;
                const std::span<const std::int32_t> dofs =
                    dof_map.dofs_on(static_cast<std::int32_t>(element));

                found = found && std::ssize(dofs) == 3 * 2 * 2;
                std::size_t r = 0;

                // Loop over the active functions r_2, r_1 and r_0
                for (int r_2 = 0; found && r_2 < 2; ++r_2) {
                    for (int r_1 = 0; found && r_1 < 2; ++r_1) {
                        for (int r_0 = 0; found && r_0 < 3; ++r_0) {
                            const int i_0 = knots[0].first_active(e_0) + r_0;
                            const int i_1 = knots[1].first_active(e_1) + r_1;
                            const int i_2 = knots[2].first_active(e_2) + r_2;
                            const int place =
                                (i_0 - begin[0])
                                + width_0
                                      * ((i_1 - begin[1])
                                         + width_1 * (i_2 - begin[2]));

                            found = dofs[r] == place;
                            ++r;
                        }
                    }
                }
            }
        }
    }

    REQUIRE(on_every_rank(found));
}

TEST_CASE("In one direction, each element lists four functions in a row",
          "[dof_map]")
{
    const int size = num_ranks();

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // Degree 3 on 8 elements, so that 8 ranks have one each
    const KnotVector knots(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                               7.0, 8.0, 8.0, 8.0, 8.0});
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
    const DofMap<1> dof_map({knots}, elements);

    // In one direction the global index of a function is its own index,
    // so every element lists four functions in a row from its first one
    const std::span<const std::int64_t> global =
        dof_map.index_map().local_to_global();
    const auto [first, last] = elements.owned_box();
    bool listed = true;

    // Loop over the elements e_0 of the rank
    for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
        const std::span<const std::int32_t> dofs =
            dof_map.dofs_on(e_0 - first[0]);

        listed = listed && std::ssize(dofs) == 4;

        // Loop over the active functions r_0
        for (int r_0 = 0; listed && r_0 < 4; ++r_0) {
            listed = global[dofs[r_0]] == knots.first_active(e_0) + r_0;
        }
    }

    REQUIRE(on_every_rank(listed));
}

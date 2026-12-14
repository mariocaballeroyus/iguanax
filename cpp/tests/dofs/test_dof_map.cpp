/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscsf.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in a value or an integral
constexpr double tolerance = 1e-13;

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

/// @brief Indices as PETSc takes them, which may be narrower
template<typename Index>
std::vector<PetscInt> to_petsc(std::span<const Index> indices)
{
    std::vector<PetscInt> converted(indices.size());

    for (std::size_t n = 0; n < indices.size(); ++n) {
        check(PetscIntCast(indices[n], &converted[n]));
    }

    return converted;
}

/// @brief Knot vectors of one of three spaces on the same 5 x 3 elements of
///        different lengths, of degree 1 in direction 1. In direction 0:
///        degree 2 with a double knot (space 0); degree 3 with the same
///        knots, as a velocity component next to the pressure space 0
///        (space 1); degree 2 with other repeated knots, so that the ranks
///        cut its functions elsewhere (space 2)
std::array<KnotVector, 2> space(int which)
{
    const int degree_0 = (which == 1) ? 3 : 2;

    std::vector<double> knots_0(degree_0 + 1, 0.0);

    if (which == 2) {
        knots_0.insert(knots_0.end(), {1.0, 1.0, 1.5, 3.0, 3.0, 4.0});
    }
    else {
        knots_0.insert(knots_0.end(), {1.0, 1.5, 3.0, 3.0, 4.0});
    }

    knots_0.insert(knots_0.end(), degree_0 + 1, 5.0);

    return {KnotVector(degree_0, knots_0),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
}

/// @brief A grid of ranks on 5 x 3 elements for 1 to 4 ranks
const std::vector<CartesianPartition<2>::MultiIndex> grids{
    {1, 1}, {2, 1}, {3, 1}, {2, 2}};

/// @brief Greville abscissae of a knot vector of degree p >= 1: with them
///        as coefficients, the functions add up to the parameter
std::vector<double> greville(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> abscissae(knot_vector.num_functions(), 0.0);

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        for (int j = 1; j <= degree; ++j) {
            abscissae[i] += knots[i + j] / degree;
        }
    }

    return abscissae;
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

    // Every local index points at its owner through its global index
    const std::span<const std::int64_t> global = map.local_to_global();
    const std::vector<PetscInt> remote = to_petsc(global);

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

/// @brief Functions that the calling rank owns: in each direction, from
///        the first one active on its first element to the first one of
///        the next range of elements
template<int d>
typename CartesianPartition<d>::Box owned_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        const bool last_range = end[k] == knots[k].num_elements();
        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = last_range ? knots[k].num_functions()
                                : knots[k].first_active(end[k]);
    }

    return box;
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

TEST_CASE("A spline is evaluated on every element from local values",
          "[dof_map]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    const auto [knots_0, knots_1] = space(0);
    const TensorBSpline<2> basis({BSpline(knots_0), BSpline(knots_1)});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids[size - 1]);
    const DofMap<2> dof_map({knots_0, knots_1}, elements);

    // The spline u_0 + 2 u_1 has the Greville abscissae as coefficients.
    // Every rank sets those of the functions it owns, in the order of
    // their global indices
    const std::vector<double> greville_0 = greville(knots_0);
    const std::vector<double> greville_1 = greville(knots_1);
    std::vector<PetscScalar> owned;

    const auto [begin, end] = owned_functions<2>({knots_0, knots_1}, elements);

    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            owned.push_back(greville_0[i_0] + 2.0 * greville_1[i_1]);
        }
    }

    const std::vector<PetscScalar> local =
        update_ghosts(dof_map.index_map(), owned);

    // Every rank evaluates the spline on its own elements, at two points
    // per direction, from its local values alone
    const std::span<const double> t_0 = knots_0.knots();
    const std::span<const double> t_1 = knots_1.knots();
    const auto [first, last] = elements.owned_box();

    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd values;
    std::int32_t element = 0;
    double error = 0.0;

    // Loop over the elements e_1 of direction 1
    for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
        const double a_1 = t_1[knots_1.element_span(e_1)];
        const double h_1 = t_1[knots_1.element_span(e_1) + 1] - a_1;
        const std::array<double, 2> u_1{a_1 + 0.25 * h_1, a_1 + 0.75 * h_1};

        // Loop over the elements e_0 of direction 0
        for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
            const double a_0 = t_0[knots_0.element_span(e_0)];
            const double h_0 = t_0[knots_0.element_span(e_0) + 1] - a_0;
            const std::array<double, 2> u_0{a_0 + 0.25 * h_0, a_0 + 0.75 * h_0};

            basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors, values);

            // The elements of the rank are numbered in this order
            const std::span<const std::int32_t> dofs = dof_map.dofs_on(element);
            ++element;

            // Loop over the points q = q_0 + 2 q_1 of the element
            for (int q = 0; q < 4; ++q) {
                double spline = 0.0;

                // Loop over the active functions r
                for (std::size_t r = 0; r < dofs.size(); ++r) {
                    spline += values(r, q) * local[dofs[r]];
                }

                const double exact = u_0[q % 2] + 2.0 * u_1[q / 2];
                error = std::max(error, std::abs(spline - exact));
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    REQUIRE(error < tolerance);
}

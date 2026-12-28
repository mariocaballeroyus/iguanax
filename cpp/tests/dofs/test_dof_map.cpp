/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscvec.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::KnotVector;
using iguanax::TensorBSpline;
using iguanax::Vector;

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

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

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
///        active on its elements and on the elements just after them in
///        each direction
template<int d>
typename CartesianPartition<d>::Box local_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        const int after = std::min(end[k], knots[k].num_elements() - 1);

        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = knots[k].element_span(after) + 1;
    }

    return box;
}

/// @brief Boxes of the elements that the calling rank lists, in order: the
///        one it owns and then, for each direction where the grid goes on,
///        the layer of elements one past it
template<int d>
std::vector<typename CartesianPartition<d>::Box> listed_boxes(
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    std::vector<typename CartesianPartition<d>::Box> boxes{{begin, end}};

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            typename CartesianPartition<d>::Box layer{begin, end};

            layer.begin[k] = end[k];
            layer.end[k] = end[k] + 1;
            boxes.push_back(layer);
        }
    }

    return boxes;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

} // namespace

TEST_CASE("Each element of a rank, and each one just after them, lists its "
          "functions by their place in the local box",
          "[dof_map]")
{
    const int size = num_ranks();

    // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and a
    // grid of ranks for each number of ranks the tests run on
    const std::array<KnotVector, 3> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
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
    const DofMap<3> dof_map(knots, elements);

    // The functions that the rank holds, those active on its elements and
    // on the elements just after them
    const auto [begin, end] = local_functions<3>(knots, elements);
    const int width_0 = end[0] - begin[0];
    const int width_1 = end[1] - begin[1];

    // The elements of a rank follow their global indices, and after them
    // come those of each layer, each with direction 0 fastest. The functions
    // of an element are found by their place in the local box, in the order
    // of the rows of the basis: direction 0 fastest
    const std::vector<CartesianPartition<3>::Box> boxes =
        listed_boxes<3>(elements);
    const std::int64_t first_element = elements.owned_range()[0];
    std::int32_t element = 0;
    bool found = true;

    // Loop over the boxes b: the elements of the rank, then each layer
    for (std::size_t b = 0; b < boxes.size(); ++b) {
        const auto [first, last] = boxes[b];

        // Loop over the elements e_2, e_1 and e_0 of the box
        for (int e_2 = first[2]; e_2 < last[2]; ++e_2) {
            for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
                for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
                    const std::int64_t of_rank =
                        elements.global_index({e_0, e_1, e_2}) - first_element;
                    const std::span<const std::int32_t> dofs =
                        dof_map.dofs_on(element);

                    found = found && (b > 0 || element == of_rank)
                            && std::ssize(dofs) == 3 * 2 * 2;
                    ++element;

                    std::size_t r = 0;

                    // Loop over the active functions r_2, r_1 and r_0
                    for (int r_2 = 0; found && r_2 < 2; ++r_2) {
                        for (int r_1 = 0; found && r_1 < 2; ++r_1) {
                            for (int r_0 = 0; found && r_0 < 3; ++r_0) {
                                const std::array<int, 3> i{
                                    knots[0].first_active(e_0) + r_0,
                                    knots[1].first_active(e_1) + r_1,
                                    knots[2].first_active(e_2) + r_2};
                                const int place =
                                    (i[0] - begin[0])
                                    + width_0
                                          * ((i[1] - begin[1])
                                             + width_1 * (i[2] - begin[2]));

                                found = dofs[r] == place;
                                ++r;
                            }
                        }
                    }
                }
            }
        }
    }

    REQUIRE(on_every_rank(found));
}

TEST_CASE("In one direction, each element of a rank and the one after them "
          "list four functions in a row",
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

    // The element after those of the rank is listed after them, where the
    // grid goes on
    const int end_of_listed = std::min(last[0] + 1, 8);

    // Loop over the elements e_0 of the rank, and the one after them
    for (int e_0 = first[0]; e_0 < end_of_listed; ++e_0) {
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

TEST_CASE("A spline is evaluated on every element of a rank, and on those "
          "just after them, from local values",
          "[dof_map]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const auto [knots_0, knots_1] = space(0);
    const TensorBSpline<2> basis({BSpline(knots_0), BSpline(knots_1)});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const DofMap<2> dof_map({knots_0, knots_1}, elements);

    // The spline u_0 + 2 u_1 has the Greville abscissae as coefficients.
    // Every rank sets those of the functions it owns, in the order of
    // their global indices
    const std::vector<double> greville_0 = greville(knots_0);
    const std::vector<double> greville_1 = greville(knots_1);
    Vector coefficients(dof_map.index_map());

    const auto [begin, end] = owned_functions<2>({knots_0, knots_1}, elements);

    PetscScalar* owned = nullptr;
    check(VecGetArray(coefficients.vec(), &owned));

    std::size_t n = 0;

    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            owned[n] = greville_0[i_0] + 2.0 * greville_1[i_1];
            ++n;
        }
    }

    check(VecRestoreArray(coefficients.vec(), &owned));

    // Every rank receives the coefficients of its ghosts
    coefficients.update_ghosts();

    const std::span<const double> local = coefficients.local_values();

    // Every rank evaluates the spline on its own elements and on those
    // just after them, at two points per direction, from its local values
    // alone
    const std::span<const double> t_0 = knots_0.knots();
    const std::span<const double> t_1 = knots_1.knots();
    const std::vector<CartesianPartition<2>::Box> boxes =
        listed_boxes<2>(elements);

    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd values;
    std::int32_t element = 0;
    double error = 0.0;

    // Loop over the boxes: the elements of the rank, then each layer
    for (const auto& [first, last] : boxes) {
        // Loop over the elements e_1 of direction 1
        for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
            const double a_1 = t_1[knots_1.element_span(e_1)];
            const double h_1 = t_1[knots_1.element_span(e_1) + 1] - a_1;
            const std::array<double, 2> u_1{a_1 + 0.25 * h_1, a_1 + 0.75 * h_1};

            // Loop over the elements e_0 of direction 0
            for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
                const double a_0 = t_0[knots_0.element_span(e_0)];
                const double h_0 = t_0[knots_0.element_span(e_0) + 1] - a_0;
                const std::array<double, 2> u_0{a_0 + 0.25 * h_0,
                                                a_0 + 0.75 * h_0};

                basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors, values);

                // The elements are listed in this order
                const std::span<const std::int32_t> dofs =
                    dof_map.dofs_on(element);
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
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    REQUIRE(error < tolerance);
}

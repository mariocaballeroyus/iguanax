/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>

#include <array>
#include <cmath>
#include <map>
#include <span>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>

using Catch::Matchers::WithinRel;
using iguanax::CartesianPartition;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::Quadrature;

namespace
{

/// @brief Round-off allowed in an integral, relative to its value
constexpr double tolerance = 1e-14;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Start and end of an element of a knot vector
std::array<double, 2> ends_of(const KnotVector& knot_vector, int element)
{
    const std::span<const double> knots = knot_vector.knots();
    const int s = knot_vector.element_span(element);

    return {knots[s], knots[s + 1]};
}

} // namespace

TEST_CASE("Polynomials are integrated exactly over an element", "[quadrature]")
{
    // Integrals of u^3 on [0.5, 3], of u^5 on [1, 4] and of u^7 on
    // [-1, 1.5], which 2, 3 and 4 points integrate exactly
    const double exact_0 = (std::pow(3.0, 4) - std::pow(0.5, 4)) / 4.0;
    const double exact_1 = (std::pow(4.0, 6) - 1.0) / 6.0;
    const double exact_2 = (std::pow(1.5, 8) - 1.0) / 8.0;

    Eigen::MatrixXd points;
    Eigen::VectorXd weights;

    SECTION("In one direction")
    {
        const Quadrature<1> quadrature({GaussLegendre(2)});
        quadrature.map_to({0.5}, {3.0}, points, weights);

        double integral = 0.0;

        for (Eigen::Index q = 0; q < weights.size(); ++q) {
            integral += weights[q] * std::pow(points(0, q), 3);
        }

        REQUIRE_THAT(integral, WithinRel(exact_0, tolerance));
    }

    SECTION("In two directions")
    {
        const Quadrature<2> quadrature({GaussLegendre(2), GaussLegendre(3)});
        quadrature.map_to({0.5, 1.0}, {3.0, 4.0}, points, weights);

        double integral = 0.0;

        for (Eigen::Index q = 0; q < weights.size(); ++q) {
            integral += weights[q] * std::pow(points(0, q), 3)
                        * std::pow(points(1, q), 5);
        }

        REQUIRE_THAT(integral, WithinRel(exact_0 * exact_1, tolerance));
    }

    SECTION("In three directions")
    {
        const Quadrature<3> quadrature(
            {GaussLegendre(2), GaussLegendre(3), GaussLegendre(4)});
        quadrature.map_to({0.5, 1.0, -1.0}, {3.0, 4.0, 1.5}, points, weights);

        double integral = 0.0;

        for (Eigen::Index q = 0; q < weights.size(); ++q) {
            integral += weights[q] * std::pow(points(0, q), 3)
                        * std::pow(points(1, q), 5) * std::pow(points(2, q), 7);
        }

        REQUIRE_THAT(integral,
                     WithinRel(exact_0 * exact_1 * exact_2, tolerance));
    }
}

TEST_CASE("The points of an element are ordered with direction 0 fastest",
          "[quadrature]")
{
    Eigen::MatrixXd points;
    Eigen::VectorXd weights;

    // On the unit element the points and weights are those of the rules
    SECTION("In two directions")
    {
        const Quadrature<2> quadrature({GaussLegendre(2), GaussLegendre(3)});
        quadrature.map_to({0.0, 0.0}, {1.0, 1.0}, points, weights);

        const std::span<const double> x_0 = quadrature.rule(0).points();
        const std::span<const double> x_1 = quadrature.rule(1).points();
        const std::span<const double> w_0 = quadrature.rule(0).weights();
        const std::span<const double> w_1 = quadrature.rule(1).weights();

        REQUIRE(quadrature.num_points() == 6);
        REQUIRE(points.rows() == 2);
        REQUIRE(points.cols() == 6);
        REQUIRE(weights.size() == 6);

        // Loop over the points q_1 of direction 1
        for (int q_1 = 0; q_1 < 3; ++q_1) {
            // Loop over the points q_0 of direction 0
            for (int q_0 = 0; q_0 < 2; ++q_0) {
                const int q = q_0 + 2 * q_1;
                CAPTURE(q_0, q_1);
                REQUIRE(points(0, q) == x_0[q_0]);
                REQUIRE(points(1, q) == x_1[q_1]);
                REQUIRE_THAT(weights[q],
                             WithinRel(w_0[q_0] * w_1[q_1], tolerance));
            }
        }
    }

    SECTION("In three directions")
    {
        const Quadrature<3> quadrature(
            {GaussLegendre(2), GaussLegendre(3), GaussLegendre(4)});
        quadrature.map_to({0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, points, weights);

        const std::span<const double> x_0 = quadrature.rule(0).points();
        const std::span<const double> x_1 = quadrature.rule(1).points();
        const std::span<const double> x_2 = quadrature.rule(2).points();
        const std::span<const double> w_0 = quadrature.rule(0).weights();
        const std::span<const double> w_1 = quadrature.rule(1).weights();
        const std::span<const double> w_2 = quadrature.rule(2).weights();

        REQUIRE(quadrature.num_points() == 24);
        REQUIRE(points.rows() == 3);
        REQUIRE(points.cols() == 24);
        REQUIRE(weights.size() == 24);

        // Loop over the points q_2 of direction 2
        for (int q_2 = 0; q_2 < 4; ++q_2) {
            // Loop over the points q_1 of direction 1
            for (int q_1 = 0; q_1 < 3; ++q_1) {
                // Loop over the points q_0 of direction 0
                for (int q_0 = 0; q_0 < 2; ++q_0) {
                    const int q = q_0 + 2 * (q_1 + 3 * q_2);
                    const double weight = w_0[q_0] * w_1[q_1] * w_2[q_2];
                    CAPTURE(q_0, q_1, q_2);
                    REQUIRE(points(0, q) == x_0[q_0]);
                    REQUIRE(points(1, q) == x_1[q_1]);
                    REQUIRE(points(2, q) == x_2[q_2]);
                    REQUIRE_THAT(weights[q], WithinRel(weight, tolerance));
                }
            }
        }
    }
}

TEST_CASE("A polynomial is integrated exactly over a grid on any number of "
          "ranks",
          "[quadrature]")
{
    const int size = num_ranks();

    // 4 x 3 x 2 elements of different lengths on [0, 3] x [1, 4] x [0, 1.5],
    // with a double knot in direction 0
    const KnotVector knots_0(
        2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0});
    const KnotVector knots_1(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0});
    const KnotVector knots_2(1, {0.0, 0.0, 0.5, 1.5, 1.5});

    // A grid of ranks on 4 x 3 x 2 elements for each number of ranks the
    // tests run on
    const std::map<int, CartesianPartition<3>::MultiIndex> grids{
        {1, {1, 1, 1}},
        {2, {1, 2, 1}},
        {3, {3, 1, 1}},
        {4, {2, 1, 2}},
        {8, {2, 2, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<3> partition(MPI_COMM_WORLD, {4, 3, 2},
                                          grids.at(size));

    // 2, 3 and 4 points integrate the degrees 3, 5 and 7 exactly
    const Quadrature<3> quadrature(
        {GaussLegendre(2), GaussLegendre(3), GaussLegendre(4)});

    // Each rank integrates u_0^3 u_1^5 u_2^7 over the elements of its own box
    const auto [begin, end] = partition.owned_box();
    Eigen::MatrixXd points;
    Eigen::VectorXd weights;
    double integral = 0.0;

    // Loop over the elements e_2 of direction 2
    for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
        const auto [a_2, b_2] = ends_of(knots_2, e_2);

        // Loop over the elements e_1 of direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            const auto [a_1, b_1] = ends_of(knots_1, e_1);

            // Loop over the elements e_0 of direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const auto [a_0, b_0] = ends_of(knots_0, e_0);

                quadrature.map_to({a_0, a_1, a_2}, {b_0, b_1, b_2}, points,
                                  weights);

                // Loop over the points q of the element
                for (Eigen::Index q = 0; q < weights.size(); ++q) {
                    integral += weights[q] * std::pow(points(0, q), 3)
                                * std::pow(points(1, q), 5)
                                * std::pow(points(2, q), 7);
                }
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &integral, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);

    // The integral is the product of those of each direction
    const double exact = (std::pow(3.0, 4) / 4.0)
                         * ((std::pow(4.0, 6) - 1.0) / 6.0)
                         * (std::pow(1.5, 8) / 8.0);

    REQUIRE_THAT(integral, WithinRel(exact, tolerance));
}

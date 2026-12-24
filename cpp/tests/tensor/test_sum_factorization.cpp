/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/bspline_table.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/tensor/kronecker_product.hpp>
#include <iguanax/tensor/sum_factorization.hpp>

#include <algorithm>
#include <array>
#include <span>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinRel;
using iguanax::BSpline;
using iguanax::BSplineTable;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::sum_factorization;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Largest difference between two vectors of the same size, relative
///        to the largest entry of the second when it exceeds one
double difference(const Eigen::VectorXd& computed,
                  const Eigen::VectorXd& expected)
{
    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());

    return (computed - expected).cwiseAbs().maxCoeff() / scale;
}

/// @brief Weights of an element of a knot vector, for a rule on [0, 1]
Eigen::VectorXd weights_on(const KnotVector& knot_vector,
                           int element,
                           const GaussLegendre& rule)
{
    const std::span<const double> knots = knot_vector.knots();
    const int s = knot_vector.element_span(element);
    const double h = knots[s + 1] - knots[s];

    Eigen::VectorXd weights(rule.num_points());

    for (int q = 0; q < rule.num_points(); ++q) {
        weights[q] = h * rule.weights()[q];
    }

    return weights;
}

} // namespace

TEST_CASE("A sum factorization equals multiplying by the Kronecker product",
          "[sum_factorization]")
{
    // Every factor is a block of a larger matrix with its own number of
    // columns, and every vector a segment of a longer one
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(8, 9);
    const Eigen::VectorXd longer = Eigen::VectorXd::Random(40);
    const auto factor_2 = larger.block(2, 4, 3, 4);

    Eigen::MatrixXd product;
    Eigen::VectorXd workspace;
    Eigen::VectorXd result;

    // Loop over the numbers of rows a_0 of factor 0
    for (int a_0 = 1; a_0 <= 6; ++a_0) {
        // Loop over the numbers of rows a_1 of factor 1
        for (int a_1 = 1; a_1 <= 6; ++a_1) {
            const auto factor_0 = larger.block(1, 0, a_0, 3);
            const auto factor_1 = larger.block(0, 2, a_1, 2);

            CAPTURE(a_0, a_1);

            sum_factorization<1>({factor_0}, longer.segment(5, 3), workspace,
                                 result);
            const Eigen::VectorXd expected_1 = factor_0 * longer.segment(5, 3);
            REQUIRE(result.size() == expected_1.size());
            REQUIRE(difference(result, expected_1) <= tolerance);

            sum_factorization<2>({factor_0, factor_1}, longer.segment(5, 3 * 2),
                                 workspace, result);
            kronecker_product<2>({factor_0, factor_1}, product);
            const Eigen::VectorXd expected_2 =
                product * longer.segment(5, 3 * 2);
            REQUIRE(result.size() == expected_2.size());
            REQUIRE(difference(result, expected_2) <= tolerance);

            sum_factorization<3>({factor_0, factor_1, factor_2},
                                 longer.segment(5, 3 * 2 * 4), workspace,
                                 result);
            kronecker_product<3>({factor_0, factor_1, factor_2}, product);
            const Eigen::VectorXd expected_3 =
                product * longer.segment(5, 3 * 2 * 4);
            REQUIRE(result.size() == expected_3.size());
            REQUIRE(difference(result, expected_3) <= tolerance);
        }
    }
}

TEST_CASE("A sum factorization of square factors of one size equals "
          "multiplying by the Kronecker product",
          "[sum_factorization]")
{
    // Square factors of one size, whose sums have a fixed length from 2 to
    // 5 rows, and the same factors with one size raised by one, which do not
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(9, 10);
    const Eigen::VectorXd longer = Eigen::VectorXd::Random(5 + 7 * 6 * 6);

    Eigen::MatrixXd product;
    Eigen::VectorXd workspace;
    Eigen::VectorXd result;

    // Loop over the numbers of rows and of points a of the factors
    for (int a = 1; a <= 6; ++a) {
        // Loop over the size raised by one: none, then a_0, n_0, ..., n_2
        for (int raised = -1; raised < 6; ++raised) {
            std::array<int, 6> sizes{a, a, a, a, a, a};

            if (raised >= 0) {
                ++sizes[raised];
            }

            const auto [a_0, n_0, a_1, n_1, a_2, n_2] = sizes;

            // Every factor is another block of the larger matrix
            const auto factor_0 = larger.block(1, 0, a_0, n_0);
            const auto factor_1 = larger.block(0, 2, a_1, n_1);
            const auto factor_2 = larger.block(2, 3, a_2, n_2);

            CAPTURE(a, raised);

            sum_factorization<2>({factor_0, factor_1},
                                 longer.segment(5, n_0 * n_1), workspace,
                                 result);
            kronecker_product<2>({factor_0, factor_1}, product);
            const Eigen::VectorXd expected_2 =
                product * longer.segment(5, n_0 * n_1);
            REQUIRE(result.size() == expected_2.size());
            REQUIRE(difference(result, expected_2) <= tolerance);

            sum_factorization<3>({factor_0, factor_1, factor_2},
                                 longer.segment(5, n_0 * n_1 * n_2), workspace,
                                 result);
            kronecker_product<3>({factor_0, factor_1, factor_2}, product);
            const Eigen::VectorXd expected_3 =
                product * longer.segment(5, n_0 * n_1 * n_2);
            REQUIRE(result.size() == expected_3.size());
            REQUIRE(difference(result, expected_3) <= tolerance);
        }
    }
}

TEST_CASE("A sum factorization with one point in a direction equals "
          "multiplying by the Kronecker product",
          "[sum_factorization]")
{
    // As on a face of an element, whose rule has one point along the
    // direction normal to it: each direction in turn has a factor of one
    // column, and the others have factors of several rows and points
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(8, 9);
    const Eigen::VectorXd longer = Eigen::VectorXd::Random(5 + 6 * 6);

    Eigen::MatrixXd product;
    Eigen::VectorXd workspace;
    Eigen::VectorXd result;

    // Loop over the directions k of the factor of one column
    for (int k = 0; k < 3; ++k) {
        // Loop over the numbers of rows a of the factors. From 2 to 5 rows
        // the other factors are also square, as those that the sums of a
        // fixed length take, which a factor of one column must not reach
        for (int a = 1; a <= 6; ++a) {
            // Loop over the other factors: of 3, 2 and 4 points, or square
            for (const bool square : {false, true}) {
                const int n_0 = k == 0 ? 1 : (square ? a : 3);
                const int n_1 = k == 1 ? 1 : (square ? a : 2);
                const int n_2 = k == 2 ? 1 : (square ? a : 4);

                const auto factor_0 = larger.block(1, 0, a, n_0);
                const auto factor_1 = larger.block(0, 2, a, n_1);
                const auto factor_2 = larger.block(2, 3, a, n_2);

                CAPTURE(k, a, square);

                if (k == 0) {
                    // In one direction the face is a point
                    sum_factorization<1>({factor_0}, longer.segment(5, n_0),
                                         workspace, result);
                    const Eigen::VectorXd expected_1 =
                        factor_0 * longer.segment(5, n_0);
                    REQUIRE(result.size() == expected_1.size());
                    REQUIRE(difference(result, expected_1) <= tolerance);
                }

                if (k < 2) {
                    sum_factorization<2>({factor_0, factor_1},
                                         longer.segment(5, n_0 * n_1),
                                         workspace, result);
                    kronecker_product<2>({factor_0, factor_1}, product);
                    const Eigen::VectorXd expected_2 =
                        product * longer.segment(5, n_0 * n_1);
                    REQUIRE(result.size() == expected_2.size());
                    REQUIRE(difference(result, expected_2) <= tolerance);
                }

                sum_factorization<3>({factor_0, factor_1, factor_2},
                                     longer.segment(5, n_0 * n_1 * n_2),
                                     workspace, result);
                kronecker_product<3>({factor_0, factor_1, factor_2}, product);
                const Eigen::VectorXd expected_3 =
                    product * longer.segment(5, n_0 * n_1 * n_2);
                REQUIRE(result.size() == expected_3.size());
                REQUIRE(difference(result, expected_3) <= tolerance);
            }
        }
    }
}

TEST_CASE("A sum factorization without points gives zeros",
          "[sum_factorization]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Ones(2, 3);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Ones(4, 2);
    const Eigen::MatrixXd no_points = Eigen::MatrixXd::Ones(3, 0);
    const Eigen::VectorXd empty;

    Eigen::VectorXd workspace;
    Eigen::VectorXd result = Eigen::VectorXd::Ones(5);

    sum_factorization<3>({factor_0, factor_1, no_points}, empty, workspace,
                         result);

    REQUIRE(result.size() == 2 * 4 * 3);
    REQUIRE(result.cwiseAbs().maxCoeff() == 0.0);
}

TEST_CASE("A sum factorization of the weights of an element integrates its "
          "functions",
          "[sum_factorization]")
{
    // Degrees 2, 3 and 1, with elements of different lengths and a double
    // knot in direction 0
    const std::array<BSpline, 3> bases{
        BSpline(
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0})),
        BSpline(
            KnotVector(3, {1.0, 1.0, 1.0, 1.0, 1.25, 2.0, 4.0, 4.0, 4.0, 4.0})),
        BSpline(KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5}))};

    // One element, with a different number of points in each direction
    const std::array<int, 3> element{2, 1, 1};
    const std::array<GaussLegendre, 3> rules{GaussLegendre(2), GaussLegendre(3),
                                             GaussLegendre(1)};

    std::array<Eigen::VectorXd, 3> weights;
    std::array<double, 3> length;

    for (int k = 0; k < 3; ++k) {
        weights[k] = weights_on(bases[k].knot_vector(), element[k], rules[k]);
        length[k] = weights[k].sum();
    }

    const std::array<BSplineTable, 3> tables{
        BSplineTable(bases[0], 0, 4, rules[0].points(), 1),
        BSplineTable(bases[1], 0, 3, rules[1].points(), 1),
        BSplineTable(bases[2], 0, 2, rules[2].points(), 1)};

    Eigen::MatrixXd all_weights;
    Eigen::VectorXd workspace;
    Eigen::VectorXd integrals;

    SECTION("In two directions")
    {
        // The weight of a point is the product of those of its directions
        kronecker_product<2>({weights[0], weights[1]}, all_weights);

        sum_factorization<2>({tables[0].factor_on(element[0], 0),
                              tables[1].factor_on(element[1], 0)},
                             all_weights.col(0), workspace, integrals);

        // The functions add up to one, so their integrals to the size of
        // the element
        REQUIRE(integrals.size() == 3 * 4);
        REQUIRE(integrals.minCoeff() > 0.0);
        REQUIRE_THAT(integrals.sum(),
                     WithinRel(length[0] * length[1], tolerance));
    }

    SECTION("In three directions")
    {
        kronecker_product<3>({weights[0], weights[1], weights[2]}, all_weights);

        sum_factorization<3>({tables[0].factor_on(element[0], 0),
                              tables[1].factor_on(element[1], 0),
                              tables[2].factor_on(element[2], 0)},
                             all_weights.col(0), workspace, integrals);

        REQUIRE(integrals.size() == 3 * 4 * 2);
        REQUIRE(integrals.minCoeff() > 0.0);
        REQUIRE_THAT(integrals.sum(),
                     WithinRel(length[0] * length[1] * length[2], tolerance));
    }
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinAbs;
using iguanax::BSpline;
using iguanax::KnotVector;

namespace
{

/// @brief Bases of several degrees, with uniform, non-uniform and repeated
///        knots
std::vector<BSpline> test_bases()
{
    return {
        // Degree zero
        BSpline(KnotVector(0, {0.0, 1.0, 2.0, 3.0})),
        // Linear, with an interior knot repeated p + 1 times
        BSpline(KnotVector(1, {0.0, 0.0, 0.5, 0.5, 1.0, 1.0})),
        // Quadratic, with a double interior knot
        BSpline(KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0})),
        // Cubic, with non-uniform knots
        BSpline(
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 0.2, 0.7, 1.0, 1.0, 1.0, 1.0})),
        // Quartic, with a triple interior knot
        BSpline(KnotVector(4, {0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 1.0, 1.0,
                               1.0, 1.0, 1.0})),
    };
}

/// @brief Knot vector of the given degree with the single element [0, 1]
KnotVector single_element(int degree)
{
    std::vector<double> knots(degree + 1, 0.0);
    knots.resize(2 * (degree + 1), 1.0);

    return KnotVector(degree, knots);
}

/// @brief Equally spaced points on an element, its ends included
std::vector<double> points_on(const KnotVector& knot_vector, int element)
{
    const int span = knot_vector.element_span(element);
    const double start = knot_vector.knots()[span];
    const double end = knot_vector.knots()[span + 1];

    std::vector<double> points;

    for (int step = 0; step <= 8; ++step) {
        points.push_back(start + (end - start) * step / 8.0);
    }

    return points;
}

/// @brief Values of all functions of a basis at a parameter, evaluated on an
///        element, where the functions not active vanish
std::vector<double> all_values(const BSpline& basis, int element, double point)
{
    const KnotVector& knot_vector = basis.knot_vector();
    const int first = knot_vector.first_active(element);

    Eigen::MatrixXd values;
    basis.evaluate_on(element, std::span<const double>(&point, 1), values);

    std::vector<double> all(knot_vector.num_functions(), 0.0);

    for (int active = 0; active < knot_vector.num_active(); ++active) {
        all[first + active] = values(active, 0);
    }

    return all;
}

} // namespace

TEST_CASE("A B-spline basis rejects degrees beyond max_degree", "[bspline]")
{
    // The largest supported degree
    REQUIRE_NOTHROW(BSpline(single_element(BSpline::max_degree)));

    // One degree more
    REQUIRE_THROWS_AS(BSpline(single_element(BSpline::max_degree + 1)),
                      std::invalid_argument);
}

TEST_CASE("A B-spline basis is a non-negative partition of unity", "[bspline]")
{
    Eigen::MatrixXd values;

    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();

        for (int element = 0; element < knot_vector.num_elements(); ++element) {
            const std::vector<double> points = points_on(knot_vector, element);
            basis.evaluate_on(element, points, values);

            // One row per active function and one column per point
            REQUIRE(values.rows() == knot_vector.num_active());
            REQUIRE(values.cols() == std::ssize(points));

            // Non-negative values, summing to one at every point
            REQUIRE(values.minCoeff() >= 0.0);

            for (Eigen::Index point = 0; point < values.cols(); ++point) {
                REQUIRE_THAT(values.col(point).sum(), WithinAbs(1.0, 1e-14));
            }
        }
    }
}

TEST_CASE("A single B-spline element is the Bernstein basis", "[bspline]")
{
    // Inside [0, 1], and beyond it, where the polynomials are extended
    const std::vector<double> points{-0.5, 0.0, 0.1, 0.25, 0.5,
                                     0.75, 0.9, 1.0, 1.5};

    Eigen::MatrixXd values;

    for (int degree = 0; degree <= BSpline::max_degree; ++degree) {
        const BSpline basis(single_element(degree));
        basis.evaluate_on(0, points, values);

        for (Eigen::Index point = 0; point < values.cols(); ++point) {
            const double u = points[point];

            // B_r(u) = C(p, r) u^r (1 - u)^(p - r), with C(p, r + 1) =
            // C(p, r) (p - r) / (r + 1)
            double binomial = 1.0;

            for (int r = 0; r <= degree; ++r) {
                const double bernstein =
                    binomial * std::pow(u, r) * std::pow(1.0 - u, degree - r);
                const double tolerance =
                    1e-14 * std::max(1.0, std::abs(bernstein));

                REQUIRE_THAT(values(r, point), WithinAbs(bernstein, tolerance));

                binomial = binomial * (degree - r) / (r + 1);
            }
        }
    }
}

TEST_CASE("B-splines are continuous where knots repeat at most p times",
          "[bspline]")
{
    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();
        const int degree = knot_vector.degree();

        for (int element = 0; element + 1 < knot_vector.num_elements();
             ++element) {
            const int next = element + 1;
            const int span = knot_vector.element_span(element);
            const double knot = knot_vector.knots()[span + 1];
            const int multiplicity = knot_vector.element_span(next) - span;

            // Each element takes the limits from inside at the shared knot
            const std::vector<double> before = all_values(basis, element, knot);
            const std::vector<double> after = all_values(basis, next, knot);

            if (multiplicity <= degree) {
                // Every function agrees on both sides
                for (std::size_t function = 0; function < before.size();
                     ++function) {
                    REQUIRE_THAT(before[function],
                                 WithinAbs(after[function], 1e-14));
                }
            }
            else {
                // Repeated p + 1 times, the values jump
                REQUIRE(before != after);
            }
        }
    }
}

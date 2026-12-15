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

/// @brief Product of the integers from n - k + 1 to n, n! / (n - k)!, which
///        vanishes when k > n
double falling_factorial(int n, int k)
{
    double product = 1.0;

    for (int i = 0; i < k; ++i) {
        product *= n - i;
    }

    return product;
}

/// @brief Derivatives of each order up to num_orders - 1 of the functions
///        active on an element, at its points
std::vector<Eigen::MatrixXd> all_derivatives(const BSpline& basis,
                                             int element,
                                             std::span<const double> points,
                                             int num_orders)
{
    std::vector<Eigen::MatrixXd> derivatives(num_orders);
    basis.derivatives_on(element, points, derivatives);

    return derivatives;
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

TEST_CASE("The derivatives on a single element are those of the Bernstein "
          "basis",
          "[bspline]")
{
    // Inside [0, 1], and beyond it, where the polynomials are extended
    const std::vector<double> points{-0.5, 0.0, 0.1, 0.25, 0.5,
                                     0.75, 0.9, 1.0, 1.5};

    for (int degree = 0; degree <= BSpline::max_degree; ++degree) {
        // Every order up to one above the degree, which vanishes
        const std::vector<Eigen::MatrixXd> derivatives = all_derivatives(
            BSpline(single_element(degree)), 0, points, degree + 2);

        for (int k = 0; k <= degree + 1; ++k) {
            REQUIRE(derivatives[k].rows() == degree + 1);
            REQUIRE(derivatives[k].cols() == std::ssize(points));
        }

        // Loop over the points and the functions r
        for (std::size_t point = 0; point < points.size(); ++point) {
            const double u = points[point];
            double binomial = 1.0;

            for (int r = 0; r <= degree; ++r) {
                const int s = degree - r;

                // Order k of B_r(u) = C(p, r) u^r (1 - u)^s, by Leibniz's
                // rule over the i derivatives of u^r and the k - i of
                // (1 - u)^s
                for (int k = 0; k <= degree + 1; ++k) {
                    double exact = 0.0;
                    double scale = 0.0;
                    double binomial_k = 1.0;

                    for (int i = 0; i <= k; ++i) {
                        const double term =
                            binomial * binomial_k * falling_factorial(r, i)
                            * falling_factorial(s, k - i)
                            * std::pow(u, std::max(r - i, 0))
                            * std::pow(1.0 - u, std::max(s - k + i, 0))
                            * ((k - i) % 2 == 0 ? 1.0 : -1.0);

                        exact += term;
                        scale += std::abs(term);
                        binomial_k = binomial_k * (k - i) / (i + 1);
                    }

                    CAPTURE(degree, k, r, u);
                    REQUIRE_THAT(
                        derivatives[k](r, point),
                        WithinAbs(exact, 1e-14 * std::max(1.0, scale)));
                }

                binomial = binomial * (degree - r) / (r + 1);
            }
        }
    }
}

TEST_CASE("The derivatives agree with finite differences", "[bspline]")
{
    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();
        const int degree = knot_vector.degree();

        for (int element = 0; element < knot_vector.num_elements(); ++element) {
            const std::vector<double> points = points_on(knot_vector, element);

            // A step much smaller than the element, on both sides of every
            // point, where the polynomial of the element is extended
            const int span = knot_vector.element_span(element);
            const double step =
                1e-5
                * (knot_vector.knots()[span + 1] - knot_vector.knots()[span]);

            std::vector<double> before(points.size());
            std::vector<double> after(points.size());

            for (std::size_t point = 0; point < points.size(); ++point) {
                before[point] = points[point] - step;
                after[point] = points[point] + step;
            }

            const int num_orders = degree + 2;
            const std::vector<Eigen::MatrixXd> exact =
                all_derivatives(basis, element, points, num_orders);
            const std::vector<Eigen::MatrixXd> left =
                all_derivatives(basis, element, before, num_orders);
            const std::vector<Eigen::MatrixXd> right =
                all_derivatives(basis, element, after, num_orders);

            // Order k against the central difference of order k - 1
            for (int k = 1; k < num_orders; ++k) {
                const Eigen::MatrixXd difference =
                    (right[k - 1] - left[k - 1]) / (2.0 * step);
                const double scale =
                    std::max(1.0, exact[k].cwiseAbs().maxCoeff());

                CAPTURE(degree, element, k);
                REQUIRE((difference - exact[k]).cwiseAbs().maxCoeff()
                        <= 1e-8 * scale);
            }
        }
    }
}

TEST_CASE("The derivatives of a partition of unity vanish", "[bspline]")
{
    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();
        const int degree = knot_vector.degree();

        for (int element = 0; element < knot_vector.num_elements(); ++element) {
            const std::vector<double> points = points_on(knot_vector, element);
            const std::vector<Eigen::MatrixXd> derivatives =
                all_derivatives(basis, element, points, degree + 1);

            // At every point, the functions sum to one and their derivatives
            // of every order to zero
            for (int k = 0; k <= degree; ++k) {
                const double sum_to = (k == 0) ? 1.0 : 0.0;
                const double scale =
                    std::max(1.0, derivatives[k].cwiseAbs().maxCoeff());

                for (Eigen::Index point = 0; point < derivatives[k].cols();
                     ++point) {
                    CAPTURE(degree, element, k, point);
                    REQUIRE_THAT(derivatives[k].col(point).sum(),
                                 WithinAbs(sum_to, 1e-14 * scale));
                }
            }
        }
    }
}

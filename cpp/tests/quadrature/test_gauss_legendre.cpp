/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/quadrature/gauss_legendre.hpp>

#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinAbs;
using iguanax::GaussLegendre;

namespace
{

/// @brief Round-off allowed in a point, a weight or an integral
constexpr double tolerance = 4.0 * std::numeric_limits<double>::epsilon();

} // namespace

TEST_CASE("A rule has between one and max_points points", "[gauss_legendre]")
{
    REQUIRE_THROWS_AS(GaussLegendre(0), std::invalid_argument);
    REQUIRE_THROWS_AS(GaussLegendre(-1), std::invalid_argument);
    REQUIRE_THROWS_AS(GaussLegendre(GaussLegendre::max_points + 1),
                      std::invalid_argument);

    REQUIRE(GaussLegendre(1).num_points() == 1);
    REQUIRE(GaussLegendre(GaussLegendre::max_points).num_points()
            == GaussLegendre::max_points);
}

TEST_CASE("A rule of n points integrates the monomials of degree up to 2n - 1",
          "[gauss_legendre]")
{
    // Loop over the rules of n points
    for (int n = 1; n <= GaussLegendre::max_points; ++n) {
        const GaussLegendre rule(n);
        const std::span<const double> x = rule.points();
        const std::span<const double> w = rule.weights();

        // Loop over the monomials x^k
        for (int k = 0; k <= 2 * n - 1; ++k) {
            CAPTURE(n, k);
            double integral = 0.0;
            // Loop over the points q
            for (std::size_t q = 0; q < x.size(); ++q) {
                integral += w[q] * std::pow(x[q], k);
            }
            REQUIRE_THAT(integral, WithinAbs(1.0 / (k + 1), tolerance));
        }
    }
}

TEST_CASE(
    "A rule of n points misses the monomial of degree 2n by a known error",
    "[gauss_legendre]")
{
    // Central binomial coefficient C = (2n)! / (n!)^2, updated with n
    double binomial = 1.0;

    // Loop over the rules of n points
    for (int n = 1; n <= GaussLegendre::max_points; ++n) {
        CAPTURE(n);
        const GaussLegendre rule(n);
        const std::span<const double> x = rule.points();
        const std::span<const double> w = rule.weights();

        double integral = 0.0;
        // Loop over the points q
        for (std::size_t q = 0; q < x.size(); ++q) {
            integral += w[q] * std::pow(x[q], 2 * n);
        }

        // The rule falls short of 1 / (2n + 1) by 1 / ((2n + 1) C^2)
        binomial *= 2.0 * (2 * n - 1) / n;
        const double error = 1.0 / ((2 * n + 1) * binomial * binomial);
        REQUIRE_THAT(integral, WithinAbs(1.0 / (2 * n + 1) - error, tolerance));
    }
}

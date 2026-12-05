/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using iguanax::KnotVector;

TEST_CASE("A knot vector rejects invalid knots", "[knot_vector]")
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Negative degree
    REQUIRE_THROWS_AS(KnotVector(-1, {0., 1.}), std::invalid_argument);

    // Decreasing, or not finite
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., 2., 1., 3., 3.}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., nan, 1., 1.}),
                      std::invalid_argument);

    // Fewer than 2(p + 1) knots
    REQUIRE_THROWS_AS(KnotVector(2, {0., 0., 0., 1., 1.}),
                      std::invalid_argument);

    // Not open, with uniform knots
    REQUIRE_THROWS_AS(KnotVector(2, {0., 1., 2., 3., 4., 5.}),
                      std::invalid_argument);

    // A knot repeated p + 2 times, including an empty parameter domain
    REQUIRE_THROWS_AS(KnotVector(2, {0., 0., 0., 0., 1., 1., 1.}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., .5, .5, .5, 1., 1.}),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., 0., 0.}), std::invalid_argument);
}

TEST_CASE("A knot vector accepts open knots at the limits", "[knot_vector]")
{
    // A single element with exactly 2(p + 1) knots, degree zero, and an
    // interior knot repeated p + 1 times
    REQUIRE_NOTHROW(KnotVector(2, {0., 0., 0., 1., 1., 1.}));
    REQUIRE_NOTHROW(KnotVector(0, {0., 1., 2.}));
    REQUIRE_NOTHROW(KnotVector(2, {0., 0., 0., .5, .5, .5, 1., 1., 1.}));
}

TEST_CASE("A knot vector counts the functions of its spline space",
          "[knot_vector]")
{
    // The p + 1 functions of a single element, plus one for each repeat of
    // an interior knot
    const std::vector<double> values{0., 0., 0., 1., 2., 2., 3., 3., 3.};
    const KnotVector knots(2, values);

    REQUIRE(knots.degree() == 2);
    REQUIRE(std::ranges::equal(knots.knots(), values));
    REQUIRE(knots.num_functions() == 3 + 1 + 2);
    REQUIRE(knots.num_active() == 3);

    // At degree zero, one function per element
    const KnotVector steps(0, {0., 1., 2., 3.});

    REQUIRE(steps.num_functions() == 3);
    REQUIRE(steps.num_active() == 1);
}

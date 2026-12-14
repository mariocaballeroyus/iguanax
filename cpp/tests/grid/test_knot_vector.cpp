/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using iguanax::KnotVector;

namespace
{

/// @brief Parameters at which an element starts and ends
std::array<double, 2> element_bounds(const KnotVector& knot_vector, int element)
{
    const std::size_t span =
        static_cast<std::size_t>(knot_vector.element_span(element));

    return {knot_vector.knots()[span], knot_vector.knots()[span + 1]};
}

} // namespace

TEST_CASE("A knot vector rejects invalid knots", "[knot_vector]")
{
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Negative degree
    REQUIRE_THROWS_AS(KnotVector(-1, {0., 1.}), std::invalid_argument);

    // Decreasing knots
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., 2., 1., 3., 3.}),
                      std::invalid_argument);

    // A knot that is not finite
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., nan, 1., 1.}),
                      std::invalid_argument);

    // Fewer than 2(p + 1) knots
    REQUIRE_THROWS_AS(KnotVector(2, {0., 0., 0., 1., 1.}),
                      std::invalid_argument);

    // Not open, with uniform knots
    REQUIRE_THROWS_AS(KnotVector(2, {0., 1., 2., 3., 4., 5.}),
                      std::invalid_argument);

    // An end knot repeated p + 2 times
    REQUIRE_THROWS_AS(KnotVector(2, {0., 0., 0., 0., 1., 1., 1.}),
                      std::invalid_argument);

    // An interior knot repeated p + 2 times
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., .5, .5, .5, 1., 1.}),
                      std::invalid_argument);

    // All knots equal, an empty parametric domain
    REQUIRE_THROWS_AS(KnotVector(1, {0., 0., 0., 0.}), std::invalid_argument);
}

TEST_CASE("A knot vector accepts open knots at the limits", "[knot_vector]")
{
    // A single element, with exactly 2(p + 1) knots
    REQUIRE_NOTHROW(KnotVector(2, {0., 0., 0., 1., 1., 1.}));

    // Degree zero
    REQUIRE_NOTHROW(KnotVector(0, {0., 1., 2.}));

    // An interior knot repeated p + 1 times
    REQUIRE_NOTHROW(KnotVector(2, {0., 0., 0., .5, .5, .5, 1., 1., 1.}));
}

TEST_CASE("A knot vector counts the functions of its spline space",
          "[knot_vector]")
{
    const std::vector<double> values{0., 0., 0., 1., 2., 2., 3., 3., 3.};
    const KnotVector knots(2, values);

    // The degree and knots it was built from
    REQUIRE(knots.degree() == 2);
    REQUIRE(std::ranges::equal(knots.knots(), values));

    // p + 1 functions, plus one per repeat of an interior knot
    REQUIRE(knots.num_functions() == 3 + 1 + 2);

    // p + 1 functions active on each element
    REQUIRE(knots.num_active() == 3);

    // At degree zero, one function per element
    const KnotVector steps(0, {0., 1., 2., 3.});

    REQUIRE(steps.num_functions() == 3);
    REQUIRE(steps.num_active() == 1);
}

TEST_CASE("The elements of a knot vector tile its parametric domain",
          "[knot_vector]")
{
    const std::vector<KnotVector> vectors{
        // Degree zero
        KnotVector(0, {0., 1., 2., 3.}),
        // Linear, with an interior knot repeated p + 1 times
        KnotVector(1, {0., 0., .5, .5, 1., 1.}),
        // A single quadratic element
        KnotVector(2, {0., 0., 0., 1., 1., 1.}),
        // Quadratic, with a double interior knot
        KnotVector(2, {0., 0., 0., 1., 2., 2., 3., 3., 3.}),
        // Cubic, with non-uniform knots
        KnotVector(3, {0., 0., 0., 0., .2, .7, 1., 1., 1., 1.}),
    };

    for (const KnotVector& knot_vector : vectors) {
        const std::span<const double> knots = knot_vector.knots();
        const int last = knot_vector.num_elements() - 1;

        // One element between each pair of consecutive distinct knots
        std::vector<double> distinct(knots.begin(), knots.end());
        distinct.erase(std::ranges::unique(distinct).begin(), distinct.end());

        REQUIRE(last == static_cast<int>(distinct.size()) - 2);

        // The elements start and end with the domain
        REQUIRE(element_bounds(knot_vector, 0)[0] == knots.front());
        REQUIRE(element_bounds(knot_vector, last)[1] == knots.back());

        // Each element is non-empty and ends where the next starts
        for (int element = 0; element <= last; ++element) {
            const auto [start, end] = element_bounds(knot_vector, element);

            REQUIRE(start < end);

            if (element < last) {
                REQUIRE(end == element_bounds(knot_vector, element + 1)[0]);
            }
        }

        // The active functions sweep the basis, from first to last
        REQUIRE(knot_vector.first_active(0) == 0);
        REQUIRE(knot_vector.first_active(last) + knot_vector.num_active()
                == knot_vector.num_functions());
    }
}

TEST_CASE("An element starts at the last repeat of its knot", "[knot_vector]")
{
    const KnotVector knots(2, {0., 0., 0., 1., 2., 2., 3., 3., 3.});

    // Three non-empty spans in the domain
    REQUIRE(knots.num_elements() == 3);

    // The double knot 2 leaves out the empty span 4
    REQUIRE(knots.element_span(0) == 2);
    REQUIRE(knots.element_span(1) == 3);
    REQUIRE(knots.element_span(2) == 5);

    // The third element has active functions 3 to 5
    REQUIRE(knots.first_active(2) == 3);
}

TEST_CASE("The support of a function runs from its first element to its last",
          "[knot_vector]")
{
    // Degrees 1 to 3, with double and triple knots
    const std::vector<KnotVector> knot_vectors{
        KnotVector(1, {0., 0., 1., 2., 3., 3.}),
        KnotVector(2, {0., 0., 0., 1., 1., 2., 3., 3., 3., 4., 4., 4.}),
        KnotVector(3, {0., 0., 0., 0., 1., 2., 2., 3., 4., 4., 4., 4.})};

    for (const KnotVector& knot_vector : knot_vectors) {
        // Loop over the functions i
        for (int i = 0; i < knot_vector.num_functions(); ++i) {
            // Elements e on which the function is active, by the functions
            // active on each one
            int first = -1;
            int last = -1;
            int num_elements = 0;

            for (int e = 0; e < knot_vector.num_elements(); ++e) {
                const int first_active = knot_vector.first_active(e);

                if (first_active <= i
                    && i < first_active + knot_vector.num_active()) {
                    first = (num_elements == 0) ? e : first;
                    last = e;
                    ++num_elements;
                }
            }

            CAPTURE(knot_vector.degree(), i);
            REQUIRE(knot_vector.first_element(i) == first);
            REQUIRE(knot_vector.last_element(i) == last);

            // The support has no gap between them
            REQUIRE(num_elements == last - first + 1);
        }
    }
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <cstdint>
#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using iguanax::BSpline;
using iguanax::KnotVector;
using iguanax::TensorBSpline;

namespace
{

/// @brief Basis of the given degree with open, uniform knots on
///        [0, num_elements]
BSpline uniform(int degree, int num_elements)
{
    std::vector<double> knots(degree, 0.0);

    for (int knot = 0; knot <= num_elements; ++knot) {
        knots.push_back(knot);
    }

    knots.resize(knots.size() + degree, knots.back());

    return BSpline(KnotVector(degree, knots));
}

} // namespace

TEST_CASE("A tensor-product basis multiplies the counts of its directions",
          "[tensor_bspline]")
{
    const TensorBSpline<3> basis(
        {uniform(0, 1300), uniform(1, 1300), uniform(2, 1300)});

    // The univariate basis of each direction
    for (int direction = 0; direction < 3; ++direction) {
        REQUIRE(basis.bspline(direction).knot_vector().degree() == direction);
    }

    // Products of the directions, beyond 32 bits
    REQUIRE(basis.num_elements() == std::int64_t{1300} * 1300 * 1300);
    REQUIRE(basis.num_elements() > std::numeric_limits<std::int32_t>::max());
    REQUIRE(basis.num_functions() == std::int64_t{1300} * 1301 * 1302);

    // p_k + 1 active functions in each direction
    REQUIRE(basis.num_active() == 1 * 2 * 3);

    // In one direction, the counts of the univariate basis
    const TensorBSpline<1> line({uniform(2, 4)});

    REQUIRE(line.num_elements() == 4);
    REQUIRE(line.num_functions() == 6);
    REQUIRE(line.num_active() == 3);
}

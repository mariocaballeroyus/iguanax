/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/spaces/divergence_conforming.hpp"

#include <array>
#include <span>
#include <utility>
#include <vector>

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
std::vector<std::array<KnotVector, d>> divergence_conforming(
    const std::array<KnotVector, d>& pressure)
{
    // Every space starts as that of the pressure, which stays the last one
    std::vector<std::array<KnotVector, d>> knot_vectors(d + 1, pressure);

    // Loop over the components k of the velocity, each of one degree
    // more along its own direction
    for (int k = 0; k < d; ++k) {
        const std::span<const double> knots = pressure[k].knots();

        std::vector<double> raised;
        raised.reserve(knots.size() + 2);
        raised.push_back(knots.front());
        raised.insert(raised.end(), knots.begin(), knots.end());
        raised.push_back(knots.back());

        knot_vectors[k][k] =
            KnotVector(pressure[k].degree() + 1, std::move(raised));
    }

    return knot_vectors;
}

template std::vector<std::array<KnotVector, 1>> divergence_conforming<1>(
    const std::array<KnotVector, 1>&);
template std::vector<std::array<KnotVector, 2>> divergence_conforming<2>(
    const std::array<KnotVector, 2>&);
template std::vector<std::array<KnotVector, 3>> divergence_conforming<3>(
    const std::array<KnotVector, 3>&);

} // namespace iguanax

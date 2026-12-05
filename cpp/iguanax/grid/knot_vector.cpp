/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/grid/knot_vector.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace iguanax
{

KnotVector::KnotVector(int degree, std::vector<double> knots)
    : degree_(degree), knots_(std::move(knots))
{
    if (degree_ < 0) {
        throw std::invalid_argument("KnotVector: "
                                    "the degree must be non-negative");
    }

    for (const double knot : knots_) {
        if (!std::isfinite(knot)) {
            throw std::invalid_argument("KnotVector: "
                                        "the knots must be finite");
        }
    }

    if (!std::ranges::is_sorted(knots_)) {
        throw std::invalid_argument("KnotVector: "
                                    "the knots must be non-decreasing");
    }

    const std::size_t num_knots = knots_.size();
    const std::size_t order = static_cast<std::size_t>(degree_) + 1;

    if (num_knots < 2 * order) {
        throw std::invalid_argument("KnotVector: "
                                    "too few knots for the degree");
    }

    // The first p + 1 knots are equal, and so are the last p + 1
    if (knots_[0] != knots_[order - 1]
        || knots_[num_knots - order] != knots_[num_knots - 1]) {
        throw std::invalid_argument("KnotVector: "
                                    "the knots must be open");
    }

    // A knot repeated p + 2 times gives t_i = t_{i+p+1}, so function i vanishes
    for (std::size_t knot = 0; knot + order < num_knots; ++knot) {
        if (knots_[knot] == knots_[knot + order]) {
            throw std::invalid_argument("KnotVector: "
                                        "no knot may repeat more than "
                                        "p + 1 times");
        }
    }
}

} // namespace iguanax

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/basis/bspline.hpp"

#include <array>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>

#include <Eigen/Core>

namespace iguanax
{

BSpline::BSpline(KnotVector knot_vector)
    : knot_vector_(std::move(knot_vector))
{
    if (knot_vector_.degree() > max_degree) {
        throw std::invalid_argument("BSpline: "
                                    "the degree exceeds max_degree");
    }
}

void BSpline::evaluate_on(int element,
                          std::span<const double> points,
                          Eigen::MatrixXd& values) const
{
    const std::span<const double> knots = knot_vector_.knots();
    const int degree = knot_vector_.degree();
    const int span = knot_vector_.element_span(element);

    // Resize the values matrix if needed
    const Eigen::Index num_points = points.size();
    values.resize(knot_vector_.num_active(), num_points);

    // Inverse denominators of the Cox-de Boor coefficients, constant in u
    std::array<std::array<double, max_degree>, max_degree + 1> inverses;

    for (int j = 1; j <= degree; ++j) {
        for (int r = 0; r < j; ++r) {
            const int end = span + r + 1;
            inverses[j][r] = 1.0 / (knots[end] - knots[end - j]);
        }
    }

    // Numerators of the left and right Cox-de Boor coefficients, varying with u
    std::array<double, max_degree + 1> left;
    std::array<double, max_degree + 1> right;

    for (Eigen::Index point = 0; point < num_points; ++point) {
        const double u = points[point];
        double* const point_values = values.col(point).data();

        // At degree 0, the only active function is one on the span
        point_values[0] = 1.0;

        for (int j = 1; j <= degree; ++j) {
            // The varying numerators of degree j, one knot further on each side
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;

            // Left term of the current function, none for the first
            double saved = 0.0;

            for (int r = 0; r < j; ++r) {
                // Function r: its left term, saved before, plus its right term
                const double scaled = point_values[r] * inverses[j][r];
                point_values[r] = saved + right[r + 1] * scaled;

                // Update left term of r + 1, for the next iteration
                saved = left[j - r] * scaled;
            }

            // The last function has only its left term
            point_values[j] = saved;
        }
    }
}

} // namespace iguanax

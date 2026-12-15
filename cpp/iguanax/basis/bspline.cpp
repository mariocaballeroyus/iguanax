/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/basis/bspline.hpp"

#include <algorithm>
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

void BSpline::derivatives_on(int element,
                             std::span<const double> points,
                             std::span<Eigen::MatrixXd> derivatives) const
{
    const std::span<const double> knots = knot_vector_.knots();
    const int degree = knot_vector_.degree();
    const int span = knot_vector_.element_span(element);
    const Eigen::Index num_points = points.size();

    // Orders up to the degree are computed, and those above it vanish
    const int num_orders = static_cast<int>(derivatives.size());
    const int highest = std::min(num_orders - 1, degree);

    for (Eigen::MatrixXd& derivative : derivatives) {
        derivative.resize(knot_vector_.num_active(), num_points);
    }

    for (int k = highest + 1; k < num_orders; ++k) {
        derivatives[k].setZero();
    }

    // Inverse denominators of the Cox-de Boor coefficients, constant in u
    std::array<std::array<double, max_degree>, max_degree + 1> inverses;

    // Loop over the degrees j
    for (int j = 1; j <= degree; ++j) {
        // Loop over the functions r of degree j - 1
        for (int r = 0; r < j; ++r) {
            const int end = span + r + 1;
            inverses[j][r] = 1.0 / (knots[end] - knots[end - j]);
        }
    }

    // Coefficients of derivatives of the functions of degree q, constant in u
    std::array<std::array<double, max_degree>, max_degree + 1> coefficients;

    // Loop over the degrees q that the derivatives go through
    for (int q = degree - highest + 1; q <= degree; ++q) {
        // Loop over the functions r of degree q - 1
        for (int r = 0; r < q; ++r) {
            coefficients[q][r] = q * inverses[q][r];
        }
    }

    // Functions of every degree j active on the element at a point, function
    // r of degree j in row j, and the varying numerators of Cox-de Boor
    std::array<std::array<double, max_degree + 1>, max_degree + 1> functions;
    std::array<double, max_degree + 1> left;
    std::array<double, max_degree + 1> right;

    // Derivatives of an order below k of the functions of a degree below p
    std::array<double, max_degree + 1> lower;

    for (Eigen::Index point = 0; point < num_points; ++point) {
        const double u = points[point];

        // At degree 0, the only active function is one on the span
        functions[0][0] = 1.0;

        // Loop over the degrees j, each built from the one before
        for (int j = 1; j <= degree; ++j) {
            left[j] = u - knots[span + 1 - j];
            right[j] = knots[span + j] - u;

            double saved = 0.0;

            // Loop over the functions r of degree j - 1
            for (int r = 0; r < j; ++r) {
                const double scaled = functions[j - 1][r] * inverses[j][r];
                functions[j][r] = saved + right[r + 1] * scaled;
                saved = left[j - r] * scaled;
            }

            functions[j][j] = saved;
        }

        // Order 0 is the functions of degree p
        double* const values = derivatives[0].col(point).data();

        for (int r = 0; r <= degree; ++r) {
            values[r] = functions[degree][r];
        }

        // Loop over the orders k: from the functions of degree p - k, each
        // degree up to p adds one order
        for (int k = 1; k <= highest; ++k) {
            const double* source = functions[degree - k].data();

            // Loop over the degrees q, the last one written to the output
            for (int q = degree - k + 1; q <= degree; ++q) {
                double* const target = (q == degree)
                                           ? derivatives[k].col(point).data()
                                           : lower.data();

                // Left term of the current function, none for the first
                double saved = 0.0;

                // Loop over the functions r of degree q - 1, each read before
                // the target, which may be the source, is written
                for (int r = 0; r < q; ++r) {
                    const double scaled = source[r] * coefficients[q][r];
                    target[r] = saved - scaled;
                    saved = scaled;
                }

                // The last function has only its left term
                target[q] = saved;
                source = target;
            }
        }
    }
}

} // namespace iguanax

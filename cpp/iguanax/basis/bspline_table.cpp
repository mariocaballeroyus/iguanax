/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/basis/bspline_table.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

BSplineTable::BSplineTable(const BSpline& bspline,
                           int begin,
                           int end,
                           std::span<const double> points,
                           int num_orders)
    : begin_(begin),
      num_orders_(num_orders),
      num_active_(bspline.knot_vector().num_active()),
      num_points_(static_cast<Eigen::Index>(points.size()))
{
    const KnotVector& knot_vector = bspline.knot_vector();
    const std::span<const double> knots = knot_vector.knots();

    assert(0 <= begin && begin <= end && end <= knot_vector.num_elements());
    assert(num_orders >= 1);

    const std::size_t num_elements = static_cast<std::size_t>(end - begin);
    const std::size_t matrix_size =
        static_cast<std::size_t>(num_active_ * num_points_);

    derivatives_.resize(num_elements * num_orders * matrix_size);

    // Points of an element and the derivatives at them, reused by every one
    std::vector<double> mapped(points.size());
    std::vector<Eigen::MatrixXd> computed(num_orders);

    double* matrix = derivatives_.data();

    // Loop over the elements e of the range
    for (int e = begin; e < end; ++e) {
        // The element starts at a = t_s and has the length h = t_{s+1} - t_s
        const int span = knot_vector.element_span(e);
        const double a = knots[span];
        const double h = knots[span + 1] - a;

        // Loop over the points q, each mapped to the element: u_q = a + h x_q
        for (std::size_t q = 0; q < points.size(); ++q) {
            mapped[q] = a + h * points[q];
        }

        bspline.derivatives_on(e, mapped, computed);

        // Loop over the orders k, each copied to its matrix of the table
        for (int k = 0; k < num_orders; ++k) {
            std::copy_n(computed[k].data(), matrix_size, matrix);
            matrix += matrix_size;
        }
    }
}

BSplineTable::BSplineTable(
    const BSpline& bspline, int begin, int end, Side side, int num_orders)
    : begin_(begin),
      num_orders_(num_orders),
      num_active_(bspline.knot_vector().num_active()),
      num_points_(1)
{
    const KnotVector& knot_vector = bspline.knot_vector();
    const std::span<const double> knots = knot_vector.knots();

    assert(0 <= begin && begin <= end && end <= knot_vector.num_elements());
    assert(num_orders >= 1);

    const std::size_t num_elements = static_cast<std::size_t>(end - begin);
    const std::size_t matrix_size = static_cast<std::size_t>(num_active_);

    derivatives_.resize(num_elements * num_orders * matrix_size);

    // Derivatives at the end of an element, reused by every one
    std::vector<Eigen::MatrixXd> computed(num_orders);

    double* matrix = derivatives_.data();

    // Loop over the elements e of the range
    for (int e = begin; e < end; ++e) {
        // The end of the element is the knot t_s or t_{s+1}
        const int span = knot_vector.element_span(e);
        const double u = knots[side == Side::lower ? span : span + 1];

        bspline.derivatives_on(e, {&u, 1}, computed);

        // Loop over the orders k, each copied to its column of the table
        for (int k = 0; k < num_orders; ++k) {
            std::copy_n(computed[k].data(), matrix_size, matrix);
            matrix += matrix_size;
        }
    }
}

} // namespace iguanax

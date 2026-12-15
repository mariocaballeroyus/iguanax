/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_BASIS_BSPLINE_HPP
#define IGUANAX_BASIS_BSPLINE_HPP

#include <span>

#include <Eigen/Core>

#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Univariate B-spline basis of the spline space of a knot vector
 *
 * The knot vector fixes the degree p, the functions N_0, ..., N_{n-1} and
 * their elements. On the element of span s, the active functions
 * N_{s-p}, ..., N_s are each one polynomial of degree p, which the basis
 * evaluates at given parameters
 *
 * Replicated: every rank builds it from the same knot vector and holds an
 * identical copy
 */
class BSpline
{
public:
    /// @brief Largest degree that the evaluation supports
    static constexpr int max_degree = 10;

    /**
     * @brief Constructs the B-spline basis of a knot vector
     *
     * @param knot_vector Knot vector, with the degree of the basis
     *
     * @throws std::invalid_argument If the degree exceeds max_degree
     */
    explicit BSpline(KnotVector knot_vector);

    /// @brief Knot vector, with the degree, functions and elements
    const KnotVector& knot_vector() const noexcept { return knot_vector_; }

    /**
     * @brief Evaluates the functions active on an element
     *
     * Each function is evaluated as its polynomial on the element: at the
     * element ends the values are the limits from inside, and beyond them
     * those of the polynomial extended
     *
     * @param element Element index
     * @param points Parameters at which the functions are evaluated
     * @param values Values, of size p + 1 by the number of points, with row
     *        r for the function first_active(element) + r. It is resized
     *        when necessary
     *
     * @pre @p element lies in [0, knot_vector().num_elements())
     */
    void evaluate_on(int element,
                     std::span<const double> points,
                     Eigen::MatrixXd& values) const;

    /**
     * @brief Evaluates the functions active on an element and their
     *        derivatives with respect to the parameter
     *
     * Each function is evaluated as its polynomial on the element: at the
     * element ends the derivatives are the limits from inside, and beyond
     * them those of the polynomial extended. The derivatives of an order
     * above the degree vanish
     *
     * @param element Element index
     * @param points Parameters at which the functions are evaluated
     * @param derivatives Derivatives of each order k, from 0 to
     *        derivatives.size() - 1, each of size (p+1,num_points) with row
     *        r for the function first_active(element) + r. Each is resized
     *        when necessary
     *
     * @pre @p element lies in [0, knot_vector().num_elements())
     * @pre @p derivatives is not empty
     */
    void derivatives_on(int element,
                        std::span<const double> points,
                        std::span<Eigen::MatrixXd> derivatives) const;

private:
    /// @brief Knot vector, with the degree, functions and elements
    KnotVector knot_vector_;
};

} // namespace iguanax

#endif // IGUANAX_BASIS_BSPLINE_HPP

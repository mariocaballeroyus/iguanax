/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_BASIS_BSPLINE_TABLE_HPP
#define IGUANAX_BASIS_BSPLINE_TABLE_HPP

#include <span>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"
#include "iguanax/grid/face.hpp"

namespace iguanax
{

/**
 * @brief Table of the functions of a univariate B-spline basis and their
 *        derivatives, at the same points of each element of a range
 *
 * The points are given on the reference interval [0, 1], and the element
 * that starts at a with length h takes the point x to u = a + h x. Or the
 * table holds a single point per element, one of its two ends, which is a
 * knot and is taken as it is. On each element the table holds the
 * derivatives of its active functions, of every order below a given number,
 * as BSpline::derivatives_on() gives them at its points. They are computed
 * once, at construction, and handed out as views: the factors of the
 * Kronecker products of a tensor-product basis
 *
 * Rank-local: a rank builds it for a range of elements, such as its own in
 * one direction, without communicating
 */
class BSplineTable
{
public:
    /**
     * @brief Tabulates a basis on a range of its elements
     *
     * @param bspline Univariate basis
     * @param begin First element of the range
     * @param end One past the last element of the range
     * @param points Points on the reference interval [0, 1], the same for
     *        every element
     * @param num_orders Number of orders held, from order 0, the values
     *
     * @pre 0 <= @p begin <= @p end <= bspline.knot_vector().num_elements()
     * @pre @p num_orders is positive
     */
    BSplineTable(const BSpline& bspline,
                 int begin,
                 int end,
                 std::span<const double> points,
                 int num_orders);

    /**
     * @brief Tabulates a basis at one end of each element of a range
     *
     * The table holds one point per element: its start or its end. That
     * point is a knot, taken as it is and not as the start of the element
     * plus its length, which can miss it in the last place, so that the
     * functions that vanish there are exactly zero. The derivatives are
     * the limits from inside the element
     *
     * @param bspline Univariate basis
     * @param begin First element of the range
     * @param end One past the last element of the range
     * @param side End of each element: its start on the lower side, its
     *        end on the upper one
     * @param num_orders Number of orders held, from order 0, the values
     *
     * @pre 0 <= @p begin <= @p end <= bspline.knot_vector().num_elements()
     * @pre @p num_orders is positive
     */
    BSplineTable(
        const BSpline& bspline, int begin, int end, Side side, int num_orders);

    /**
     * @brief Factor of an element and an order: the derivatives of that order
     *        of the functions active on the element, at its points
     *
     * @param element Element index, as the knot vector numbers it
     * @param order Order of the derivative, 0 for the values
     * @return View of size (p+1,num_points), with row r for the function
     *         first_active(element) + r, valid while the table lives
     *
     * @pre @p element lies in [begin, end)
     * @pre @p order lies in [0, num_orders)
     */
    Eigen::Map<const Eigen::MatrixXd> factor_on(int element,
                                                int order) const noexcept
    {
        // The matrices follow one another: the orders of an element, then
        // those of the next element
        const Eigen::Index matrix =
            static_cast<Eigen::Index>(element - begin_) * num_orders_ + order;

        return {derivatives_.data() + matrix * num_active_ * num_points_,
                num_active_, num_points_};
    }

private:
    /// @brief First element of the range
    int begin_;

    /// @brief Number of orders held
    int num_orders_;

    /// @brief Number of functions active on each element, p + 1
    Eigen::Index num_active_;

    /// @brief Number of points of each element
    Eigen::Index num_points_;

    /// @brief Derivatives, element after element and order after order, each
    ///        a matrix of size (p+1,num_points) stored by columns
    std::vector<double> derivatives_;
};

} // namespace iguanax

#endif // IGUANAX_BASIS_BSPLINE_TABLE_HPP

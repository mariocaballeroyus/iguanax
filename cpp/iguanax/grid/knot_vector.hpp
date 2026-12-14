/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GRID_KNOT_VECTOR_HPP
#define IGUANAX_GRID_KNOT_VECTOR_HPP

#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace iguanax
{

/**
 * @brief Open knot vector of a univariate spline space of a given degree
 *
 * With the degree p, the knots t_0 <= ... <= t_{m-1} are open: the first
 * p + 1 are equal, and so are the last p + 1. They fix the parametric domain
 * [t_0, t_{m-1}] and its elements, the non-empty knot spans inside it,
 * numbered from 0 in increasing order of the parameter
 *
 * Replicated: every rank builds it from the same degree and knots and holds
 * an identical copy
 */
class KnotVector
{
public:
    /**
     * @brief Constructs the knot vector of a spline space
     *
     * @param degree Polynomial degree p of the space
     * @param knots Non-decreasing knots
     *
     * @throws std::invalid_argument If the degree is negative
     * @throws std::invalid_argument If a knot is not finite
     * @throws std::invalid_argument If the knots decrease
     * @throws std::invalid_argument If the knots number fewer than 2(p + 1)
     * @throws std::invalid_argument If the knots are not open
     * @throws std::invalid_argument If one knot repeats more than p + 1 times
     */
    KnotVector(int degree, std::vector<double> knots);

    /// @brief Polynomial degree of the space
    int degree() const noexcept { return degree_; }

    /// @brief Non-decreasing knots
    std::span<const double> knots() const noexcept { return knots_; }

    /// @brief Number of functions of the spline space, m - p - 1
    int num_functions() const noexcept
    {
        return static_cast<int>(knots_.size()) - degree_ - 1;
    }

    /// @brief Number of functions active on each element, p + 1
    int num_active() const noexcept { return degree_ + 1; }

    /// @brief Number of elements
    int num_elements() const noexcept
    {
        return static_cast<int>(element_spans_.size());
    }

    /**
     * @brief Index s of the knot at which an element starts, the last of its
     *        repeats, so that t_s < t_{s+1}
     *
     * The element runs from t_s to t_{s+1}, and the functions active on it
     * are those of index s - p to s
     *
     * @param element Element index
     *
     * @pre @p element lies in [0, num_elements())
     */
    int element_span(int element) const noexcept
    {
        return element_spans_[static_cast<std::size_t>(element)];
    }

    /**
     * @brief Index of the first function active on an element, s - p with s
     *        the span of the element
     *
     * @param element Element index
     *
     * @pre @p element lies in [0, num_elements())
     */
    int first_active(int element) const noexcept
    {
        return element_span(element) - degree_;
    }

    /**
     * @brief First element of the support of a function: the first one
     *        whose span s reaches the function, s >= i
     *
     * @param function Function index i
     *
     * @pre @p function lies in [0, num_functions())
     */
    int first_element(int function) const noexcept
    {
        const auto element = std::ranges::lower_bound(element_spans_, function);

        return static_cast<int>(element - element_spans_.begin());
    }

    /**
     * @brief Last element of the support of a function: the last one whose
     *        span s still has the function active, s <= i + p
     *
     * @param function Function index i
     *
     * @pre @p function lies in [0, num_functions())
     */
    int last_element(int function) const noexcept
    {
        const auto element =
            std::ranges::upper_bound(element_spans_, function + degree_);

        return static_cast<int>(element - element_spans_.begin()) - 1;
    }

private:
    /// @brief Polynomial degree p of the space
    int degree_;

    /// @brief Non-decreasing knots t_0, ..., t_{m-1}
    std::vector<double> knots_;

    /// @brief Index of the knot at which each element starts, increasing
    std::vector<int> element_spans_;
};

} // namespace iguanax

#endif // IGUANAX_GRID_KNOT_VECTOR_HPP

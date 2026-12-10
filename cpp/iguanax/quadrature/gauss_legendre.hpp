/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_QUADRATURE_GAUSS_LEGENDRE_HPP
#define IGUANAX_QUADRATURE_GAUSS_LEGENDRE_HPP

#include <span>
#include <vector>

namespace iguanax
{

/**
 * @brief Gauss-Legendre quadrature rule on the reference interval [0, 1]
 *
 * The n points x_q and weights w_q integrate every polynomial f of degree up
 * to 2n - 1 exactly,
 *
 *     int_{0}^{1} f(x) dx = sum_{q=0}^{n-1} w_q f(x_q)
 *
 * The points are the roots of the Legendre polynomial of degree n, mapped to
 * [0, 1], and are read from a table
 *
 * Replicated: every rank builds it from the same number of points and holds
 * an identical copy
 */
class GaussLegendre
{
public:
    /// @brief Largest number of tabulated reference quadratures
    static constexpr int max_points = 12;

    /**
     * @brief Constructs the rule of a given number of points
     *
     * @param num_points Number of points n
     *
     * @throws std::invalid_argument If the number of points is not positive
     * @throws std::invalid_argument If the number of points exceeds
     *         max_points
     */
    explicit GaussLegendre(int num_points);

    /// @brief Number of points n
    int num_points() const noexcept { return static_cast<int>(points_.size()); }

    /// @brief Points x_q, increasing and inside (0, 1)
    std::span<const double> points() const noexcept { return points_; }

    /// @brief Weights w_q, positive and summing to 1
    std::span<const double> weights() const noexcept { return weights_; }

private:
    /// @brief Points x_0 < ... < x_{n-1}
    std::vector<double> points_;

    /// @brief Weights w_0, ..., w_{n-1}
    std::vector<double> weights_;
};

} // namespace iguanax

#endif // IGUANAX_QUADRATURE_GAUSS_LEGENDRE_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_BILINEAR_TERM_HPP
#define IGUANAX_FORMS_BILINEAR_TERM_HPP

#include <array>

namespace iguanax
{

/**
 * @brief Term of a bilinear form: a constant times the integral of a
 *        derivative of the test function N by a derivative of the trial
 *        function M
 *
 *     c int D^alpha N(u) D^beta M(u) du
 *
 * with the orders alpha_k and beta_k of the derivatives along each direction
 * k. The mass matrix is one term of orders zero, and the Laplacian one term
 * per direction, of order one along it for both functions. A form with
 * coefficients multiplies the integrand of each term by a coefficient kappa
 * of its own, given at the points of its rule
 *
 * Replicated: every rank describes a form with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct BilinearTerm
{
    /// @brief Order alpha_k of the derivative of the test function along
    ///        each direction
    std::array<int, d> test_orders;

    /// @brief Order beta_k of the derivative of the trial function along
    ///        each direction
    std::array<int, d> trial_orders;

    /// @brief Constant c
    double constant;
};

} // namespace iguanax

#endif // IGUANAX_FORMS_BILINEAR_TERM_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_FLUX_HPP
#define IGUANAX_CONDITIONS_FLUX_HPP

#include <array>
#include <vector>

namespace iguanax
{

/**
 * @brief Term of a flux: a constant by a derivative of the function M
 *
 *     c D^gamma M
 *
 * with the order gamma_l of the derivative along each direction l
 *
 * Replicated: every rank describes a flux with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct FluxTerm
{
    /// @brief Order gamma_l of the derivative of the function along each
    ///        direction
    std::array<int, d> orders;

    /// @brief Constant c
    double constant;
};

/**
 * @brief Flux of a formulation: the vector whose component along the outward
 *        normal of a boundary is conjugate to the values of the function
 *        there. Component k is the sum of its terms
 *
 * It is what integrating the form of the elements by parts leaves on a
 * face. A term of that form with the constant c, the derivative of order
 * one along direction k of the test function and the orders gamma of the
 * trial function gives the term {gamma, c} of component k. With e_l the
 * orders of one along direction l and zero along the others, the stiffness
 * of the Laplacian gives the gradient, the one term {e_k, 1} for each
 * component k, without the minus sign of a heat flux, and that of a
 * conductivity tensor K the terms {e_l, K_kl} of component k. In two
 * directions the gradient is
 *
 *     flux[0] = {FluxTerm<2>{{1, 0}, 1.0}};
 *     flux[1] = {FluxTerm<2>{{0, 1}, 1.0}};
 *
 * Replicated: every rank describes a formulation with the same flux
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
using Flux = std::array<std::vector<FluxTerm<d>>, d>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_FLUX_HPP

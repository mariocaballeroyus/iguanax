/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_SPACES_DIVERGENCE_CONFORMING_HPP
#define IGUANAX_SPACES_DIVERGENCE_CONFORMING_HPP

#include <array>
#include <vector>

#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Knot vectors of the divergence-conforming spaces of a pressure
 *        space: one space per component of the velocity, whose divergence is
 *        a function of the pressure space, and the pressure space itself
 *
 * With a pressure of degree p_l along each direction l, component k of the
 * velocity has degree p_k + 1 along direction k and p_l along the others, on
 * the same breakpoints and with every interior knot repeated as often. Along
 * direction k its knots are those of the pressure, with the first and the
 * last repeated once more. With the n functions N_j of the pressure in that
 * direction and its knots t, the derivatives of the functions R_i of the
 * component are
 *
 *     R_i' = a_{i-1} N_{i-1} - a_i N_i,  a_j = (p_k + 1) / (t_{j+p_k+1} - t_j)
 *
 * without the terms of index -1 and n. So the derivative of component k along
 * direction k, and with it the divergence, is a function of the pressure
 * space, and every function of that space is a divergence
 *
 * Any pressure space gives a velocity whose normal component is continuous
 * across the elements, as Darcy's problem needs. Stokes' problem needs a
 * velocity that is continuous, which asks more of the pressure: a degree p_l
 * of at least one, and interior knots repeated at most p_l times, along
 * every direction l. It is not checked here
 *
 * In one direction, the one component is the pressure space with its degree
 * raised. The pressure and the result are replicated, and nothing is
 * communicated
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param pressure Knot vector of the pressure space in each direction
 * @return Knot vectors of d + 1 spaces, one in each direction for each:
 *         those of components 0 to d - 1 of the velocity, and then those of
 *         the pressure
 */
template<int d> requires(d >= 1 && d <= 3)
std::vector<std::array<KnotVector, d>> divergence_conforming(
    const std::array<KnotVector, d>& pressure);

} // namespace iguanax

#endif // IGUANAX_SPACES_DIVERGENCE_CONFORMING_HPP

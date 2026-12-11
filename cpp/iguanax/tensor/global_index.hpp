/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_TENSOR_GLOBAL_INDEX_HPP
#define IGUANAX_TENSOR_GLOBAL_INDEX_HPP

#include <array>
#include <cstdint>
#include <vector>

namespace iguanax
{

/**
 * @brief Global index of an entry of a tensor grid cut into boxes
 *
 * Each direction is cut into ranges, whose products are boxes, ordered with
 * direction 0 fastest. The boxes are numbered one after another, and the
 * entries of a box with direction 0 fastest, so that every box holds one
 * contiguous block of indices
 *
 * With s_k and w_k the start and the width in direction k of the box that
 * holds the entry, l_k = i_k - s_k its place inside it, and n_k the number
 * of indices of the direction, for d = 3 the global index is
 *
 *     s_2 n_0 n_1 + w_2 s_1 n_0 + w_2 w_1 s_0 + l_0 + w_0 (l_1 + w_1 l_2)
 *
 * whose first three terms count the entries of the boxes before it
 *
 * @tparam d Number of directions of the grid, from 1 to 3
 *
 * @param cuts First index of each range of each direction, followed by the
 *        number of indices of the direction
 * @param index Index of the entry in each direction
 *
 * @return Global index of the entry
 *
 * @pre The cuts of each direction start at zero and increase
 * @pre index[k] lies in [0, number of indices of direction k)
 */
template<int d> requires(d >= 1 && d <= 3)
std::int64_t global_index(const std::array<std::vector<int>, d>& cuts,
                          const std::array<int, d>& index) noexcept;

} // namespace iguanax

#endif // IGUANAX_TENSOR_GLOBAL_INDEX_HPP

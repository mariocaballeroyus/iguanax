/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/tensor/global_index.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
std::int64_t global_index(const std::array<std::vector<int>, d>& cuts,
                          const std::array<int, d>& index) noexcept
{
    // Start s_k and width w_k of the range that holds the entry, and place
    // l_k of the entry inside it
    std::array<std::int64_t, d> start;
    std::array<std::int64_t, d> width;
    std::array<std::int64_t, d> inside;

    for (int k = 0; k < d; ++k) {
        // The range is the last one that starts at or before the entry
        const auto next = std::ranges::upper_bound(cuts[k], index[k]);
        const std::size_t range = (next - cuts[k].begin()) - 1;

        start[k] = cuts[k][range];
        width[k] = cuts[k][range + 1] - start[k];
        inside[k] = index[k] - start[k];
    }

    // The entries of the boxes before it, which fill whole slabs, and then
    // its place inside the box, with direction 0 fastest
    if constexpr (d == 1) {
        // s_0 + l_0
        return start[0] + inside[0];
    }
    else if constexpr (d == 2) {
        const std::int64_t n_0 = cuts[0].back();

        // s_1 n_0 + w_1 s_0 + l_0 + w_0 l_1
        return start[1] * n_0 + width[1] * start[0] + inside[0]
               + width[0] * inside[1];
    }
    else {
        const std::int64_t n_0 = cuts[0].back();
        const std::int64_t n_1 = cuts[1].back();

        // s_2 n_0 n_1 + w_2 s_1 n_0 + w_2 w_1 s_0 + l_0 + w_0 (l_1 + w_1 l_2)
        return start[2] * n_0 * n_1 + width[2] * start[1] * n_0
               + width[2] * width[1] * start[0] + inside[0]
               + width[0] * (inside[1] + width[1] * inside[2]);
    }
}

template std::int64_t global_index<1>(const std::array<std::vector<int>, 1>&,
                                      const std::array<int, 1>&) noexcept;
template std::int64_t global_index<2>(const std::array<std::vector<int>, 2>&,
                                      const std::array<int, 2>&) noexcept;
template std::int64_t global_index<3>(const std::array<std::vector<int>, 3>&,
                                      const std::array<int, 3>&) noexcept;

} // namespace iguanax

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/basis/tensor_bspline.hpp"

#include <array>
#include <cstdint>
#include <utility>

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
TensorBSpline<d>::TensorBSpline(std::array<BSpline, d> bsplines)
    : bsplines_(std::move(bsplines))
{
}

template<int d> requires(d >= 1 && d <= 3)
std::int64_t TensorBSpline<d>::num_functions() const noexcept
{
    // The product of the numbers of functions in each direction
    std::int64_t count = 1;

    for (const BSpline& basis : bsplines_) {
        count *= basis.knot_vector().num_functions();
    }

    return count;
}

template<int d> requires(d >= 1 && d <= 3)
std::int64_t TensorBSpline<d>::num_elements() const noexcept
{
    // The product of the numbers of elements in each direction
    std::int64_t count = 1;

    for (const BSpline& basis : bsplines_) {
        count *= basis.knot_vector().num_elements();
    }

    return count;
}

template<int d> requires(d >= 1 && d <= 3)
int TensorBSpline<d>::num_active() const noexcept
{
    // The product of p_k + 1 over the directions
    int count = 1;

    for (const BSpline& basis : bsplines_) {
        count *= basis.knot_vector().num_active();
    }

    return count;
}

template class TensorBSpline<1>;
template class TensorBSpline<2>;
template class TensorBSpline<3>;

} // namespace iguanax

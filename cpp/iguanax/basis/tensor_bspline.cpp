/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/basis/tensor_bspline.hpp"

#include <array>
#include <cstdint>
#include <span>
#include <utility>

#include <Eigen/Core>

#include "iguanax/tensor/kronecker_product.hpp"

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

template<int d> requires(d >= 1 && d <= 3)
void TensorBSpline<d>::evaluate_on(const MultiIndex& element,
                                   const PointGrid& points,
                                   Factors& factors,
                                   Eigen::MatrixXd& values) const
{
    // Loop over the directions k, each evaluated at its own points only
    for (int k = 0; k < d; ++k) {
        bsplines_[k].evaluate_on(element[k], points[k], factors[k]);
    }

    // Values = F_{d-1} x ... x F_0
    if constexpr (d == 1) {
        kronecker_product<1>({factors[0]}, values);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({factors[0], factors[1]}, values);
    }
    else {
        kronecker_product<3>({factors[0], factors[1], factors[2]}, values);
    }
}

template<int d> requires(d >= 1 && d <= 3)
void TensorBSpline<d>::gradients_on(const MultiIndex& element,
                                    const PointGrid& points,
                                    DerivativeFactors& factors,
                                    Gradients& gradients) const
{
    // Loop over the directions k, each with its values and first derivatives
    for (int k = 0; k < d; ++k) {
        bsplines_[k].derivatives_on(element[k], points[k],
                                    std::span(factors[k]).first(2));
    }

    // Loop over the directions k of the derivative
    for (int k = 0; k < d; ++k) {
        // Order of the derivative of the factor of each direction
        MultiIndex orders{};
        orders[k] = 1;

        // Gradient k = F_{d-1} x ... x F_0, each factor of its order
        if constexpr (d == 1) {
            kronecker_product<1>({factors[0][orders[0]]}, gradients[k]);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>({factors[0][orders[0]], factors[1][orders[1]]},
                                 gradients[k]);
        }
        else {
            kronecker_product<3>({factors[0][orders[0]], factors[1][orders[1]],
                                  factors[2][orders[2]]},
                                 gradients[k]);
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void TensorBSpline<d>::hessians_on(const MultiIndex& element,
                                   const PointGrid& points,
                                   DerivativeFactors& factors,
                                   Hessians& hessians) const
{
    // Loop over the directions k, each with its values and first two
    // derivatives
    for (int k = 0; k < d; ++k) {
        bsplines_[k].derivatives_on(element[k], points[k], factors[k]);
    }

    // The mixed derivatives follow the d pure ones
    int mixed = d;

    // Loop over the directions k of the first derivative
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the second derivative, from k on
        for (int l = k; l < d; ++l) {
            // Order of the derivative of the factor of each direction
            MultiIndex orders{};
            ++orders[k];
            ++orders[l];

            Eigen::MatrixXd& hessian =
                (k == l) ? hessians[k] : hessians[mixed++];

            // Hessian = F_{d-1} x ... x F_0, each factor of its order
            if constexpr (d == 1) {
                kronecker_product<1>({factors[0][orders[0]]}, hessian);
            }
            else if constexpr (d == 2) {
                kronecker_product<2>(
                    {factors[0][orders[0]], factors[1][orders[1]]}, hessian);
            }
            else {
                kronecker_product<3>({factors[0][orders[0]],
                                      factors[1][orders[1]],
                                      factors[2][orders[2]]},
                                     hessian);
            }
        }
    }
}

template class TensorBSpline<1>;
template class TensorBSpline<2>;
template class TensorBSpline<3>;

} // namespace iguanax

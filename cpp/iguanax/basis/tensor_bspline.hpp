/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_BASIS_TENSOR_BSPLINE_HPP
#define IGUANAX_BASIS_TENSOR_BSPLINE_HPP

#include <array>
#include <cstdint>
#include <span>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"

namespace iguanax
{

/**
 * @brief Tensor-product B-spline basis of a patch, with one univariate basis
 *        per parametric direction
 *
 * Functions and elements are products of univariate ones, one per
 * direction, identified by multi-indices i = (i_0, ..., i_{d-1}):
 *
 *     N_i(u) = N^0_{i_0}(u_0) ... N^{d-1}_{i_{d-1}}(u_{d-1})
 *
 * Multi-indices are ordered lexicographically, with direction 0 fastest
 *
 * Replicated: every rank builds it from the same univariate bases and holds
 * an identical copy
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class TensorBSpline
{
public:
    /// @brief Index in each direction of an element or a function
    using MultiIndex = std::array<int, d>;

    /// @brief Tensor grid of points, given by its coordinates in each direction
    using PointGrid = std::array<std::span<const double>, d>;

    /// @brief Univariate values of each direction, of size (p_k+1,n_k)
    using Factors = std::array<Eigen::MatrixXd, d>;

    /// @brief Univariate derivatives of orders 0 to 2 of each direction, each
    ///        of size (p_k+1,n_k)
    using DerivativeFactors = std::array<std::array<Eigen::MatrixXd, 3>, d>;

    /// @brief Derivative along each direction
    using Gradients = std::array<Eigen::MatrixXd, d>;

    /// @brief Second derivatives: along each direction, and then along each
    ///        pair of directions k < l, in lexicographic order
    using Hessians = std::array<Eigen::MatrixXd, d*(d + 1) / 2>;

    /**
     * @brief Constructs the tensor product of univariate bases
     *
     * @param bsplines Univariate basis of each direction
     */
    explicit TensorBSpline(std::array<BSpline, d> bsplines);

    /**
     * @brief Univariate basis of a direction
     *
     * @param direction Direction index
     *
     * @pre @p direction lies in [0, d)
     */
    const BSpline& bspline(int direction) const noexcept
    {
        return bsplines_[direction];
    }

    /// @brief Number of functions
    std::int64_t num_functions() const noexcept;

    /// @brief Number of elements
    std::int64_t num_elements() const noexcept;

    /// @brief Number of functions active on each element
    int num_active() const noexcept;

    /**
     * @brief Evaluates the functions active on an element at a grid of points
     *
     * Each function is evaluated as its polynomial on the element. The values
     * are the Kronecker product of factors[d-1], ..., factors[0]
     *
     * @param element Index of the element in each direction
     * @param points Grid of points
     * @param factors Univariate values of each direction, resized when needed
     * @param values Values of size (num_active,num_points), rows and columns
     *        ordered as their multi-indices, resized when needed
     *
     * @pre element[k] lies in [0, bspline(k).knot_vector().num_elements())
     */
    void evaluate_on(const MultiIndex& element,
                     const PointGrid& points,
                     Factors& factors,
                     Eigen::MatrixXd& values) const;

    /**
     * @brief Evaluates the gradients, with respect to the parameters, of the
     *        functions active on an element at a grid of points
     *
     * Each function is differentiated as its polynomial on the element. The
     * derivative along direction k is the Kronecker product of the values,
     * with the first derivatives in place of the values of direction k
     *
     * @param element Index of the element in each direction
     * @param points Grid of points
     * @param factors Univariate derivatives of each direction, of which
     *        orders 0 and 1 are computed, resized when needed
     * @param gradients Derivative along each direction, each of size
     *        (num_active,num_points) with rows and columns ordered as their
     *        multi-indices, resized when needed
     *
     * @pre element[k] lies in [0, bspline(k).knot_vector().num_elements())
     */
    void gradients_on(const MultiIndex& element,
                      const PointGrid& points,
                      DerivativeFactors& factors,
                      Gradients& gradients) const;

    /**
     * @brief Evaluates the Hessians, with respect to the parameters, of the
     *        functions active on an element at a grid of points
     *
     * Each function is differentiated as its polynomial on the element. The
     * second derivative along directions k and l is the Kronecker product of
     * the values, with the second derivatives in place of the values of
     * direction k when k = l, and the first derivatives in place of those
     * of directions k and l otherwise
     *
     * @param element Index of the element in each direction
     * @param points Grid of points
     * @param factors Univariate derivatives of each direction, of orders 0
     *        to 2, resized when needed
     * @param hessians Second derivative along each direction, and then
     *        along each pair of directions k < l in lexicographic order,
     *        each of size (num_active,num_points) with rows and columns
     *        ordered as their multi-indices, resized when needed
     *
     * @pre element[k] lies in [0, bspline(k).knot_vector().num_elements())
     */
    void hessians_on(const MultiIndex& element,
                     const PointGrid& points,
                     DerivativeFactors& factors,
                     Hessians& hessians) const;

private:
    /// @brief Univariate basis of each direction
    std::array<BSpline, d> bsplines_;
};

extern template class TensorBSpline<1>;
extern template class TensorBSpline<2>;
extern template class TensorBSpline<3>;

} // namespace iguanax

#endif // IGUANAX_BASIS_TENSOR_BSPLINE_HPP

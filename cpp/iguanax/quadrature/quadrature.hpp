/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_QUADRATURE_QUADRATURE_HPP
#define IGUANAX_QUADRATURE_QUADRATURE_HPP

#include <array>

#include <Eigen/Core>

#include "iguanax/quadrature/gauss_legendre.hpp"

namespace iguanax
{

/**
 * @brief Quadrature of an element, given on the reference element [0, 1]^d
 *        and mapped to it
 *
 * The rule holds points and weights on the reference element. An element
 * whose lower corner is a and whose length in direction k is h_k takes the
 * point x of weight w of the reference element to the point u of weight v,
 *
 *     u_k = a_k + h_k x_k,    v = h_0 ... h_{d-1} w
 *
 * Only the reference rule is stored: the points and weights of an element
 * are computed when asked for, from its lower and upper corners
 *
 * Replicated: every rank builds it from the same rule and holds an identical
 * copy
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class Quadrature
{
public:
    /// @brief Coordinate in each direction of a corner of an element
    using Corner = std::array<double, d>;

    /**
     * @brief Constructs the tensor product of univariate rules
     *
     * The point q = (q_0, ..., q_{d-1}) takes coordinate k from point q_k of
     * the rule of direction k, and as weight the product of the weights of
     * those points. The points are ordered as their multi-indices, with
     * direction 0 fastest, as the columns of the values of a tensor-product
     * basis
     *
     * @param rules Univariate rule of each direction, on [0, 1]
     */
    explicit Quadrature(std::array<GaussLegendre, d> rules);

    /**
     * @brief Univariate rule of a direction, of a tensor product
     *
     * @param direction Direction index
     *
     * @pre @p direction lies in [0, d)
     */
    const GaussLegendre& rule(int direction) const noexcept
    {
        return rules_[direction];
    }

    /// @brief Number of points of an element
    int num_points() const noexcept
    {
        return static_cast<int>(reference_weights_.cols());
    }

    /**
     * @brief Maps the rule to an element
     *
     * @param lower Lower corner of the element, its start in each direction
     * @param upper Upper corner of the element, its end in each direction
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, in the order of the reference rule. It is
     *        resized when necessary
     * @param weights Weights of the points, num_points of them, which add up
     *        to the size of the element. It is resized when necessary
     */
    void map_to(const Corner& lower,
                const Corner& upper,
                Eigen::MatrixXd& points,
                Eigen::VectorXd& weights) const;

private:
    /// @brief Univariate rule of each direction, on [0, 1]
    std::array<GaussLegendre, d> rules_;

    /// @brief Coordinates of the points on the reference element, of size
    ///        (d,num_points), with one column per point
    Eigen::MatrixXd reference_points_;

    /// @brief Weights of the points on the reference element, of size
    ///        (1,num_points)
    Eigen::MatrixXd reference_weights_;
};

extern template class Quadrature<1>;
extern template class Quadrature<2>;
extern template class Quadrature<3>;

} // namespace iguanax

#endif // IGUANAX_QUADRATURE_QUADRATURE_HPP

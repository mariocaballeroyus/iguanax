/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/quadrature/quadrature.hpp"

#include <array>
#include <span>
#include <utility>

#include <Eigen/Core>

#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
Quadrature<d>::Quadrature(std::array<GaussLegendre, d> rules)
    : rules_(std::move(rules))
{
    // Points x_k and weights w_k of the rule of each direction as matrices
    // of one row, and a row of ones of the same size
    std::array<Eigen::MatrixXd, d> x, w, ones;

    for (int k = 0; k < d; ++k) {
        const std::span<const double> points = rules_[k].points();
        const std::span<const double> weights = rules_[k].weights();
        const Eigen::Index n_k = rules_[k].num_points();

        x[k] = Eigen::Map<const Eigen::RowVectorXd>(points.data(), n_k);
        w[k] = Eigen::Map<const Eigen::RowVectorXd>(weights.data(), n_k);
        ones[k] = Eigen::RowVectorXd::Ones(n_k);
    }

    // The weights are the Kronecker product of those of each direction
    if constexpr (d == 1) {
        kronecker_product<1>({w[0]}, reference_weights_);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({w[0], w[1]}, reference_weights_);
    }
    else {
        kronecker_product<3>({w[0], w[1], w[2]}, reference_weights_);
    }

    reference_points_.resize(d, reference_weights_.cols());

    // Loop over the coordinates k of the points, each the Kronecker product
    // of x_k with ones in the other directions
    Eigen::MatrixXd coordinate;

    for (int k = 0; k < d; ++k) {
        std::array<Eigen::MatrixXd, d> factors = ones;
        factors[k] = x[k];

        if constexpr (d == 1) {
            kronecker_product<1>({factors[0]}, coordinate);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>({factors[0], factors[1]}, coordinate);
        }
        else {
            kronecker_product<3>({factors[0], factors[1], factors[2]},
                                 coordinate);
        }

        reference_points_.row(k) = coordinate;
    }
}

template<int d> requires(d >= 1 && d <= 3)
void Quadrature<d>::map_to(const Corner& lower,
                           const Corner& upper,
                           Eigen::MatrixXd& points,
                           Eigen::VectorXd& weights) const
{
    points.resize(d, num_points());

    // Coordinate k of the points is u = a_k + h_k x, with a_k the start and
    // h_k the length of the element in direction k
    double size = 1.0;

    for (int k = 0; k < d; ++k) {
        const double h_k = upper[k] - lower[k];
        points.row(k) = lower[k] + h_k * reference_points_.row(k).array();
        size *= h_k;
    }

    // The weights scale with the size of the element, h_0 ... h_{d-1}
    weights = size * reference_weights_.row(0);
}

template class Quadrature<1>;
template class Quadrature<2>;
template class Quadrature<3>;

} // namespace iguanax

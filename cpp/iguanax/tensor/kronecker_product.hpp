/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_TENSOR_KRONECKER_PRODUCT_HPP
#define IGUANAX_TENSOR_KRONECKER_PRODUCT_HPP

#include <array>

#include <Eigen/Core>

namespace iguanax
{

/// @brief Factor of each direction, a view of a matrix or of a block of one
template<int d>
using FactorViews = std::array<Eigen::Ref<const Eigen::MatrixXd>, d>;

/**
 * @brief Kronecker product of one factor per direction
 *
 * Each row of the product combines one row of each factor, and each column
 * one column of each factor, both numbered with direction 0 fastest
 *
 * @tparam d Number of factors, from 1 to 3
 *
 * @param factors Factor of each direction
 * @param product Kronecker product, resized when needed
 *
 * @pre Factors 0 to d - 2 have at most 2 (BSpline::max_degree + 1) rows: the
 *      functions of two elements along a direction
 * @pre @p product shares no storage with the factors
 */
template<int d> requires(d >= 1 && d <= 3)
void kronecker_product(const FactorViews<d>& factors, Eigen::MatrixXd& product);

/**
 * @brief Adds the Kronecker product of one factor per direction to a matrix
 *
 * It adds what kronecker_product() writes, entry by entry, to what the
 * matrix holds: a sum of Kronecker products, such as the terms of a form on
 * an element, then needs no product written apart and added afterwards
 *
 * @tparam d Number of factors, from 1 to 3
 *
 * @param factors Factor of each direction
 * @param matrix Matrix to which the Kronecker product is added
 *
 * @pre @p matrix has the size of the Kronecker product
 * @pre Factors 0 to d - 2 have at most 2 (BSpline::max_degree + 1) rows: the
 *      functions of two elements along a direction
 * @pre @p matrix shares no storage with the factors
 */
template<int d> requires(d >= 1 && d <= 3)
void add_kronecker_product(const FactorViews<d>& factors,
                           Eigen::MatrixXd& matrix);

} // namespace iguanax

#endif // IGUANAX_TENSOR_KRONECKER_PRODUCT_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_TENSOR_KHATRI_RAO_PRODUCT_HPP
#define IGUANAX_TENSOR_KHATRI_RAO_PRODUCT_HPP

#include <Eigen/Core>

#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

/**
 * @brief Khatri-Rao product of one factor per direction: their Kronecker
 *        product taken column by column
 *
 * The factors have the same number of columns, and column q of the product
 * is the Kronecker product of their columns q,
 *
 *     P[r_0 + a_0 (r_1 + a_1 r_2), q] = F_2[r_2, q] F_1[r_1, q] F_0[r_0, q]
 *
 * with a_k rows in factor k, and its rows numbered with direction 0
 * fastest, as those of kronecker_product(). It tabulates functions that are
 * products of one function per direction at points that form no grid, such
 * as the closest points on a boundary of the points of a face
 *
 * @tparam d Number of factors, from 1 to 3
 *
 * @param factors Factor of each direction, of size (a_k,n)
 * @param product Khatri-Rao product, of size (a_0 ... a_{d-1},n), resized
 *        when needed
 *
 * @pre The factors have the same number of columns
 * @pre Factors 0 to d - 2 have at most 2 (BSpline::max_degree + 1) rows: the
 *      functions of two elements along a direction
 * @pre @p product shares no storage with the factors
 */
template<int d> requires(d >= 1 && d <= 3)
void khatri_rao_product(const FactorViews<d>& factors,
                        Eigen::MatrixXd& product);

} // namespace iguanax

#endif // IGUANAX_TENSOR_KHATRI_RAO_PRODUCT_HPP

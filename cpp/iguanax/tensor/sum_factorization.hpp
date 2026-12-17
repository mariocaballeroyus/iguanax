/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_TENSOR_SUM_FACTORIZATION_HPP
#define IGUANAX_TENSOR_SUM_FACTORIZATION_HPP

#include <Eigen/Core>

#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

/**
 * @brief Sum factorization: applies the Kronecker product of one factor per
 *        direction to a vector, without forming it
 *
 * The result is y = (F_{d-1} x ... x F_0) x. Its sum over all the points is
 * factorized into one sum per direction, each computed once:
 *
 *     y[r_0, r_1, r_2] = sum_{q_2} F_2[r_2, q_2] sum_{q_1} F_1[r_1, q_1]
 *                        sum_{q_0} F_0[r_0, q_0] x[q_0, q_1, q_2]
 *
 * The entries of x and of y are numbered with direction 0 fastest, as the
 * columns and the rows of kronecker_product()
 *
 * @tparam d Number of factors, from 1 to 3
 *
 * @param factors Factor of each direction, of size (a_k,n_k)
 * @param vector Vector x, of n_0 ... n_{d-1} entries
 * @param workspace Scratch memory, enlarged when needed
 * @param result Vector y, of a_0 ... a_{d-1} entries, resized when needed
 *
 * @pre @p vector has n_0 ... n_{d-1} entries
 * @pre @p workspace and @p result share no storage with the other arguments
 */
template<int d> requires(d >= 1 && d <= 3)
void sum_factorization(const FactorViews<d>& factors,
                       const Eigen::Ref<const Eigen::VectorXd>& vector,
                       Eigen::VectorXd& workspace,
                       Eigen::VectorXd& result);

} // namespace iguanax

#endif // IGUANAX_TENSOR_SUM_FACTORIZATION_HPP

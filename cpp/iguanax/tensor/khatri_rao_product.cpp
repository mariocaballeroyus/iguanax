/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/tensor/khatri_rao_product.hpp"

#include <array>
#include <cassert>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"

namespace iguanax
{

namespace
{

// Largest number of rows of factors 0 to d - 2, whose columns go on the stack:
// the functions of the face between two elements along its normal, which are
// at most twice those of an element. It is tied to the B-spline degree so
// that raising it cannot overflow the stack
constexpr int max_functions = 2 * (BSpline::max_degree + 1);

} // namespace

template<int d> requires(d >= 1 && d <= 3)
void khatri_rao_product(const FactorViews<d>& factors, Eigen::MatrixXd& product)
{
    if constexpr (d == 1) {
        // P = F_0
        product = factors[0];
    }
    else if constexpr (d == 2) {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];

        const Eigen::Index a_0 = factor_0.rows(), a_1 = factor_1.rows();
        const Eigen::Index n = factor_0.cols();

        assert(factor_1.cols() == n);

        product.resize(a_0 * a_1, n);

        // Loop over the points q
        for (Eigen::Index q = 0; q < n; ++q) {
            const double* const column_0 = factor_0.col(q).data();
            double* const product_column = product.col(q).data();

            // Loop over the rows r_1 of factor 1
            for (Eigen::Index r_1 = 0; r_1 < a_1; ++r_1) {
                const double value_1 = factor_1(r_1, q);

                // Loop over the rows r_0 of factor 0
                for (Eigen::Index r_0 = 0; r_0 < a_0; ++r_0) {
                    // P[r_0 + a_0 r_1, q] = F_1[r_1, q] F_0[r_0, q]
                    product_column[r_0 + a_0 * r_1] = value_1 * column_0[r_0];
                }
            }
        }
    }
    else {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_2 = factors[2];

        const Eigen::Index a_0 = factor_0.rows(), a_1 = factor_1.rows();
        const Eigen::Index a_2 = factor_2.rows(), n = factor_0.cols();
        const Eigen::Index a_01 = a_0 * a_1;

        assert(factor_1.cols() == n && factor_2.cols() == n);
        assert(a_0 <= max_functions && a_1 <= max_functions);

        product.resize(a_01 * a_2, n);

        // Column q of L, the product of the first two factors
        std::array<double, max_functions * max_functions> column;

        // Loop over the points q
        for (Eigen::Index q = 0; q < n; ++q) {
            const double* const column_0 = factor_0.col(q).data();
            double* const product_column = product.col(q).data();

            // Loop over the rows r_1 of factor 1
            for (Eigen::Index r_1 = 0; r_1 < a_1; ++r_1) {
                const double value_1 = factor_1(r_1, q);

                // Loop over the rows r_0 of factor 0
                for (Eigen::Index r_0 = 0; r_0 < a_0; ++r_0) {
                    // L[r_0 + a_0 r_1, q] = F_1[r_1, q] F_0[r_0, q]
                    column[r_0 + a_0 * r_1] = value_1 * column_0[r_0];
                }
            }

            // Loop over the rows r_2 of factor 2
            for (Eigen::Index r_2 = 0; r_2 < a_2; ++r_2) {
                const double value_2 = factor_2(r_2, q);

                // Loop over the rows r of L
                for (Eigen::Index r = 0; r < a_01; ++r) {
                    // P[r + a_0 a_1 r_2, q] = F_2[r_2, q] L[r, q]
                    product_column[r + a_01 * r_2] = value_2 * column[r];
                }
            }
        }
    }
}

template void khatri_rao_product<1>(const FactorViews<1>&, Eigen::MatrixXd&);
template void khatri_rao_product<2>(const FactorViews<2>&, Eigen::MatrixXd&);
template void khatri_rao_product<3>(const FactorViews<3>&, Eigen::MatrixXd&);

} // namespace iguanax

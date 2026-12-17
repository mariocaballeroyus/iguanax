/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/tensor/sum_factorization.hpp"

#include <cassert>

#include <Eigen/Core>

namespace iguanax
{

namespace
{

// y = (F_1 x F_0) x with both factors of size (a,n) known at compile time, so
// that every sum has a fixed length and T goes on the stack
template<int a, int n>
void two_factors(const FactorViews<2>& factors,
                 const Eigen::Ref<const Eigen::VectorXd>& vector,
                 Eigen::VectorXd& result)
{
    // A factor may be a block of a larger matrix, so the distance between
    // its columns stays a run-time value
    using Stride = Eigen::OuterStride<>;
    using Factor = Eigen::Map<const Eigen::Matrix<double, a, n>, 0, Stride>;

    const Factor factor_0(factors[0].data(), Stride(factors[0].outerStride()));
    const Factor factor_1(factors[1].data(), Stride(factors[1].outerStride()));

    result.resize(a * a);

    // Direction 0: T[r_0, q_1] = sum_{q_0} F_0[r_0, q_0] x[q_0, q_1]
    Eigen::Matrix<double, a, n> t;
    t.noalias() =
        factor_0 * Eigen::Map<const Eigen::Matrix<double, n, n>>(vector.data());

    // Direction 1: y[r_0, r_1] = sum_{q_1} T[r_0, q_1] F_1[r_1, q_1]
    Eigen::Map<Eigen::Matrix<double, a, a>>(result.data()).noalias() =
        t * factor_1.transpose();
}

// y = (F_2 x F_1 x F_0) x with the three factors of size (a,n) known at
// compile time, so that every sum has a fixed length and T_1 and T_2 go on
// the stack
template<int a, int n>
void three_factors(const FactorViews<3>& factors,
                   const Eigen::Ref<const Eigen::VectorXd>& vector,
                   Eigen::VectorXd& result)
{
    using Stride = Eigen::OuterStride<>;
    using Factor = Eigen::Map<const Eigen::Matrix<double, a, n>, 0, Stride>;

    const Factor factor_0(factors[0].data(), Stride(factors[0].outerStride()));
    const Factor factor_1(factors[1].data(), Stride(factors[1].outerStride()));
    const Factor factor_2(factors[2].data(), Stride(factors[2].outerStride()));

    result.resize(a * a * a);

    // Direction 0:
    //     T_1[r_0, q_1, q_2] = sum_{q_0} F_0[r_0, q_0] x[q_0, q_1, q_2]
    Eigen::Matrix<double, a, n * n> t_1;
    t_1.noalias() =
        factor_0
        * Eigen::Map<const Eigen::Matrix<double, n, n * n>>(vector.data());

    // Direction 1, for each point q_2 of direction 2:
    //     T_2[r_0, r_1, q_2] = sum_{q_1} T_1[r_0, q_1, q_2] F_1[r_1, q_1]
    Eigen::Matrix<double, a * a, n> t_2;

    for (int q_2 = 0; q_2 < n; ++q_2) {
        Eigen::Map<Eigen::Matrix<double, a, a>>(t_2.col(q_2).data()).noalias() =
            t_1.template middleCols<n>(n * q_2) * factor_1.transpose();
    }

    // Direction 2:
    //     y[r_0, r_1, r_2] = sum_{q_2} T_2[r_0, r_1, q_2] F_2[r_2, q_2]
    Eigen::Map<Eigen::Matrix<double, a * a, a>>(result.data()).noalias() =
        t_2 * factor_2.transpose();
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
void sum_factorization(const FactorViews<d>& factors,
                       const Eigen::Ref<const Eigen::VectorXd>& vector,
                       Eigen::VectorXd& workspace,
                       Eigen::VectorXd& result)
{
    // Arrays of several indices as matrices, the first indices along the rows
    using Matrix = Eigen::Map<Eigen::MatrixXd>;
    using ConstMatrix = Eigen::Map<const Eigen::MatrixXd>;

    if constexpr (d == 1) {
        // y = F_0 x
        assert(vector.size() == factors[0].cols());

        result.noalias() = factors[0] * vector;
    }
    else if constexpr (d == 2) {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];

        const Eigen::Index a_0 = factor_0.rows(), n_0 = factor_0.cols();
        const Eigen::Index a_1 = factor_1.rows(), n_1 = factor_1.cols();

        assert(vector.size() == n_0 * n_1);

        // Square factors of one size, from 2 to 5 rows, as given by equal
        // degrees with p + 1 points: every size is fixed at compile time
        if (n_0 == a_0 && a_1 == a_0 && n_1 == a_0) {
            switch (a_0) {
            case 2:
                return two_factors<2, 2>(factors, vector, result);
            case 3:
                return two_factors<3, 3>(factors, vector, result);
            case 4:
                return two_factors<4, 4>(factors, vector, result);
            case 5:
                return two_factors<5, 5>(factors, vector, result);
            }
        }

        // Any other sizes
        if (workspace.size() < a_0 * n_1) {
            workspace.resize(a_0 * n_1);
        }

        result.resize(a_0 * a_1);

        // Direction 0: T[r_0, q_1] = sum_{q_0} F_0[r_0, q_0] x[q_0, q_1]
        Matrix t(workspace.data(), a_0, n_1);
        t.noalias() = factor_0 * ConstMatrix(vector.data(), n_0, n_1);

        // Direction 1: y[r_0, r_1] = sum_{q_1} T[r_0, q_1] F_1[r_1, q_1]
        Matrix(result.data(), a_0, a_1).noalias() = t * factor_1.transpose();
    }
    else {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_2 = factors[2];

        const Eigen::Index a_0 = factor_0.rows(), n_0 = factor_0.cols();
        const Eigen::Index a_1 = factor_1.rows(), n_1 = factor_1.cols();
        const Eigen::Index a_2 = factor_2.rows(), n_2 = factor_2.cols();
        const Eigen::Index a_01 = a_0 * a_1, n_12 = n_1 * n_2;

        assert(vector.size() == n_0 * n_12);

        // Square factors of one size, from 2 to 5 rows, as given by equal
        // degrees with p + 1 points: every size is fixed at compile time
        if (n_0 == a_0 && a_1 == a_0 && n_1 == a_0 && a_2 == a_0
            && n_2 == a_0) {
            switch (a_0) {
            case 2:
                return three_factors<2, 2>(factors, vector, result);
            case 3:
                return three_factors<3, 3>(factors, vector, result);
            case 4:
                return three_factors<4, 4>(factors, vector, result);
            case 5:
                return three_factors<5, 5>(factors, vector, result);
            }
        }

        // Any other sizes: T_1 of a_0 n_1 n_2 entries, followed by T_2 of
        // a_0 a_1 n_2 entries
        const Eigen::Index size_1 = a_0 * n_12, size_2 = a_01 * n_2;

        if (workspace.size() < size_1 + size_2) {
            workspace.resize(size_1 + size_2);
        }

        result.resize(a_01 * a_2);

        double* const t_1 = workspace.data();
        double* const t_2 = t_1 + size_1;

        // Direction 0:
        //     T_1[r_0, q_1, q_2] = sum_{q_0} F_0[r_0, q_0] x[q_0, q_1, q_2]
        Matrix(t_1, a_0, n_12).noalias() =
            factor_0 * ConstMatrix(vector.data(), n_0, n_12);

        // Direction 1, for each point q_2 of direction 2:
        //     T_2[r_0, r_1, q_2] = sum_{q_1} T_1[r_0, q_1, q_2] F_1[r_1, q_1]
        for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
            Matrix(t_2 + a_01 * q_2, a_0, a_1).noalias() =
                ConstMatrix(t_1 + a_0 * n_1 * q_2, a_0, n_1)
                * factor_1.transpose();
        }

        // Direction 2:
        //     y[r_0, r_1, r_2] = sum_{q_2} T_2[r_0, r_1, q_2] F_2[r_2, q_2]
        Matrix(result.data(), a_01, a_2).noalias() =
            ConstMatrix(t_2, a_01, n_2) * factor_2.transpose();
    }
}

template void sum_factorization<1>(const FactorViews<1>&,
                                   const Eigen::Ref<const Eigen::VectorXd>&,
                                   Eigen::VectorXd&,
                                   Eigen::VectorXd&);
template void sum_factorization<2>(const FactorViews<2>&,
                                   const Eigen::Ref<const Eigen::VectorXd>&,
                                   Eigen::VectorXd&,
                                   Eigen::VectorXd&);
template void sum_factorization<3>(const FactorViews<3>&,
                                   const Eigen::Ref<const Eigen::VectorXd>&,
                                   Eigen::VectorXd&,
                                   Eigen::VectorXd&);

} // namespace iguanax

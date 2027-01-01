/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/tensor/kronecker_product.hpp"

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

// What a product does with its matrix: it writes the product there, or it
// adds the product to what the matrix holds
enum class Mode
{
    write,
    add
};

// P = F_1 x F_0, or P += F_1 x F_0, with the number of rows a_0 of F_0 known
// at compile time, so that each block of a column of P is one operation of a
// fixed length, faster than a loop whose length is known at run time. P has
// its size already
template<int a_0, Mode mode>
void two_factors(const FactorViews<2>& factors, Eigen::MatrixXd& product)
{
    // Entries of a block that are added at once: all but the last one where
    // their number is odd. With vector instructions on four entries, those
    // of AVX, the compiler masks the last entry of an addition of odd
    // length, which is slow, so that entry is added apart
    constexpr int num_at_once = a_0 - a_0 % 2;

    using Column = Eigen::Matrix<double, a_0, 1>;
    using AtOnce = Eigen::Matrix<double, num_at_once, 1>;

    const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
    const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];

    const Eigen::Index n_0 = factor_0.cols();
    const Eigen::Index a_1 = factor_1.rows(), n_1 = factor_1.cols();

    // Loop over the points q_0 of direction 0
    for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
        const Eigen::Map<const Column> column(factor_0.col(q_0).data());

        // Loop over the points q_1 of direction 1
        for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
            const Eigen::Index q = q_0 + n_0 * q_1;
            double* const product_column = product.col(q).data();

            // Loop over the rows r_1 of factor 1
            for (Eigen::Index r_1 = 0; r_1 < a_1; ++r_1) {
                // P[r_0 + a_0 r_1, q] = F_1[r_1, q_1] F_0[r_0, q_0], every r_0,
                // written or added
                if constexpr (mode == Mode::write) {
                    Eigen::Map<Column>(product_column + a_0 * r_1) =
                        factor_1(r_1, q_1) * column;
                }
                else {
                    const double value_1 = factor_1(r_1, q_1);
                    double* const block = product_column + a_0 * r_1;

                    Eigen::Map<AtOnce>(block) +=
                        value_1 * column.template head<num_at_once>();

                    if constexpr (num_at_once < a_0) {
                        block[num_at_once] += value_1 * column[num_at_once];
                    }
                }
            }
        }
    }
}

// P = F_2 x (F_1 x F_0) = F_2 x L, or P += F_2 x L, with the numbers of rows
// a_0 of F_0 and a_1 of F_1 known at compile time, so that each block of a
// column of L and of P is one operation of a fixed length. P has its size
// already
template<int a_0, int a_1, Mode mode>
void three_factors(const FactorViews<3>& factors, Eigen::MatrixXd& product)
{
    constexpr int a_01 = a_0 * a_1;

    // Entries of a block that are added at once: all but the last one where
    // their number is odd, which is added apart, as with two factors
    constexpr int num_at_once = a_01 - a_01 % 2;

    using Column_0 = Eigen::Matrix<double, a_0, 1>;
    using Column = Eigen::Matrix<double, a_01, 1>;
    using AtOnce = Eigen::Matrix<double, num_at_once, 1>;

    const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
    const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];
    const Eigen::Ref<const Eigen::MatrixXd>& factor_2 = factors[2];

    const Eigen::Index n_0 = factor_0.cols(), n_1 = factor_1.cols();
    const Eigen::Index a_2 = factor_2.rows(), n_2 = factor_2.cols();

    // Column q' = q_0 + n_0 q_1 of L
    Column column;

    // Loop over the points q_1 of direction 1
    for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
        // Loop over the points q_0 of direction 0
        for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
            const Eigen::Map<const Column_0> column_0(factor_0.col(q_0).data());

            // Loop over the rows r_1 of factor 1
            for (int r_1 = 0; r_1 < a_1; ++r_1) {
                // L[r_0 + a_0 r_1, q'] = F_1[r_1, q_1] F_0[r_0, q_0], every r_0
                column.template segment<a_0>(a_0 * r_1) =
                    factor_1(r_1, q_1) * column_0;
            }

            // Loop over the points q_2 of direction 2
            for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
                const Eigen::Index q = q_0 + n_0 * (q_1 + n_1 * q_2);
                double* const product_column = product.col(q).data();

                // Loop over the rows r_2 of factor 2
                for (Eigen::Index r_2 = 0; r_2 < a_2; ++r_2) {
                    // P[r + a_0 a_1 r_2, q] = F_2[r_2, q_2] L[r, q'], every r,
                    // written or added
                    if constexpr (mode == Mode::write) {
                        Eigen::Map<Column>(product_column + a_01 * r_2) =
                            factor_2(r_2, q_2) * column;
                    }
                    else {
                        const double value_2 = factor_2(r_2, q_2);
                        double* const block = product_column + a_01 * r_2;

                        Eigen::Map<AtOnce>(block) +=
                            value_2 * column.template head<num_at_once>();

                        if constexpr (num_at_once < a_01) {
                            block[num_at_once] += value_2 * column[num_at_once];
                        }
                    }
                }
            }
        }
    }
}

// P = F_{d-1} x ... x F_0, or P += F_{d-1} x ... x F_0: the two functions of
// the header, which differ in what they do with the matrix alone
template<int d, Mode mode>
void product_of(const FactorViews<d>& factors, Eigen::MatrixXd& product)
{
    if constexpr (d == 1) {
        // P = F_0, or P += F_0
        if constexpr (mode == Mode::write) {
            product = factors[0];
        }
        else {
            assert(product.rows() == factors[0].rows()
                   && product.cols() == factors[0].cols());

            product += factors[0];
        }
    }
    else if constexpr (d == 2) {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];

        const Eigen::Index a_0 = factor_0.rows(), n_0 = factor_0.cols();
        const Eigen::Index a_1 = factor_1.rows(), n_1 = factor_1.cols();

        // A product that is written gives the matrix its size, and one that
        // is added finds the matrix with it
        if constexpr (mode == Mode::write) {
            product.resize(a_0 * a_1, n_0 * n_1);
        }
        else {
            assert(product.rows() == a_0 * a_1 && product.cols() == n_0 * n_1);
        }

        // From 2 to 5 rows of F_0, the number of rows is fixed at compile time
        switch (a_0) {
        case 2:
            return two_factors<2, mode>(factors, product);
        case 3:
            return two_factors<3, mode>(factors, product);
        case 4:
            return two_factors<4, mode>(factors, product);
        case 5:
            return two_factors<5, mode>(factors, product);
        }

        // P = F_1 x F_0, or P += F_1 x F_0, for any other number of rows
        assert(a_0 <= max_functions);
        std::array<double, max_functions> column;

        // Loop over the points q_0 of direction 0
        for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
            // Loop over the rows r_0 of factor 0
            for (Eigen::Index r_0 = 0; r_0 < a_0; ++r_0) {
                column[r_0] = factor_0(r_0, q_0);
            }

            // Loop over the points q_1 of direction 1
            for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
                const Eigen::Index q = q_0 + n_0 * q_1;
                double* const product_column = product.col(q).data();

                // Loop over the rows r_1 of factor 1
                for (Eigen::Index r_1 = 0; r_1 < a_1; ++r_1) {
                    const double value_1 = factor_1(r_1, q_1);

                    // Loop over the rows r_0 of factor 0
                    for (Eigen::Index r_0 = 0; r_0 < a_0; ++r_0) {
                        // P[r_0 + a_0 r_1, q] = F_1[r_1, q_1] F_0[r_0, q_0],
                        // written or added
                        if constexpr (mode == Mode::write) {
                            product_column[r_0 + a_0 * r_1] =
                                value_1 * column[r_0];
                        }
                        else {
                            product_column[r_0 + a_0 * r_1] +=
                                value_1 * column[r_0];
                        }
                    }
                }
            }
        }
    }
    else {
        const Eigen::Ref<const Eigen::MatrixXd>& factor_0 = factors[0];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_1 = factors[1];
        const Eigen::Ref<const Eigen::MatrixXd>& factor_2 = factors[2];

        const Eigen::Index a_0 = factor_0.rows(), n_0 = factor_0.cols();
        const Eigen::Index a_1 = factor_1.rows(), n_1 = factor_1.cols();
        const Eigen::Index a_2 = factor_2.rows(), n_2 = factor_2.cols();
        const Eigen::Index a_01 = a_0 * a_1;

        // A product that is written gives the matrix its size, and one that
        // is added finds the matrix with it
        if constexpr (mode == Mode::write) {
            product.resize(a_01 * a_2, n_0 * n_1 * n_2);
        }
        else {
            assert(product.rows() == a_01 * a_2
                   && product.cols() == n_0 * n_1 * n_2);
        }

        // From 2 to 5 rows of F_0 and of F_1, the numbers of rows are fixed at
        // compile time
        switch (a_0) {
        case 2:
            switch (a_1) {
            case 2:
                return three_factors<2, 2, mode>(factors, product);
            case 3:
                return three_factors<2, 3, mode>(factors, product);
            case 4:
                return three_factors<2, 4, mode>(factors, product);
            case 5:
                return three_factors<2, 5, mode>(factors, product);
            }
            break;
        case 3:
            switch (a_1) {
            case 2:
                return three_factors<3, 2, mode>(factors, product);
            case 3:
                return three_factors<3, 3, mode>(factors, product);
            case 4:
                return three_factors<3, 4, mode>(factors, product);
            case 5:
                return three_factors<3, 5, mode>(factors, product);
            }
            break;
        case 4:
            switch (a_1) {
            case 2:
                return three_factors<4, 2, mode>(factors, product);
            case 3:
                return three_factors<4, 3, mode>(factors, product);
            case 4:
                return three_factors<4, 4, mode>(factors, product);
            case 5:
                return three_factors<4, 5, mode>(factors, product);
            }
            break;
        case 5:
            switch (a_1) {
            case 2:
                return three_factors<5, 2, mode>(factors, product);
            case 3:
                return three_factors<5, 3, mode>(factors, product);
            case 4:
                return three_factors<5, 4, mode>(factors, product);
            case 5:
                return three_factors<5, 5, mode>(factors, product);
            }
            break;
        }

        // P = F_2 x (F_1 x F_0) = F_2 x L, or P += F_2 x L, for any other
        // numbers of rows
        assert(a_0 <= max_functions && a_1 <= max_functions);

        // Column q' = q_0 + n_0 q_1 of L
        std::array<double, max_functions * max_functions> column;

        // Loop over the points q_1 of direction 1
        for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
            // Loop over the points q_0 of direction 0
            for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                // Loop over the rows r_1 of factor 1
                for (Eigen::Index r_1 = 0; r_1 < a_1; ++r_1) {
                    const double value_1 = factor_1(r_1, q_1);

                    // Loop over the rows r_0 of factor 0
                    for (Eigen::Index r_0 = 0; r_0 < a_0; ++r_0) {
                        // L[r_0 + a_0 r_1, q'] = F_1[r_1, q_1] F_0[r_0, q_0]
                        column[r_0 + a_0 * r_1] = value_1 * factor_0(r_0, q_0);
                    }
                }

                // Loop over the points q_2 of direction 2
                for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
                    const Eigen::Index q = q_0 + n_0 * (q_1 + n_1 * q_2);
                    double* const product_column = product.col(q).data();

                    // Loop over the rows r_2 of factor 2
                    for (Eigen::Index r_2 = 0; r_2 < a_2; ++r_2) {
                        const double value_2 = factor_2(r_2, q_2);

                        // Loop over the rows r of L
                        for (Eigen::Index r = 0; r < a_01; ++r) {
                            // P[r + a_0 a_1 r_2, q] = F_2[r_2, q_2] L[r, q'],
                            // written or added
                            if constexpr (mode == Mode::write) {
                                product_column[r + a_01 * r_2] =
                                    value_2 * column[r];
                            }
                            else {
                                product_column[r + a_01 * r_2] +=
                                    value_2 * column[r];
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
void kronecker_product(const FactorViews<d>& factors, Eigen::MatrixXd& product)
{
    product_of<d, Mode::write>(factors, product);
}

template<int d> requires(d >= 1 && d <= 3)
void add_kronecker_product(const FactorViews<d>& factors,
                           Eigen::MatrixXd& matrix)
{
    product_of<d, Mode::add>(factors, matrix);
}

template void kronecker_product<1>(const FactorViews<1>&, Eigen::MatrixXd&);
template void kronecker_product<2>(const FactorViews<2>&, Eigen::MatrixXd&);
template void kronecker_product<3>(const FactorViews<3>&, Eigen::MatrixXd&);

template void add_kronecker_product<1>(const FactorViews<1>&, Eigen::MatrixXd&);
template void add_kronecker_product<2>(const FactorViews<2>&, Eigen::MatrixXd&);
template void add_kronecker_product<3>(const FactorViews<3>&, Eigen::MatrixXd&);

} // namespace iguanax

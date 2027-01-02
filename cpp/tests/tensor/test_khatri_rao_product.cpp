/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/tensor/khatri_rao_product.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <unsupported/Eigen/KroneckerProduct>

using iguanax::BSpline;
using iguanax::khatri_rao_product;
using iguanax::kronecker_product;

namespace
{

/// @brief Whether a product of two factors is, column by column and to the
///        last bit, the Kronecker product of Eigen of the columns of the
///        factors
bool is_columnwise(const Eigen::MatrixXd& product,
                   const Eigen::Ref<const Eigen::MatrixXd>& factor_0,
                   const Eigen::Ref<const Eigen::MatrixXd>& factor_1)
{
    if (product.rows() != factor_0.rows() * factor_1.rows()
        || product.cols() != factor_0.cols()) {
        return false;
    }

    // Loop over the columns q
    for (Eigen::Index q = 0; q < product.cols(); ++q) {
        const Eigen::MatrixXd expected =
            Eigen::kroneckerProduct(factor_1.col(q), factor_0.col(q));

        if (product.col(q) != expected) {
            return false;
        }
    }

    return true;
}

/// @brief The same for a product of three factors
bool is_columnwise(const Eigen::MatrixXd& product,
                   const Eigen::Ref<const Eigen::MatrixXd>& factor_0,
                   const Eigen::Ref<const Eigen::MatrixXd>& factor_1,
                   const Eigen::Ref<const Eigen::MatrixXd>& factor_2)
{
    if (product.rows() != factor_0.rows() * factor_1.rows() * factor_2.rows()
        || product.cols() != factor_0.cols()) {
        return false;
    }

    // Loop over the columns q
    for (Eigen::Index q = 0; q < product.cols(); ++q) {
        const Eigen::MatrixXd expected = Eigen::kroneckerProduct(
            factor_2.col(q),
            Eigen::kroneckerProduct(factor_1.col(q), factor_0.col(q)).eval());

        if (product.col(q) != expected) {
            return false;
        }
    }

    return true;
}

} // namespace

TEST_CASE("A Khatri-Rao product has the product of the rows of its factors "
          "and their columns",
          "[khatri_rao_product]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Ones(2, 5);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Ones(4, 5);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Ones(3, 5);

    Eigen::MatrixXd product;

    khatri_rao_product<1>({factor_0}, product);
    REQUIRE(product.rows() == 2);
    REQUIRE(product.cols() == 5);

    khatri_rao_product<2>({factor_0, factor_1}, product);
    REQUIRE(product.rows() == 2 * 4);
    REQUIRE(product.cols() == 5);

    khatri_rao_product<3>({factor_0, factor_1, factor_2}, product);
    REQUIRE(product.rows() == 2 * 4 * 3);
    REQUIRE(product.cols() == 5);

    // Without columns
    const Eigen::MatrixXd none_0 = Eigen::MatrixXd::Ones(2, 0);
    const Eigen::MatrixXd none_1 = Eigen::MatrixXd::Ones(4, 0);
    const Eigen::MatrixXd none_2 = Eigen::MatrixXd::Ones(3, 0);

    khatri_rao_product<3>({none_0, none_1, none_2}, product);
    REQUIRE(product.rows() == 2 * 4 * 3);
    REQUIRE(product.cols() == 0);
}

TEST_CASE("A Khatri-Rao product of one factor copies it",
          "[khatri_rao_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2, 3},
        {4, 5, 6},
    };

    Eigen::MatrixXd product;
    khatri_rao_product<1>({factor_0}, product);

    REQUIRE(product == factor_0);
}

TEST_CASE("A Khatri-Rao product of two factors", "[khatri_rao_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2},
        {3, 4},
    };
    const Eigen::MatrixXd factor_1{
        {1, 10},
        {100, 1000},
    };

    // Column q of P is column q of F_0 scaled by each entry of column q of
    // F_1
    const Eigen::MatrixXd expected{
        {1, 20},
        {3, 40},
        {100, 2000},
        {300, 4000},
    };

    Eigen::MatrixXd product;
    khatri_rao_product<2>({factor_0, factor_1}, product);

    REQUIRE(product.rows() == 4);
    REQUIRE(product.cols() == 2);
    REQUIRE(product == expected);
}

TEST_CASE("A Khatri-Rao product is the Kronecker product of Eigen column by "
          "column, for every number of rows",
          "[khatri_rao_product]")
{
    // Every factor is a block of a larger matrix, with its own number of
    // rows and the columns of the others
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(9, 12);

    Eigen::MatrixXd product;

    // Loop over the numbers of rows a_0 of factor 0
    for (int a_0 = 1; a_0 <= 6; ++a_0) {
        // Loop over the numbers of rows a_1 of factor 1
        for (int a_1 = 1; a_1 <= 6; ++a_1) {
            const auto factor_0 = larger.block(1, 0, a_0, 4);
            const auto factor_1 = larger.block(0, 3, a_1, 4);
            const auto factor_2 = larger.block(2, 7, 5, 4);

            CAPTURE(a_0, a_1);

            khatri_rao_product<2>({factor_0, factor_1}, product);
            REQUIRE(is_columnwise(product, factor_0, factor_1));

            khatri_rao_product<3>({factor_0, factor_1, factor_2}, product);
            REQUIRE(is_columnwise(product, factor_0, factor_1, factor_2));
        }
    }
}

TEST_CASE("A Khatri-Rao product of factors of one column is their Kronecker "
          "product",
          "[khatri_rao_product]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Random(3, 1);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Random(5, 1);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Random(2, 1);

    Eigen::MatrixXd product;
    Eigen::MatrixXd expected;

    khatri_rao_product<2>({factor_0, factor_1}, product);
    kronecker_product<2>({factor_0, factor_1}, expected);
    REQUIRE(product.rows() == expected.rows());
    REQUIRE(product.cols() == 1);
    REQUIRE(product == expected);

    khatri_rao_product<3>({factor_0, factor_1, factor_2}, product);
    kronecker_product<3>({factor_0, factor_1, factor_2}, expected);
    REQUIRE(product.rows() == expected.rows());
    REQUIRE(product.cols() == 1);
    REQUIRE(product == expected);
}

TEST_CASE("A Khatri-Rao product takes factors with the functions of two "
          "elements of the largest B-spline degree",
          "[khatri_rao_product]")
{
    // Along the normal to the face between two elements a factor has the
    // functions of both, up to twice those of one
    const int max_rows = 2 * (BSpline::max_degree + 1);

    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Random(max_rows, 3);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Random(max_rows, 3);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Random(2, 3);

    Eigen::MatrixXd product;

    khatri_rao_product<2>({factor_0, factor_1}, product);
    REQUIRE(is_columnwise(product, factor_0, factor_1));

    khatri_rao_product<3>({factor_0, factor_1, factor_2}, product);
    REQUIRE(is_columnwise(product, factor_0, factor_1, factor_2));
}

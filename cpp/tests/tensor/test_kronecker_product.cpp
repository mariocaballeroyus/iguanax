/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <array>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <unsupported/Eigen/KroneckerProduct>

using iguanax::add_kronecker_product;
using iguanax::BSpline;
using iguanax::kronecker_product;

namespace
{

/// @brief Round-off allowed in an entry of a matrix to which a product was
///        added, both with entries of size one at most. Where the compiler
///        joins a product and its addition into one operation, the entry
///        differs in its last bit from the two taken one after the other
constexpr double round_off = 1e-14;

} // namespace

TEST_CASE("A Kronecker product has the product of the sizes of its factors",
          "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Ones(2, 3);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Ones(4, 2);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Ones(3, 5);
    const Eigen::MatrixXd no_points = Eigen::MatrixXd::Ones(3, 0);

    Eigen::MatrixXd product;

    kronecker_product<1>({factor_0}, product);
    REQUIRE(product.rows() == 2);
    REQUIRE(product.cols() == 3);

    kronecker_product<2>({factor_0, factor_1}, product);
    REQUIRE(product.rows() == 2 * 4);
    REQUIRE(product.cols() == 3 * 2);

    kronecker_product<3>({factor_0, factor_1, factor_2}, product);
    REQUIRE(product.rows() == 2 * 4 * 3);
    REQUIRE(product.cols() == 3 * 2 * 5);

    kronecker_product<3>({factor_0, factor_1, no_points}, product);
    REQUIRE(product.rows() == 2 * 4 * 3);
    REQUIRE(product.cols() == 0);
}

TEST_CASE("A Kronecker product of one factor copies it", "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2},
        {3, 4},
    };

    Eigen::MatrixXd product;
    kronecker_product<1>({factor_0}, product);

    REQUIRE(product.rows() == 2);
    REQUIRE(product.cols() == 2);
    REQUIRE(product == factor_0);
}

TEST_CASE("A Kronecker product of two factors", "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2},
        {3, 4},
    };
    const Eigen::MatrixXd factor_1{
        {1, 10},
        {100, 1000},
    };

    // P = F_1 x F_0, a copy of F_0 scaled by each entry of F_1
    const Eigen::MatrixXd expected{
        {1, 2, 10, 20},
        {3, 4, 30, 40},
        {100, 200, 1000, 2000},
        {300, 400, 3000, 4000},
    };

    Eigen::MatrixXd product;
    kronecker_product<2>({factor_0, factor_1}, product);

    REQUIRE(product.rows() == 4);
    REQUIRE(product.cols() == 4);
    REQUIRE(product == expected);
}

TEST_CASE("A Kronecker product of three factors", "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0{{1, 2}};
    const Eigen::MatrixXd factor_1{
        {1},
        {-1},
    };
    const Eigen::MatrixXd factor_2{
        {1, 10},
        {100, 1000},
    };

    // P[r_1 + 2 r_2, q_0 + 2 q_2] = F_0[0, q_0] F_1[r_1, 0] F_2[r_2, q_2]
    const Eigen::MatrixXd expected{
        {1, 2, 10, 20},
        {-1, -2, -10, -20},
        {100, 200, 1000, 2000},
        {-100, -200, -1000, -2000},
    };

    Eigen::MatrixXd product;
    kronecker_product<3>({factor_0, factor_1, factor_2}, product);

    REQUIRE(product.rows() == 4);
    REQUIRE(product.cols() == 4);
    REQUIRE(product == expected);
}

TEST_CASE("A Kronecker product matches the one of Eigen", "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Random(3, 4);
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(6, 7);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Random(4, 3);
    const auto factor_1 = larger.block(1, 2, 2, 5);

    Eigen::MatrixXd product;

    kronecker_product<2>({factor_0, factor_1}, product);
    const Eigen::MatrixXd expected_2 =
        Eigen::kroneckerProduct(factor_1, factor_0);
    REQUIRE(product.rows() == expected_2.rows());
    REQUIRE(product.cols() == expected_2.cols());
    REQUIRE(product == expected_2);

    kronecker_product<3>({factor_0, factor_1, factor_2}, product);
    const Eigen::MatrixXd expected_3 = Eigen::kroneckerProduct(
        factor_2, Eigen::kroneckerProduct(factor_1, factor_0).eval());
    REQUIRE(product.rows() == expected_3.rows());
    REQUIRE(product.cols() == expected_3.cols());
    REQUIRE(product == expected_3);
}

TEST_CASE("A Kronecker product matches the one of Eigen for every number of "
          "rows",
          "[kronecker_product]")
{
    // Every factor is a block of a larger matrix, with its own number of
    // columns
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(8, 9);
    const auto factor_2 = larger.block(2, 4, 3, 4);

    Eigen::MatrixXd product;

    // Loop over the numbers of rows a_0 of factor 0
    for (int a_0 = 1; a_0 <= 6; ++a_0) {
        // Loop over the numbers of rows a_1 of factor 1
        for (int a_1 = 1; a_1 <= 6; ++a_1) {
            const auto factor_0 = larger.block(1, 0, a_0, 3);
            const auto factor_1 = larger.block(0, 2, a_1, 2);

            CAPTURE(a_0, a_1);

            kronecker_product<2>({factor_0, factor_1}, product);
            const Eigen::MatrixXd expected_2 =
                Eigen::kroneckerProduct(factor_1, factor_0);
            REQUIRE(product.rows() == expected_2.rows());
            REQUIRE(product.cols() == expected_2.cols());
            REQUIRE(product == expected_2);

            kronecker_product<3>({factor_0, factor_1, factor_2}, product);
            const Eigen::MatrixXd expected_3 = Eigen::kroneckerProduct(
                factor_2, Eigen::kroneckerProduct(factor_1, factor_0).eval());
            REQUIRE(product.rows() == expected_3.rows());
            REQUIRE(product.cols() == expected_3.cols());
            REQUIRE(product == expected_3);
        }
    }
}

TEST_CASE("A Kronecker product takes factors of the largest B-spline degree",
          "[kronecker_product]")
{
    const int max_rows = BSpline::max_degree + 1;

    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Ones(max_rows, 2);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Ones(max_rows, 3);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Ones(2, 2);

    Eigen::MatrixXd product;
    kronecker_product<3>({factor_0, factor_1, factor_2}, product);

    REQUIRE(product.rows() == max_rows * max_rows * 2);
    REQUIRE(product.cols() == 2 * 3 * 2);
}

TEST_CASE("A Kronecker product takes factors with the functions of two "
          "elements of the largest B-spline degree",
          "[kronecker_product]")
{
    // Along the normal to the face between two elements a factor has the
    // functions of both, up to twice those of one
    const int max_rows = 2 * (BSpline::max_degree + 1);

    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Random(max_rows, 2);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Random(max_rows, 3);
    const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Random(2, 2);

    Eigen::MatrixXd product;

    kronecker_product<2>({factor_0, factor_1}, product);
    const Eigen::MatrixXd expected_2 =
        Eigen::kroneckerProduct(factor_1, factor_0);
    REQUIRE(product.rows() == expected_2.rows());
    REQUIRE(product.cols() == expected_2.cols());
    REQUIRE(product == expected_2);

    kronecker_product<3>({factor_0, factor_1, factor_2}, product);
    const Eigen::MatrixXd expected_3 = Eigen::kroneckerProduct(
        factor_2, Eigen::kroneckerProduct(factor_1, factor_0).eval());
    REQUIRE(product.rows() == expected_3.rows());
    REQUIRE(product.cols() == expected_3.cols());
    REQUIRE(product == expected_3);
}

TEST_CASE("A Kronecker product of one factor added to a matrix adds the factor",
          "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2},
        {3, 4},
    };
    const Eigen::MatrixXd expected{
        {11, 22},
        {33, 44},
    };

    Eigen::MatrixXd matrix{
        {10, 20},
        {30, 40},
    };
    add_kronecker_product<1>({factor_0}, matrix);

    REQUIRE(matrix.rows() == 2);
    REQUIRE(matrix.cols() == 2);
    REQUIRE(matrix == expected);
}

TEST_CASE("A Kronecker product of two factors added to a matrix",
          "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0{
        {1, 2},
        {3, 4},
    };
    const Eigen::MatrixXd factor_1{
        {1, 10},
        {100, 1000},
    };

    // P = F_1 x F_0, a copy of F_0 scaled by each entry of F_1, over the
    // half that the matrix holds in every entry
    const Eigen::MatrixXd expected{
        {1.5, 2.5, 10.5, 20.5},
        {3.5, 4.5, 30.5, 40.5},
        {100.5, 200.5, 1000.5, 2000.5},
        {300.5, 400.5, 3000.5, 4000.5},
    };

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Constant(4, 4, 0.5);
    add_kronecker_product<2>({factor_0, factor_1}, matrix);

    REQUIRE(matrix.rows() == 4);
    REQUIRE(matrix.cols() == 4);
    REQUIRE(matrix == expected);
}

TEST_CASE("A Kronecker product without columns adds nothing to a matrix "
          "without columns",
          "[kronecker_product]")
{
    const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Ones(2, 3);
    const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Ones(4, 2);
    const Eigen::MatrixXd no_points = Eigen::MatrixXd::Ones(3, 0);

    Eigen::MatrixXd matrix(2 * 4 * 3, 0);
    add_kronecker_product<3>({factor_0, factor_1, no_points}, matrix);

    REQUIRE(matrix.rows() == 2 * 4 * 3);
    REQUIRE(matrix.cols() == 0);
}

TEST_CASE("A Kronecker product added to a matrix adds the one of Eigen to what "
          "the matrix holds, for every number of rows",
          "[kronecker_product]")
{
    // Every factor is a block of a larger matrix, with its own number of
    // columns, and the matrix holds other entries before every addition.
    // The last factor has more rows than the first ones of a kernel
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(8, 9);
    const auto factor_2 = larger.block(2, 4, 5, 4);

    Eigen::MatrixXd matrix;

    // Loop over the numbers of rows a_0 of factor 0
    for (int a_0 = 1; a_0 <= 6; ++a_0) {
        const auto factor_0 = larger.block(1, 0, a_0, 3);

        // One factor: the factor itself, over what the matrix holds
        const Eigen::MatrixXd before_1 = Eigen::MatrixXd::Random(a_0, 3);

        CAPTURE(a_0);

        matrix = before_1;
        add_kronecker_product<1>({factor_0}, matrix);
        REQUIRE(matrix.rows() == a_0);
        REQUIRE(matrix.cols() == 3);
        REQUIRE(matrix == before_1 + factor_0);

        // Loop over the numbers of rows a_1 of factor 1
        for (int a_1 = 1; a_1 <= 6; ++a_1) {
            const auto factor_1 = larger.block(0, 2, a_1, 2);

            CAPTURE(a_1);

            const Eigen::MatrixXd product_2 =
                Eigen::kroneckerProduct(factor_1, factor_0);
            const Eigen::MatrixXd before_2 =
                Eigen::MatrixXd::Random(product_2.rows(), product_2.cols());

            matrix = before_2;
            add_kronecker_product<2>({factor_0, factor_1}, matrix);
            REQUIRE(matrix.rows() == product_2.rows());
            REQUIRE(matrix.cols() == product_2.cols());
            REQUIRE((matrix - (before_2 + product_2)).cwiseAbs().maxCoeff()
                    <= round_off);

            const Eigen::MatrixXd product_3 = Eigen::kroneckerProduct(
                factor_2, Eigen::kroneckerProduct(factor_1, factor_0).eval());
            const Eigen::MatrixXd before_3 =
                Eigen::MatrixXd::Random(product_3.rows(), product_3.cols());

            matrix = before_3;
            add_kronecker_product<3>({factor_0, factor_1, factor_2}, matrix);
            REQUIRE(matrix.rows() == product_3.rows());
            REQUIRE(matrix.cols() == product_3.cols());
            REQUIRE((matrix - (before_3 + product_3)).cwiseAbs().maxCoeff()
                    <= round_off);
        }
    }
}

TEST_CASE("A Kronecker product added to zeros is the product to the last bit",
          "[kronecker_product]")
{
    // Square factors, as those of the matrix of an element, and a last one
    // of another size, with more rows than the first ones of a kernel
    const Eigen::MatrixXd larger = Eigen::MatrixXd::Random(8, 9);
    const auto factor_2 = larger.block(2, 4, 5, 4);

    Eigen::MatrixXd matrix;
    Eigen::MatrixXd product;

    // Loop over the numbers of rows a_0 of factor 0
    for (int a_0 = 1; a_0 <= 6; ++a_0) {
        // Loop over the numbers of rows a_1 of factor 1
        for (int a_1 = 1; a_1 <= 6; ++a_1) {
            const auto factor_0 = larger.block(1, 0, a_0, a_0);
            const auto factor_1 = larger.block(0, 2, a_1, a_1);

            CAPTURE(a_0, a_1);

            kronecker_product<2>({factor_0, factor_1}, product);
            matrix.setZero(product.rows(), product.cols());
            add_kronecker_product<2>({factor_0, factor_1}, matrix);
            REQUIRE(matrix == product);

            kronecker_product<3>({factor_0, factor_1, factor_2}, product);
            matrix.setZero(product.rows(), product.cols());
            add_kronecker_product<3>({factor_0, factor_1, factor_2}, matrix);
            REQUIRE(matrix == product);
        }
    }
}

TEST_CASE("A Kronecker product is added for factors with the functions of one "
          "element and of two of the largest B-spline degree",
          "[kronecker_product]")
{
    // Rows of the first two factors: the functions of an element, and those
    // of the two elements of a face along its normal
    const std::array<int, 2> every_max_rows{BSpline::max_degree + 1,
                                            2 * (BSpline::max_degree + 1)};

    Eigen::MatrixXd matrix;

    for (const int max_rows : every_max_rows) {
        const Eigen::MatrixXd factor_0 = Eigen::MatrixXd::Random(max_rows, 2);
        const Eigen::MatrixXd factor_1 = Eigen::MatrixXd::Random(max_rows, 3);
        const Eigen::MatrixXd factor_2 = Eigen::MatrixXd::Random(2, 2);

        CAPTURE(max_rows);

        const Eigen::MatrixXd product_2 =
            Eigen::kroneckerProduct(factor_1, factor_0);
        const Eigen::MatrixXd before_2 =
            Eigen::MatrixXd::Random(product_2.rows(), product_2.cols());

        matrix = before_2;
        add_kronecker_product<2>({factor_0, factor_1}, matrix);
        REQUIRE(matrix.rows() == product_2.rows());
        REQUIRE(matrix.cols() == product_2.cols());
        REQUIRE((matrix - (before_2 + product_2)).cwiseAbs().maxCoeff()
                <= round_off);

        const Eigen::MatrixXd product_3 = Eigen::kroneckerProduct(
            factor_2, Eigen::kroneckerProduct(factor_1, factor_0).eval());
        const Eigen::MatrixXd before_3 =
            Eigen::MatrixXd::Random(product_3.rows(), product_3.cols());

        matrix = before_3;
        add_kronecker_product<3>({factor_0, factor_1, factor_2}, matrix);
        REQUIRE(matrix.rows() == product_3.rows());
        REQUIRE(matrix.cols() == product_3.cols());
        REQUIRE((matrix - (before_3 + product_3)).cwiseAbs().maxCoeff()
                <= round_off);
    }
}

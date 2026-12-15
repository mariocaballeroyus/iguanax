/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinAbs;
using iguanax::BSpline;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::TensorBSpline;

namespace
{

/// @brief Basis of the given degree with open, uniform knots on
///        [0, num_elements]
BSpline uniform(int degree, int num_elements)
{
    std::vector<double> knots(degree, 0.0);

    for (int knot = 0; knot <= num_elements; ++knot) {
        knots.push_back(knot);
    }

    knots.resize(knots.size() + degree, knots.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Basis of degree 2, 3 or 4 with repeated or non-uniform knots, on
///        3, 3 and 2 elements
BSpline non_uniform(int degree)
{
    if (degree == 2) {
        // A double interior knot
        return BSpline(
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0}));
    }

    if (degree == 3) {
        // Elements of different lengths
        return BSpline(
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 0.2, 0.7, 1.0, 1.0, 1.0, 1.0}));
    }

    // A triple interior knot
    return BSpline(KnotVector(
        4, {0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 1.0, 1.0, 1.0, 1.0, 1.0}));
}

/// @brief Points of an element in each direction: its ends and two points
///        inside
template<int d>
std::array<std::vector<double>, d> points_on(const TensorBSpline<d>& basis,
                                             const std::array<int, d>& element)
{
    std::array<std::vector<double>, d> points;

    for (int k = 0; k < d; ++k) {
        const KnotVector& knot_vector = basis.bspline(k).knot_vector();
        const int span = knot_vector.element_span(element[k]);
        const double start = knot_vector.knots()[span];
        const double end = knot_vector.knots()[span + 1];

        points[k] = {start, start + 0.3 * (end - start),
                     start + 0.8 * (end - start), end};
    }

    return points;
}

/// @brief Points with those of one direction moved by a shift
template<int d>
std::array<std::vector<double>, d> moved(
    std::array<std::vector<double>, d> points, int direction, double shift)
{
    for (double& point : points[direction]) {
        point += shift;
    }

    return points;
}

/// @brief Grid of the points with the given coordinates in each direction
template<int d>
typename TensorBSpline<d>::PointGrid grid_of(
    const std::array<std::vector<double>, d>& points)
{
    typename TensorBSpline<d>::PointGrid grid;

    for (int k = 0; k < d; ++k) {
        grid[k] = points[k];
    }

    return grid;
}

/// @brief Largest difference between the gradients on an element and the
///        central differences of the values along each direction, relative
///        to the largest derivative
template<int d>
double gradient_error(const TensorBSpline<d>& basis,
                      const std::array<int, d>& element)
{
    const std::array<std::vector<double>, d> points =
        points_on<d>(basis, element);

    typename TensorBSpline<d>::DerivativeFactors derivative_factors;
    typename TensorBSpline<d>::Gradients gradients;
    basis.gradients_on(element, grid_of<d>(points), derivative_factors,
                       gradients);

    typename TensorBSpline<d>::Factors factors;
    Eigen::MatrixXd before;
    Eigen::MatrixXd after;
    double error = 0.0;

    for (int k = 0; k < d; ++k) {
        // A step much smaller than the element, on both sides of every
        // point, where the polynomials of the element are extended
        const double step = 1e-5 * (points[k].back() - points[k].front());
        const std::array<std::vector<double>, d> points_before =
            moved<d>(points, k, -step);
        const std::array<std::vector<double>, d> points_after =
            moved<d>(points, k, step);

        basis.evaluate_on(element, grid_of<d>(points_before), factors, before);
        basis.evaluate_on(element, grid_of<d>(points_after), factors, after);

        const Eigen::MatrixXd difference = (after - before) / (2.0 * step);
        const double scale = std::max(1.0, gradients[k].cwiseAbs().maxCoeff());

        error = std::max(
            error, (difference - gradients[k]).cwiseAbs().maxCoeff() / scale);
    }

    return error;
}

/// @brief Largest difference between the Hessians on an element and the
///        central differences of the gradients, relative to the largest
///        second derivative: component c is the derivative along the second
///        direction of pairs[c] of the derivative along the first
template<int d>
double hessian_error(const TensorBSpline<d>& basis,
                     const std::array<int, d>& element,
                     const std::vector<std::array<int, 2>>& pairs)
{
    const std::array<std::vector<double>, d> points =
        points_on<d>(basis, element);

    typename TensorBSpline<d>::DerivativeFactors factors;
    typename TensorBSpline<d>::Hessians hessians;
    basis.hessians_on(element, grid_of<d>(points), factors, hessians);

    typename TensorBSpline<d>::Gradients before;
    typename TensorBSpline<d>::Gradients after;
    double error = 0.0;

    for (std::size_t c = 0; c < pairs.size(); ++c) {
        const auto [k, l] = pairs[c];

        // A step much smaller than the element, on both sides of every
        // point, where the polynomials of the element are extended
        const double step = 1e-5 * (points[l].back() - points[l].front());
        const std::array<std::vector<double>, d> points_before =
            moved<d>(points, l, -step);
        const std::array<std::vector<double>, d> points_after =
            moved<d>(points, l, step);

        basis.gradients_on(element, grid_of<d>(points_before), factors, before);
        basis.gradients_on(element, grid_of<d>(points_after), factors, after);

        const Eigen::MatrixXd difference =
            (after[k] - before[k]) / (2.0 * step);
        const double scale = std::max(1.0, hessians[c].cwiseAbs().maxCoeff());

        error = std::max(error, (difference - hessians[c]).cwiseAbs().maxCoeff()
                                    / scale);
    }

    return error;
}

} // namespace

TEST_CASE("A tensor-product basis multiplies the counts of its directions",
          "[tensor_bspline]")
{
    const TensorBSpline<3> basis(
        {uniform(0, 1300), uniform(1, 1300), uniform(2, 1300)});

    // The univariate basis of each direction
    for (int direction = 0; direction < 3; ++direction) {
        REQUIRE(basis.bspline(direction).knot_vector().degree() == direction);
    }

    // Products of the directions, beyond 32 bits
    REQUIRE(basis.num_elements() == std::int64_t{1300} * 1300 * 1300);
    REQUIRE(basis.num_elements() > std::numeric_limits<std::int32_t>::max());
    REQUIRE(basis.num_functions() == std::int64_t{1300} * 1301 * 1302);

    // p_k + 1 active functions in each direction
    REQUIRE(basis.num_active() == 1 * 2 * 3);

    // In one direction, the counts of the univariate basis
    const TensorBSpline<1> line({uniform(2, 4)});

    REQUIRE(line.num_elements() == 4);
    REQUIRE(line.num_functions() == 6);
    REQUIRE(line.num_active() == 3);
}

TEST_CASE("Tensor-product values are the Kronecker product of the directions",
          "[tensor_bspline]")
{
    // On the element [1, 2] x [2, 3] x [0, 1]: two points in direction 0, one
    // in direction 1, at the end of the element as on a face, and three in
    // direction 2
    const std::vector<double> points_0{1.25, 1.75};
    const std::vector<double> points_1{3.0};
    const std::vector<double> points_2{0.0, 0.5, 1.0};

    SECTION("Two directions")
    {
        const TensorBSpline<2> basis({uniform(1, 2), uniform(2, 3)});

        TensorBSpline<2>::Factors factors;
        Eigen::MatrixXd values;
        basis.evaluate_on({1, 2}, {points_0, points_1}, factors, values);

        Eigen::MatrixXd values_0;
        Eigen::MatrixXd values_1;
        basis.bspline(0).evaluate_on(1, points_0, values_0);
        basis.bspline(1).evaluate_on(2, points_1, values_1);

        Eigen::MatrixXd expected;
        kronecker_product<2>({values_0, values_1}, expected);

        REQUIRE(factors[0] == values_0);
        REQUIRE(factors[1] == values_1);
        REQUIRE(values == expected);
    }

    SECTION("Three directions")
    {
        const TensorBSpline<3> basis(
            {uniform(1, 2), uniform(2, 3), uniform(3, 2)});

        TensorBSpline<3>::Factors factors;
        Eigen::MatrixXd values;
        basis.evaluate_on({1, 2, 0}, {points_0, points_1, points_2}, factors,
                          values);

        // 2 x 3 x 4 active functions at 2 x 1 x 3 points
        REQUIRE(values.rows() == 24);
        REQUIRE(values.cols() == 6);

        Eigen::MatrixXd values_0;
        Eigen::MatrixXd values_1;
        Eigen::MatrixXd values_2;
        basis.bspline(0).evaluate_on(1, points_0, values_0);
        basis.bspline(1).evaluate_on(2, points_1, values_1);
        basis.bspline(2).evaluate_on(0, points_2, values_2);

        Eigen::MatrixXd expected;
        kronecker_product<3>({values_0, values_1, values_2}, expected);

        REQUIRE(factors[0] == values_0);
        REQUIRE(factors[1] == values_1);
        REQUIRE(factors[2] == values_2);
        REQUIRE(values == expected);
    }
}

TEST_CASE("A tensor-product basis is a non-negative partition of unity",
          "[tensor_bspline]")
{
    // Degrees 1, 2 and 3, on 2 x 3 x 2 elements
    const TensorBSpline<3> basis({uniform(1, 2), uniform(2, 3), uniform(3, 2)});

    TensorBSpline<3>::Factors factors;
    Eigen::MatrixXd values;

    // Loop over the elements e_2 of direction 2
    for (int e_2 = 0; e_2 < 2; ++e_2) {
        // Loop over the elements e_1 of direction 1
        for (int e_1 = 0; e_1 < 3; ++e_1) {
            // Loop over the elements e_0 of direction 0
            for (int e_0 = 0; e_0 < 2; ++e_0) {
                // Both ends and the middle of [e_k, e_k + 1] in direction k
                const std::vector<double> points_0{e_0 + 0.0, e_0 + 0.5,
                                                   e_0 + 1.0};
                const std::vector<double> points_1{e_1 + 0.0, e_1 + 0.5,
                                                   e_1 + 1.0};
                const std::vector<double> points_2{e_2 + 0.0, e_2 + 0.5,
                                                   e_2 + 1.0};

                basis.evaluate_on({e_0, e_1, e_2},
                                  {points_0, points_1, points_2}, factors,
                                  values);

                REQUIRE(values.minCoeff() >= 0.0);

                // Loop over the points q
                for (Eigen::Index q = 0; q < values.cols(); ++q) {
                    REQUIRE_THAT(values.col(q).sum(), WithinAbs(1.0, 1e-14));
                }
            }
        }
    }
}

TEST_CASE("In one direction, a tensor-product basis is its univariate basis",
          "[tensor_bspline]")
{
    const TensorBSpline<1> basis({uniform(3, 4)});
    const std::vector<double> points{1.0, 1.25, 1.5, 2.0};

    TensorBSpline<1>::Factors factors;
    Eigen::MatrixXd values;
    basis.evaluate_on({1}, {points}, factors, values);

    Eigen::MatrixXd expected;
    basis.bspline(0).evaluate_on(1, points, expected);

    // The same values, copied without products
    REQUIRE(values == expected);
}

TEST_CASE("Tensor-product gradients differentiate the values along each "
          "direction",
          "[tensor_bspline]")
{
    SECTION("One direction")
    {
        // The univariate first derivatives, copied without products
        const TensorBSpline<1> basis({uniform(3, 4)});
        const std::vector<double> points{1.0, 1.25, 1.5, 2.0};

        TensorBSpline<1>::DerivativeFactors factors;
        TensorBSpline<1>::Gradients gradients;
        basis.gradients_on({1}, {points}, factors, gradients);

        std::array<Eigen::MatrixXd, 2> expected;
        basis.bspline(0).derivatives_on(1, points, expected);

        REQUIRE(gradients[0] == expected[1]);
    }

    SECTION("Two directions")
    {
        // Degrees 2 and 3, on 3 x 3 elements
        const TensorBSpline<2> basis({non_uniform(2), non_uniform(3)});

        // Loop over the elements e_1 of direction 1
        for (int e_1 = 0; e_1 < 3; ++e_1) {
            // Loop over the elements e_0 of direction 0
            for (int e_0 = 0; e_0 < 3; ++e_0) {
                CAPTURE(e_0, e_1);
                REQUIRE(gradient_error<2>(basis, {e_0, e_1}) < 1e-8);
            }
        }
    }

    SECTION("Three directions")
    {
        // Degrees 2, 3 and 4, on 3 x 3 x 2 elements
        const TensorBSpline<3> basis(
            {non_uniform(2), non_uniform(3), non_uniform(4)});

        // Loop over the elements e_2 of direction 2
        for (int e_2 = 0; e_2 < 2; ++e_2) {
            // Loop over the elements e_1 of direction 1
            for (int e_1 = 0; e_1 < 3; ++e_1) {
                // Loop over the elements e_0 of direction 0
                for (int e_0 = 0; e_0 < 3; ++e_0) {
                    CAPTURE(e_0, e_1, e_2);
                    REQUIRE(gradient_error<3>(basis, {e_0, e_1, e_2}) < 1e-8);
                }
            }
        }
    }
}

TEST_CASE("Tensor-product Hessians differentiate the gradients along each "
          "direction",
          "[tensor_bspline]")
{
    SECTION("One direction")
    {
        // The univariate second derivatives, copied without products
        const TensorBSpline<1> basis({uniform(3, 4)});
        const std::vector<double> points{1.0, 1.25, 1.5, 2.0};

        TensorBSpline<1>::DerivativeFactors factors;
        TensorBSpline<1>::Hessians hessians;
        basis.hessians_on({1}, {points}, factors, hessians);

        std::array<Eigen::MatrixXd, 3> expected;
        basis.bspline(0).derivatives_on(1, points, expected);

        REQUIRE(hessians[0] == expected[2]);
    }

    SECTION("Two directions")
    {
        // Degrees 2 and 3, on 3 x 3 elements
        const TensorBSpline<2> basis({non_uniform(2), non_uniform(3)});

        // The second derivative along each direction, and then the mixed one
        const std::vector<std::array<int, 2>> pairs{{0, 0}, {1, 1}, {0, 1}};

        // Loop over the elements e_1 of direction 1
        for (int e_1 = 0; e_1 < 3; ++e_1) {
            // Loop over the elements e_0 of direction 0
            for (int e_0 = 0; e_0 < 3; ++e_0) {
                CAPTURE(e_0, e_1);
                REQUIRE(hessian_error<2>(basis, {e_0, e_1}, pairs) < 1e-8);
            }
        }
    }

    SECTION("Three directions")
    {
        // Degrees 2, 3 and 4, on 3 x 3 x 2 elements
        const TensorBSpline<3> basis(
            {non_uniform(2), non_uniform(3), non_uniform(4)});

        // The second derivative along each direction, and then the mixed
        // ones in lexicographic order
        const std::vector<std::array<int, 2>> pairs{{0, 0}, {1, 1}, {2, 2},
                                                    {0, 1}, {0, 2}, {1, 2}};

        // Loop over the elements e_2 of direction 2
        for (int e_2 = 0; e_2 < 2; ++e_2) {
            // Loop over the elements e_1 of direction 1
            for (int e_1 = 0; e_1 < 3; ++e_1) {
                // Loop over the elements e_0 of direction 0
                for (int e_0 = 0; e_0 < 3; ++e_0) {
                    CAPTURE(e_0, e_1, e_2);
                    REQUIRE(hessian_error<3>(basis, {e_0, e_1, e_2}, pairs)
                            < 1e-8);
                }
            }
        }
    }
}

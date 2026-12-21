/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

using Catch::Matchers::WithinRel;
using iguanax::BSpline;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::Quadrature;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Basis of a degree over given breakpoints, each interior one
///        repeated a number of times
BSpline basis_over(int degree,
                   const std::vector<double>& breakpoints,
                   int multiplicity)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicity, breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Bases of degrees 2, 3 and 1 on 4, 3 and 2 elements of unequal
///        lengths, the first with double knots
std::array<BSpline, 3> bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, 2),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, 1),
            basis_over(1, {0.0, 0.5, 1.5}, 1)};
}

/// @brief Rules of 3, 4 and 2 points
std::array<GaussLegendre, 3> rules()
{
    return {GaussLegendre(3), GaussLegendre(4), GaussLegendre(2)};
}

/// @brief Index in each direction of an entry of a grid, from its index with
///        direction 0 fastest
template<int d>
std::array<int, d> multi_index(int index, const std::array<int, d>& sizes)
{
    std::array<int, d> entry;

    for (int k = 0; k < d; ++k) {
        entry[k] = index % sizes[k];
        index /= sizes[k];
    }

    return entry;
}

/// @brief Lower and upper corners of an element
template<int d>
std::array<std::array<double, d>, 2> corners_of(
    const TensorBSpline<d>& basis, const std::array<int, d>& element)
{
    std::array<std::array<double, d>, 2> corners;

    for (int k = 0; k < d; ++k) {
        const KnotVector& knot_vector = basis.bspline(k).knot_vector();
        const int span = knot_vector.element_span(element[k]);

        corners[0][k] = knot_vector.knots()[span];
        corners[1][k] = knot_vector.knots()[span + 1];
    }

    return corners;
}

/// @brief Sources of some terms at points: a different function for each
///        term, none a product of functions of one coordinate
void sources_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    // Loop over the terms t
    for (Eigen::Index t = 0; t < values.cols(); ++t) {
        // Loop over the points q
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            double phase = 0.3 + static_cast<double>(t);

            for (Eigen::Index k = 0; k < points.rows(); ++k) {
                phase += static_cast<double>(k + 1) * points(k, q);
            }

            values(q, t) = std::cos(phase);
        }
    }
}

/// @brief Element vector of some terms, from the derivatives of the
///        functions at the points of the rule on the element:
///        sum_{t} sum_{q} v_q f_t(u_q) D^alpha N_r(u_q)
template<int d>
Eigen::VectorXd dense_vector(const TensorBSpline<d>& basis,
                             const Quadrature<d>& quadrature,
                             const std::vector<LinearTerm<d>>& terms,
                             const std::array<int, d>& element,
                             const Eigen::MatrixXd& values)
{
    const std::array<std::array<double, d>, 2> corners =
        corners_of<d>(basis, element);

    // Points of each direction, and points and weights of the element
    std::array<Eigen::MatrixXd, d> points_of;
    Eigen::VectorXd weights_of;
    typename TensorBSpline<d>::PointGrid grid;

    for (int k = 0; k < d; ++k) {
        const Quadrature<1> rule({quadrature.rule(k)});

        rule.map_to({corners[0][k]}, {corners[1][k]}, points_of[k], weights_of);
        grid[k] = {points_of[k].data(),
                   static_cast<std::size_t>(points_of[k].cols())};
    }

    Eigen::MatrixXd points;
    Eigen::VectorXd weights;
    quadrature.map_to(corners[0], corners[1], points, weights);

    // Derivatives of orders 0 to 2 of the functions of each direction
    typename TensorBSpline<d>::DerivativeFactors factors;
    typename TensorBSpline<d>::Hessians hessians;
    basis.hessians_on(element, grid, factors, hessians);

    Eigen::MatrixXd derivatives;
    Eigen::VectorXd vector = Eigen::VectorXd::Zero(basis.num_active());

    // Loop over the terms t
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::array<int, d>& alpha = terms[t].test_orders;

        // D^alpha N_r(u_q), of size (num_active,num_points)
        if constexpr (d == 1) {
            kronecker_product<1>({factors[0][alpha[0]]}, derivatives);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>({factors[0][alpha[0]], factors[1][alpha[1]]},
                                 derivatives);
        }
        else {
            kronecker_product<3>({factors[0][alpha[0]], factors[1][alpha[1]],
                                  factors[2][alpha[2]]},
                                 derivatives);
        }

        vector +=
            derivatives
            * weights.cwiseProduct(values.col(static_cast<Eigen::Index>(t)));
    }

    return vector;
}

/// @brief Largest differences, over the elements of a box, between a form
///        and what the rule and the basis give: in the points of the
///        elements, and in the element vectors, relative to their largest
///        entry
template<int d>
std::array<double, 2> form_errors(const std::array<BSpline, d>& bsplines,
                                  const std::array<GaussLegendre, d>& rules,
                                  const std::array<int, d>& begin,
                                  const std::array<int, d>& end,
                                  const std::vector<LinearTerm<d>>& terms)
{
    const TensorBSpline<d> basis(bsplines);
    const Quadrature<d> quadrature(rules);
    const LinearForm<d> form(basis, begin, end, quadrature, terms);

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        sizes[k] = end[k] - begin[k];
        num_elements *= sizes[k];
    }

    Eigen::MatrixXd points;
    Eigen::MatrixXd mapped;
    Eigen::VectorXd weights;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd vector;

    double points_error = 0.0;
    double vector_error = 0.0;
    double largest = 0.0;

    // Loop over the elements n of the box
    for (int n = 0; n < num_elements; ++n) {
        std::array<int, d> element = multi_index<d>(n, sizes);

        for (int k = 0; k < d; ++k) {
            element[k] += begin[k];
        }

        const std::array<std::array<double, d>, 2> corners =
            corners_of<d>(basis, element);

        form.points_on(element, points);
        quadrature.map_to(corners[0], corners[1], mapped, weights);

        if (points.rows() != mapped.rows() || points.cols() != mapped.cols()) {
            return {1.0, 1.0};
        }

        points_error =
            std::max(points_error, (points - mapped).cwiseAbs().maxCoeff());

        values.resize(points.cols(), form.num_terms());
        sources_at(points, values);
        form.vector_on(element, values, workspace, vector);

        const Eigen::VectorXd dense =
            dense_vector<d>(basis, quadrature, terms, element, values);

        if (vector.size() != dense.size()) {
            return {1.0, 1.0};
        }

        vector_error =
            std::max(vector_error, (vector - dense).cwiseAbs().maxCoeff());
        largest = std::max(largest, dense.cwiseAbs().maxCoeff());
    }

    return {points_error, vector_error / largest};
}

} // namespace

TEST_CASE("The element vector of a form adds up its sources by the "
          "derivatives of the functions at the points",
          "[linear_form]")
{
    const std::array<BSpline, 3> all = bases();
    const std::array<GaussLegendre, 3> rule = rules();

    SECTION("In one direction")
    {
        // The values, and the first and the second derivatives
        const std::array<double, 2> errors = form_errors<1>(
            {all[0]}, {rule[0]}, {0}, {4}, {{{0}}, {{1}}, {{2}}});

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        // A load and the two components of a gradient, on a box that starts
        // at other elements than the first
        const std::array<double, 2> errors =
            form_errors<2>({all[0], all[1]}, {rule[0], rule[1]}, {1, 1}, {4, 3},
                           {{{0, 0}}, {{1, 0}}, {{0, 1}}});

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // A single term
        const std::array<double, 2> load =
            form_errors<3>(all, rule, {0, 0, 0}, {4, 3, 2}, {{{0, 0, 0}}});

        REQUIRE(load[0] <= tolerance);
        REQUIRE(load[1] <= tolerance);

        // Orders that differ between the directions, on a box inside
        const std::array<double, 2> errors = form_errors<3>(
            all, rule, {1, 0, 1}, {3, 3, 2},
            {{{1, 0, 0}}, {{0, 0, 0}}, {{0, 2, 1}}, {{1, 1, 0}}});

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("With a source of one, a form integrates the functions and their "
          "derivatives",
          "[linear_form]")
{
    const TensorBSpline<3> basis(bases());
    const Quadrature<3> quadrature(rules());

    const LinearForm<3> load(basis, {0, 0, 0}, {4, 3, 2}, quadrature,
                             {{{0, 0, 0}}});
    const LinearForm<3> derivative(basis, {0, 0, 0}, {4, 3, 2}, quadrature,
                                   {{{0, 1, 0}}});

    // An element of lengths 1, 0.25 and 1
    const std::array<int, 3> element{1, 1, 1};

    Eigen::MatrixXd points;
    load.points_on(element, points);

    const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(points.cols(), 1);
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd integrals;
    Eigen::VectorXd derivatives;

    load.vector_on(element, ones, workspace, integrals);
    derivative.vector_on(element, ones, workspace, derivatives);

    // The functions add up to one, so their integrals add up to the size of
    // the element and those of their derivatives to zero
    REQUIRE(integrals.size() == basis.num_active());
    REQUIRE(integrals.minCoeff() > 0.0);
    REQUIRE_THAT(integrals.sum(), WithinRel(0.25, tolerance));
    REQUIRE(derivatives.cwiseAbs().maxCoeff() > 1e-3);
    REQUIRE(std::abs(derivatives.sum()) <= tolerance);
}

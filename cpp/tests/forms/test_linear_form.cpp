/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>

using Catch::Matchers::WithinRel;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::Face;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::Quadrature;
using iguanax::Side;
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

/// @brief Vector of some terms on a face of an element, from the
///        derivatives of the functions at the points of the face: those of
///        the rule along the face, and across it the end of the element,
///        the knot itself, with the weight one. It gives those points too
template<int d>
Eigen::VectorXd dense_face_vector(const TensorBSpline<d>& basis,
                                  const Quadrature<d>& quadrature,
                                  const Face& face,
                                  const std::vector<LinearTerm<d>>& terms,
                                  const std::array<int, d>& element,
                                  const Eigen::MatrixXd& values,
                                  Eigen::MatrixXd& points)
{
    const std::array<std::array<double, d>, 2> corners =
        corners_of<d>(basis, element);

    // Points and weights of each direction
    std::array<Eigen::MatrixXd, d> points_of;
    std::array<Eigen::MatrixXd, d> weights_of;
    std::array<int, d> num_points_of;
    typename TensorBSpline<d>::PointGrid grid;
    int num_points = 1;

    for (int k = 0; k < d; ++k) {
        if (k == face.direction) {
            const double end = corners[face.side == Side::lower ? 0 : 1][k];

            points_of[k] = Eigen::MatrixXd::Constant(1, 1, end);
            weights_of[k] = Eigen::MatrixXd::Ones(1, 1);
        }
        else {
            const Quadrature<1> rule({quadrature.rule(k)});
            Eigen::VectorXd weights;

            rule.map_to({corners[0][k]}, {corners[1][k]}, points_of[k],
                        weights);
            weights_of[k] = weights;
        }

        grid[k] = {points_of[k].data(),
                   static_cast<std::size_t>(points_of[k].cols())};
        num_points_of[k] = static_cast<int>(points_of[k].cols());
        num_points *= num_points_of[k];
    }

    // Points of the face, with direction 0 fastest
    points.resize(d, num_points);

    // Loop over the points q of the face
    for (int q = 0; q < num_points; ++q) {
        const std::array<int, d> point = multi_index<d>(q, num_points_of);

        // Loop over the coordinates k of the point
        for (int k = 0; k < d; ++k) {
            points(k, q) = points_of[k](0, point[k]);
        }
    }

    // Derivatives of orders 0 to 2 of the functions of each direction
    typename TensorBSpline<d>::DerivativeFactors factors;
    typename TensorBSpline<d>::Hessians hessians;
    basis.hessians_on(element, grid, factors, hessians);

    Eigen::MatrixXd weights;
    Eigen::MatrixXd derivatives;
    Eigen::VectorXd vector = Eigen::VectorXd::Zero(basis.num_active());

    // The weight of a point is the product of those of its directions
    if constexpr (d == 1) {
        kronecker_product<1>({weights_of[0]}, weights);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({weights_of[0], weights_of[1]}, weights);
    }
    else {
        kronecker_product<3>({weights_of[0], weights_of[1], weights_of[2]},
                             weights);
    }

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

        vector += derivatives
                  * weights.col(0).cwiseProduct(
                      values.col(static_cast<Eigen::Index>(t)));
    }

    return vector;
}

/// @brief Largest differences, over the elements of a box, between a form
///        on a face and what the rule and the basis give: in the points of
///        the faces, and in their vectors, relative to their largest entry
template<int d>
std::array<double, 2> face_errors(const std::array<BSpline, d>& bsplines,
                                  const std::array<GaussLegendre, d>& rules,
                                  const std::array<int, d>& begin,
                                  const std::array<int, d>& end,
                                  const Face& face,
                                  const std::vector<LinearTerm<d>>& terms)
{
    const TensorBSpline<d> basis(bsplines);
    const Quadrature<d> quadrature(rules);
    const LinearForm<d> form(basis, begin, end, quadrature, face, terms);

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        sizes[k] = end[k] - begin[k];
        num_elements *= sizes[k];
    }

    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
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

        form.points_on(element, points);

        // The sources at the points of the form, which the vector of the
        // rule and the basis takes as well
        values.resize(points.cols(), form.num_terms());
        sources_at(points, values);
        form.vector_on(element, values, workspace, vector);

        const Eigen::VectorXd dense = dense_face_vector<d>(
            basis, quadrature, face, terms, element, values, expected_points);

        if (points.rows() != expected_points.rows()
            || points.cols() != expected_points.cols()
            || vector.size() != dense.size()) {
            return {1.0, 1.0};
        }

        points_error = std::max(
            points_error, (points - expected_points).cwiseAbs().maxCoeff());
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

TEST_CASE("The form of a space is the form of its basis on the elements of "
          "the rank",
          "[linear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // Degrees 2 and 3 on 8 x 3 elements of unequal lengths, the first
    // direction with double knots and cut among the ranks, which 3 of them
    // do not split evenly
    const std::array<BSpline, 2> bsplines{
        basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0, 3.25, 4.0, 6.0, 7.0}, 2),
        basis_over(3, {-1.0, 0.0, 0.25, 2.0}, 1)};
    const Quadrature<2> quadrature({GaussLegendre(3), GaussLegendre(4)});
    const std::vector<LinearTerm<2>> terms{{{0, 0}}, {{1, 0}}, {{0, 2}}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const FunctionSpace<2> space(
        {bsplines[0].knot_vector(), bsplines[1].knot_vector()}, elements);

    // The form of the space, and that of a basis built apart on the box of
    // elements that the rank owns
    const CartesianPartition<2>::Box box = elements.owned_box();
    const LinearForm<2> of_space(space, quadrature, terms);
    const LinearForm<2> of_basis(TensorBSpline<2>(bsplines), box.begin, box.end,
                                 quadrature, terms);

    // Both tabulate alike, so their values are equal to the last bit
    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd vector;
    Eigen::VectorXd expected_vector;
    int same_points = 1;
    int same_vectors = 1;

    // Loop over the elements e_1 of the box along direction 1
    for (int e_1 = box.begin[1]; e_1 < box.end[1]; ++e_1) {
        // Loop over the elements e_0 of the box along direction 0
        for (int e_0 = box.begin[0]; e_0 < box.end[0]; ++e_0) {
            of_space.points_on({e_0, e_1}, points);
            of_basis.points_on({e_0, e_1}, expected_points);

            if (points.rows() != expected_points.rows()
                || points.cols() != expected_points.cols()
                || points != expected_points) {
                same_points = 0;
            }

            values.resize(expected_points.cols(), of_basis.num_terms());
            sources_at(expected_points, values);

            of_space.vector_on({e_0, e_1}, values, workspace, vector);
            of_basis.vector_on({e_0, e_1}, values, workspace, expected_vector);

            if (vector.size() != expected_vector.size()
                || vector != expected_vector) {
                same_vectors = 0;
            }
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    MPI_Allreduce(MPI_IN_PLACE, &same_points, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &same_vectors, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);

    REQUIRE(of_space.num_terms() == 3);
    REQUIRE(same_points == 1);
    REQUIRE(same_vectors == 1);
}

TEST_CASE("The vector of a form on a face adds up its sources by the "
          "derivatives of the functions at the points of the face",
          "[linear_form]")
{
    // Degrees 2, 3 and 1 with rules of 3, 4 and 2 points. Direction 0 has
    // double knots at unequal distances, so that the derivatives across a
    // face differ from one side of a knot to the other
    const std::array<BSpline, 3> all = bases();
    const std::array<GaussLegendre, 3> rule = rules();

    // Both sides of the elements
    const Side side = GENERATE(Side::lower, Side::upper);

    SECTION("In one direction")
    {
        // The face is a point: the values, and the first and the second
        // derivatives at the end of each element
        const std::array<double, 2> errors = face_errors<1>(
            {all[0]}, {rule[0]}, {0}, {4}, {0, side}, {{{0}}, {{1}}, {{2}}});

        CAPTURE(side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        // Across the face and along it, on a box that starts at other
        // elements than the first
        const int k = GENERATE(0, 1);
        const std::array<double, 2> errors =
            face_errors<2>({all[0], all[1]}, {rule[0], rule[1]}, {1, 1}, {4, 3},
                           {k, side}, {{{0, 0}}, {{1, 0}}, {{0, 1}}, {{1, 1}}});

        CAPTURE(k, side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // The normal is the first direction, the middle one or the last,
        // with orders that differ between the directions, on a box inside
        const int k = GENERATE(0, 1, 2);
        const std::array<double, 2> errors = face_errors<3>(
            all, rule, {1, 0, 1}, {3, 3, 2}, {k, side},
            {{{1, 0, 0}}, {{0, 0, 0}}, {{0, 2, 1}}, {{1, 1, 0}}, {{0, 0, 1}}});

        CAPTURE(k, side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("The point of a face is the knot itself, where the functions that "
          "vanish are exactly zero",
          "[linear_form]")
{
    // Elements whose start plus their length is not their end, in floating
    // point
    const auto [a, b] = GENERATE(std::pair<double, double>{0.1, 0.45},
                                 std::pair<double, double>{0.2, 0.85});
    CAPTURE(a, b);
    REQUIRE(a + (b - a) != b);

    // Degree 1 on the elements [a, b] and [b, 1]
    const TensorBSpline<1> basis({basis_over(1, {a, b, 1.0}, 1)});
    const Quadrature<1> quadrature({GaussLegendre(2)});
    const LinearForm<1> lower(basis, {0}, {2}, quadrature, {0, Side::lower},
                              {{{0}}});
    const LinearForm<1> upper(basis, {0}, {2}, quadrature, {0, Side::upper},
                              {{{0}}});

    const Eigen::MatrixXd one = Eigen::MatrixXd::Ones(1, 1);
    Eigen::MatrixXd point;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd values;

    // The first element ends at b, where its first function vanishes
    upper.points_on({0}, point);
    upper.vector_on({0}, one, workspace, values);

    REQUIRE(point.rows() == 1);
    REQUIRE(point.cols() == 1);
    REQUIRE(point(0, 0) == b);
    REQUIRE(values.size() == 2);
    REQUIRE(values[0] == 0.0);
    REQUIRE_THAT(values[1], WithinRel(1.0, tolerance));

    // It starts at a, where its second function vanishes
    lower.points_on({0}, point);
    lower.vector_on({0}, one, workspace, values);

    REQUIRE(point(0, 0) == a);
    REQUIRE_THAT(values[0], WithinRel(1.0, tolerance));
    REQUIRE(values[1] == 0.0);

    // The second element starts at b too
    lower.points_on({1}, point);

    REQUIRE(point(0, 0) == b);
}

TEST_CASE("With a source of one, a form on a face integrates the functions "
          "and their derivatives over it",
          "[linear_form]")
{
    const TensorBSpline<3> basis(bases());
    const Quadrature<3> quadrature(rules());

    // An element of lengths 0.5, 0.25 and 0.5
    const std::array<int, 3> element{0, 1, 0};
    const std::array<double, 3> length{0.5, 0.25, 0.5};
    const std::array<int, 3> num_points{3, 4, 2};

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    // The functions, and their derivative along the normal to the face
    std::vector<LinearTerm<3>> normal(1);
    normal[0].test_orders.fill(0);
    normal[0].test_orders[k] = 1;

    const LinearForm<3> load(basis, {0, 0, 0}, {4, 3, 2}, quadrature, {k, side},
                             {{{0, 0, 0}}});
    const LinearForm<3> derivative(basis, {0, 0, 0}, {4, 3, 2}, quadrature,
                                   {k, side}, normal);

    Eigen::MatrixXd points;
    load.points_on(element, points);

    const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(points.cols(), 1);
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd integrals;
    Eigen::VectorXd derivatives;

    load.vector_on(element, ones, workspace, integrals);
    derivative.vector_on(element, ones, workspace, derivatives);

    // The face has the points of the rules along it, and its measure is
    // the product of the lengths along it: none across it
    const int num_face_points =
        num_points[0] * num_points[1] * num_points[2] / num_points[k];
    const double measure = length[0] * length[1] * length[2] / length[k];

    // The functions add up to one, so their integrals add up to the measure
    // of the face and those of their derivatives to zero
    REQUIRE(points.cols() == num_face_points);
    REQUIRE(integrals.size() == basis.num_active());
    REQUIRE(integrals.minCoeff() >= 0.0);
    REQUIRE_THAT(integrals.sum(), WithinRel(measure, tolerance));
    REQUIRE(derivatives.cwiseAbs().maxCoeff() > 1e-3);
    REQUIRE(std::abs(derivatives.sum())
            <= tolerance * derivatives.cwiseAbs().maxCoeff());
}

TEST_CASE("The form of a space on a face is the form of its basis on the "
          "elements of the rank that touch the face",
          "[linear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // Degrees 2 and 3 on 8 x 3 elements of unequal lengths, cut among the
    // ranks along the first direction: from 3 ranks on, some rank touches
    // neither face of that direction
    const std::array<BSpline, 2> bsplines{
        basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0, 3.25, 4.0, 6.0, 7.0}, 2),
        basis_over(3, {-1.0, 0.0, 0.25, 2.0}, 1)};
    const Quadrature<2> quadrature({GaussLegendre(3), GaussLegendre(4)});
    const std::vector<LinearTerm<2>> terms{{{0, 0}}, {{1, 0}}, {{0, 1}}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const FunctionSpace<2> space(
        {bsplines[0].knot_vector(), bsplines[1].knot_vector()}, elements);

    const int k = GENERATE(0, 1);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    // The form of the space, and that of a basis built apart on the layer
    // of elements of the rank on the face of the grid, empty on a rank away
    // from it
    const CartesianPartition<2>::Box layer = elements.owned_box_on({k, side});
    const LinearForm<2> of_space(space, quadrature, {k, side}, terms);
    const LinearForm<2> of_basis(TensorBSpline<2>(bsplines), layer.begin,
                                 layer.end, quadrature, {k, side}, terms);
    const LinearForm<2> on_elements(space, quadrature, terms);

    // Both tabulate alike, so their values are equal to the last bit
    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd vector;
    Eigen::VectorXd expected_vector;
    int same_points = 1;
    int same_vectors = 1;
    int num_faces = 0;

    // Loop over the elements e_1 of the layer along direction 1
    for (int e_1 = layer.begin[1]; e_1 < layer.end[1]; ++e_1) {
        // Loop over the elements e_0 of the layer along direction 0
        for (int e_0 = layer.begin[0]; e_0 < layer.end[0]; ++e_0) {
            of_space.points_on({e_0, e_1}, points);
            of_basis.points_on({e_0, e_1}, expected_points);

            if (points.rows() != expected_points.rows()
                || points.cols() != expected_points.cols()
                || points != expected_points) {
                same_points = 0;
            }

            values.resize(expected_points.cols(), of_basis.num_terms());
            sources_at(expected_points, values);

            of_space.vector_on({e_0, e_1}, values, workspace, vector);
            of_basis.vector_on({e_0, e_1}, values, workspace, expected_vector);

            if (vector.size() != expected_vector.size()
                || vector != expected_vector) {
                same_vectors = 0;
            }

            ++num_faces;
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    MPI_Allreduce(MPI_IN_PLACE, &same_points, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &same_vectors, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &num_faces, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    // A form remembers its face, and a form on elements has none
    REQUIRE(of_space.face().has_value());
    REQUIRE(of_space.face()->direction == k);
    REQUIRE(of_space.face()->side == side);
    REQUIRE(!on_elements.face().has_value());

    // The ranks hold together every element on the face
    REQUIRE(num_faces == (k == 0 ? 3 : 8));
    REQUIRE(same_points == 1);
    REQUIRE(same_vectors == 1);
}

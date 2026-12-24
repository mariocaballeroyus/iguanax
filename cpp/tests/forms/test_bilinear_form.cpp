/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/bilinear_form.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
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
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>

using Catch::Matchers::WithinRel;
using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::Face;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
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

/// @brief Test bases of degrees 2, 3 and 1 on 4, 3 and 2 elements of
///        unequal lengths, the first with double knots
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, 2),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, 1),
            basis_over(1, {0.0, 0.5, 1.5}, 1)};
}

/// @brief Trial bases on the same elements, of other degrees and continuity
///        in every direction: 3, 2 and 2, the second with double knots
std::array<BSpline, 3> trial_bases()
{
    return {basis_over(3, {0.0, 0.5, 1.5, 2.0, 3.0}, 1),
            basis_over(2, {-1.0, 0.0, 0.25, 2.0}, 2),
            basis_over(2, {0.0, 0.5, 1.5}, 1)};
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

/// @brief Terms on a face normal to direction k that tell the test
///        functions from the trial ones, the normal from the directions
///        along the face, and each term from the others. With l a direction
///        along the face, their orders (test; trial) are (0; e_k), (0; 0),
///        (0; e_l), (e_k; 0), (e_k + e_l; e_k) and (e_k; e_l), each with a
///        constant of its own. In one direction the order along the face
///        becomes a second order along k: (0; 2 e_k), (2 e_k; e_k) and
///        (e_k; 2 e_k)
template<int d> std::vector<BilinearTerm<d>> terms_on(int k)
{
    std::vector<BilinearTerm<d>> terms(6, BilinearTerm<d>{{}, {}, 0.0});

    // A direction along the face and the order taken along it, or in one
    // direction the normal again and the second order
    const int l = (k + 1) % d;
    const int along = d == 1 ? 2 : 1;

    terms[0].trial_orders[k] = 1;
    terms[0].constant = -2.5;

    terms[1].constant = 0.75;

    terms[2].trial_orders[l] = along;
    terms[2].constant = 3.0;

    terms[3].test_orders[k] = 1;
    terms[3].constant = -1.5;

    terms[4].test_orders[k] = 1;
    terms[4].test_orders[l] += 1;
    terms[4].trial_orders[k] = 1;
    terms[4].constant = 0.5;

    terms[5].test_orders[k] = 1;
    terms[5].trial_orders[l] = along;
    terms[5].constant = 2.0;

    return terms;
}

/// @brief Coefficients of some terms at points: a different function for
///        each term, none a product of functions of one coordinate
void coefficients_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    // Loop over the terms t
    for (Eigen::Index t = 0; t < values.cols(); ++t) {
        // Loop over the points q
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            double phase = 0.3 + static_cast<double>(t);

            // Loop over the coordinates k of the point
            for (Eigen::Index k = 0; k < points.rows(); ++k) {
                phase += static_cast<double>(k + 1) * points(k, q);
            }

            values(q, t) = 1.5 + std::cos(phase);
        }
    }
}

/// @brief Matrix of some terms on a face of an element, from the
///        derivatives of both bases at the points of the face: those of the
///        rule along the face, and across it the end of the element, the
///        knot itself, with the weight one. It gives those points too
template<int d>
Eigen::MatrixXd dense_face_matrix(const TensorBSpline<d>& test,
                                  const TensorBSpline<d>& trial,
                                  const Quadrature<d>& quadrature,
                                  const Face& face,
                                  const std::vector<BilinearTerm<d>>& terms,
                                  const std::array<int, d>& element,
                                  const Eigen::MatrixXd& values,
                                  Eigen::MatrixXd& points)
{
    const std::array<std::array<double, d>, 2> corners =
        corners_of<d>(test, element);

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
    typename TensorBSpline<d>::DerivativeFactors test_factors;
    typename TensorBSpline<d>::DerivativeFactors trial_factors;
    typename TensorBSpline<d>::Hessians hessians;
    test.hessians_on(element, grid, test_factors, hessians);
    trial.hessians_on(element, grid, trial_factors, hessians);

    Eigen::MatrixXd weights;
    Eigen::MatrixXd test_table;
    Eigen::MatrixXd trial_table;
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(test.num_active(), trial.num_active());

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
        const std::array<int, d>& beta = terms[t].trial_orders;

        // D^alpha N_r(u_q) and D^beta M_s(u_q), of sizes
        // (num_test,num_points) and (num_trial,num_points)
        if constexpr (d == 1) {
            kronecker_product<1>({test_factors[0][alpha[0]]}, test_table);
            kronecker_product<1>({trial_factors[0][beta[0]]}, trial_table);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>(
                {test_factors[0][alpha[0]], test_factors[1][alpha[1]]},
                test_table);
            kronecker_product<2>(
                {trial_factors[0][beta[0]], trial_factors[1][beta[1]]},
                trial_table);
        }
        else {
            kronecker_product<3>({test_factors[0][alpha[0]],
                                  test_factors[1][alpha[1]],
                                  test_factors[2][alpha[2]]},
                                 test_table);
            kronecker_product<3>({trial_factors[0][beta[0]],
                                  trial_factors[1][beta[1]],
                                  trial_factors[2][beta[2]]},
                                 trial_table);
        }

        // c sum_{q} v_q kappa(u_q) D^alpha N_r(u_q) D^beta M_s(u_q)
        const Eigen::VectorXd scale = terms[t].constant
                                      * weights.col(0).cwiseProduct(values.col(
                                          static_cast<Eigen::Index>(t)));

        matrix += test_table * scale.asDiagonal() * trial_table.transpose();
    }

    return matrix;
}

/// @brief Largest differences, over the elements of a box, between a form
///        on a face and what the rule and the bases give: in the points of
///        the faces, and in their matrices, relative to their largest entry
template<int d>
std::array<double, 2> face_errors(const std::array<BSpline, d>& test_bsplines,
                                  const std::array<BSpline, d>& trial_bsplines,
                                  const std::array<GaussLegendre, d>& rules,
                                  const std::array<int, d>& begin,
                                  const std::array<int, d>& end,
                                  const Face& face,
                                  const std::vector<BilinearTerm<d>>& terms)
{
    const TensorBSpline<d> test(test_bsplines);
    const TensorBSpline<d> trial(trial_bsplines);
    const Quadrature<d> quadrature(rules);
    const BilinearForm<d> form(test, trial, begin, end, quadrature, face,
                               terms);

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        sizes[k] = end[k] - begin[k];
        num_elements *= sizes[k];
    }

    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;

    double points_error = 0.0;
    double matrix_error = 0.0;
    double largest = 0.0;

    // Loop over the elements n of the box
    for (int n = 0; n < num_elements; ++n) {
        std::array<int, d> element = multi_index<d>(n, sizes);

        // Loop over the directions k of the element
        for (int k = 0; k < d; ++k) {
            element[k] += begin[k];
        }

        form.points_on(element, points);

        // The coefficients at the points of the form, which the matrix of
        // the rule and the bases takes as well
        values.resize(points.cols(), form.num_terms());
        coefficients_at(points, values);
        form.matrix_on(element, values, workspace, matrix);

        const Eigen::MatrixXd dense =
            dense_face_matrix<d>(test, trial, quadrature, face, terms, element,
                                 values, expected_points);

        if (points.rows() != expected_points.rows()
            || points.cols() != expected_points.cols()
            || matrix.rows() != dense.rows() || matrix.cols() != dense.cols()) {
            return {1.0, 1.0};
        }

        points_error = std::max(
            points_error, (points - expected_points).cwiseAbs().maxCoeff());
        matrix_error =
            std::max(matrix_error, (matrix - dense).cwiseAbs().maxCoeff());
        largest = std::max(largest, dense.cwiseAbs().maxCoeff());
    }

    return {points_error, matrix_error / largest};
}

} // namespace

TEST_CASE("The matrix of a form on a face adds up its coefficients by the "
          "derivatives of both bases at the points of the face",
          "[bilinear_form]")
{
    // Test and trial bases of other degrees and continuity in every
    // direction, with rules of 3, 4 and 2 points. Direction 0 has knots at
    // unequal distances, double for the test functions, so that the
    // derivatives across a face differ from one side of a knot to the other
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<GaussLegendre, 3> rule = rules();

    // Both sides of the elements
    const Side side = GENERATE(Side::lower, Side::upper);

    SECTION("In one direction")
    {
        // The face is a point: the matrix is the values and the
        // derivatives of the test functions at the end of the element by
        // those of the trial functions
        const std::array<double, 2> errors =
            face_errors<1>({test[0]}, {trial[0]}, {rule[0]}, {0}, {4},
                           {0, side}, terms_on<1>(0));

        CAPTURE(side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        // Across the face and along it, on a box that starts at other
        // elements than the first
        const int k = GENERATE(0, 1);
        const std::array<double, 2> errors = face_errors<2>(
            {test[0], test[1]}, {trial[0], trial[1]}, {rule[0], rule[1]},
            {1, 1}, {4, 3}, {k, side}, terms_on<2>(k));

        CAPTURE(k, side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // The normal is the first direction, the middle one or the last,
        // on a box inside
        const int k = GENERATE(0, 1, 2);
        const std::array<double, 2> errors = face_errors<3>(
            test, trial, rule, {1, 1, 1}, {3, 3, 2}, {k, side}, terms_on<3>(k));

        CAPTURE(k, side == Side::upper);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("A form on a face holds the orders of its test functions and of "
          "its trial ones, in every direction",
          "[bilinear_form]")
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<GaussLegendre, 3> rule = rules();

    // A single term with one derivative: of the test functions or of the
    // trial ones, across the face or along it. The form must hold that
    // order for both bases, or it would read the values of another element
    const int k = GENERATE(0, 1);
    const int derived = GENERATE(0, 1);
    const bool of_test = GENERATE(false, true);
    CAPTURE(k, derived, of_test);

    BilinearTerm<2> term{{}, {}, 1.25};

    if (of_test) {
        term.test_orders[derived] = 1;
    }
    else {
        term.trial_orders[derived] = 1;
    }

    // A box of several elements in both directions
    const std::array<double, 2> errors = face_errors<2>(
        {test[0], test[1]}, {trial[0], trial[1]}, {rule[0], rule[1]}, {0, 0},
        {4, 3}, {k, Side::upper}, {term});

    REQUIRE(errors[0] <= tolerance);
    REQUIRE(errors[1] <= tolerance);
}

TEST_CASE("The matrix of a face with more points than one product of its "
          "tables takes is that of the rule and the bases",
          "[bilinear_form]")
{
    // Degree 6 in three directions on one element, with 7 points per
    // direction: 343 test functions and 49 points on a face. A product of
    // the tables takes fewer points than that at once, so that it needs no
    // allocation, and the face takes two of them
    const std::vector<double> ends_0{0.0, 1.3};
    const std::vector<double> ends_1{-0.5, 0.25};
    const std::vector<double> ends_2{2.0, 2.5};
    const std::array<BSpline, 3> test{basis_over(6, ends_0, 1),
                                      basis_over(6, ends_1, 1),
                                      basis_over(6, ends_2, 1)};
    const std::array<BSpline, 3> trial{basis_over(6, ends_0, 1),
                                       basis_over(5, ends_1, 1),
                                       basis_over(6, ends_2, 1)};
    const GaussLegendre rule(7);

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    // The premise: one product takes fewer points than a face has
    REQUIRE(
        static_cast<Eigen::Index>(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double))
            / 343
        < 49);

    const std::array<double, 2> errors =
        face_errors<3>(test, trial, {rule, rule, rule}, {0, 0, 0}, {1, 1, 1},
                       {k, side}, terms_on<3>(k));

    REQUIRE(errors[0] <= tolerance);
    REQUIRE(errors[1] <= tolerance);
}

TEST_CASE("The point of a face is the knot itself, where the row and the "
          "column of the functions that vanish are exactly zero",
          "[bilinear_form]")
{
    // Elements whose start plus their length is not their end, in floating
    // point
    const auto [a, b] = GENERATE(std::pair<double, double>{0.1, 0.45},
                                 std::pair<double, double>{0.2, 0.85});
    CAPTURE(a, b);
    REQUIRE(a + (b - a) != b);

    // Test functions of degree 1 and trial ones of degree 2 on the
    // elements [a, b] and [b, 1]
    const TensorBSpline<1> test({basis_over(1, {a, b, 1.0}, 1)});
    const TensorBSpline<1> trial({basis_over(2, {a, b, 1.0}, 1)});
    const Quadrature<1> quadrature({GaussLegendre(2)});
    const BilinearForm<1> form(test, trial, {0}, {2}, quadrature,
                               {0, Side::upper}, {{{0}, {0}, 1.0}});

    const Eigen::MatrixXd one = Eigen::MatrixXd::Ones(1, 1);
    Eigen::MatrixXd point;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;

    // The first element ends at b, where its first test function and its
    // first trial function vanish
    form.points_on({0}, point);
    form.matrix_on({0}, one, workspace, matrix);

    REQUIRE(point.rows() == 1);
    REQUIRE(point.cols() == 1);
    REQUIRE(point(0, 0) == b);
    REQUIRE(matrix.rows() == 2);
    REQUIRE(matrix.cols() == 3);
    REQUIRE(matrix.row(0).cwiseAbs().maxCoeff() == 0.0);
    REQUIRE(matrix.col(0).cwiseAbs().maxCoeff() == 0.0);
    REQUIRE(matrix(1, 1) > 0.0);
    REQUIRE(matrix(1, 2) > 0.0);
    REQUIRE_THAT(matrix.sum(), WithinRel(1.0, tolerance));
}

TEST_CASE("With coefficients of one, the matrix of a term on a face is the "
          "Kronecker product of the matrices of its directions",
          "[bilinear_form]")
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<GaussLegendre, 3> rule = rules();

    // An element inside the box, of lengths 1, 0.25 and 1
    const std::array<int, 3> element{1, 1, 1};

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    // A term with a derivative of the test functions across the face and
    // one of the trial functions along it
    const int along = (k + 1) % 3;
    BilinearTerm<3> term{{}, {}, -1.75};
    term.test_orders[k] = 1;
    term.trial_orders[along] = 1;

    const BilinearForm<3> form(TensorBSpline<3>(test), TensorBSpline<3>(trial),
                               {0, 0, 0}, {4, 3, 2}, Quadrature<3>(rule),
                               {k, side}, {term});

    Eigen::MatrixXd points;
    form.points_on(element, points);

    const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(points.cols(), 1);
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;
    form.matrix_on(element, ones, workspace, matrix);

    // The matrix of each direction: along the face, the integrals over the
    // element as a separable form gives them, and across it the values at
    // the knot of the test functions by those of the trial ones
    std::array<Eigen::MatrixXd, 3> matrix_of;
    Eigen::MatrixXd scratch;

    // Loop over the directions l
    for (int l = 0; l < 3; ++l) {
        if (l != k) {
            const SeparableBilinearForm<1> integrals(
                TensorBSpline<1>({test[l]}), TensorBSpline<1>({trial[l]}),
                {element[l]}, {element[l] + 1}, Quadrature<1>({rule[l]}),
                {{{term.test_orders[l]}, {term.trial_orders[l]}, 1.0}});

            integrals.matrix_on({element[l]}, scratch, matrix_of[l]);
        }
        else {
            const KnotVector& knot_vector = test[l].knot_vector();
            const int span = knot_vector.element_span(element[l]);
            const double knot =
                knot_vector.knots()[side == Side::lower ? span : span + 1];

            std::vector<Eigen::MatrixXd> test_derivatives(2);
            std::vector<Eigen::MatrixXd> trial_derivatives(2);
            test[l].derivatives_on(element[l], {&knot, 1}, test_derivatives);
            trial[l].derivatives_on(element[l], {&knot, 1}, trial_derivatives);

            matrix_of[l] =
                test_derivatives[term.test_orders[l]]
                * trial_derivatives[term.trial_orders[l]].transpose();
        }
    }

    Eigen::MatrixXd expected;
    kronecker_product<3>({matrix_of[0], matrix_of[1], matrix_of[2]}, expected);
    expected *= term.constant;

    REQUIRE(matrix.rows() == expected.rows());
    REQUIRE(matrix.cols() == expected.cols());
    REQUIRE(expected.cwiseAbs().maxCoeff() > 1e-3);
    REQUIRE((matrix - expected).cwiseAbs().maxCoeff()
            <= tolerance * expected.cwiseAbs().maxCoeff());
}

TEST_CASE("Exchanging the bases and the orders of a form on a face "
          "transposes its matrix",
          "[bilinear_form]")
{
    const TensorBSpline<3> test(test_bases());
    const TensorBSpline<3> trial(trial_bases());
    const Quadrature<3> quadrature(rules());
    const std::array<int, 3> element{1, 1, 1};

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    const std::vector<BilinearTerm<3>> terms = terms_on<3>(k);
    std::vector<BilinearTerm<3>> exchanged = terms;

    for (BilinearTerm<3>& term : exchanged) {
        std::swap(term.test_orders, term.trial_orders);
    }

    const BilinearForm<3> form(test, trial, {0, 0, 0}, {4, 3, 2}, quadrature,
                               {k, side}, terms);
    const BilinearForm<3> transposed(trial, test, {0, 0, 0}, {4, 3, 2},
                                     quadrature, {k, side}, exchanged);

    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd matrix_of_transposed;

    form.points_on(element, points);
    values.resize(points.cols(), form.num_terms());
    coefficients_at(points, values);

    form.matrix_on(element, values, workspace, matrix);
    transposed.matrix_on(element, values, workspace, matrix_of_transposed);

    // The weights go with the test functions in one and with the trial ones
    // in the other, so the two agree up to round-off
    REQUIRE(matrix.rows() == matrix_of_transposed.cols());
    REQUIRE(matrix.cols() == matrix_of_transposed.rows());
    REQUIRE(matrix.rows() != matrix.cols());
    REQUIRE((matrix - matrix_of_transposed.transpose()).cwiseAbs().maxCoeff()
            <= tolerance * matrix.cwiseAbs().maxCoeff());
}

TEST_CASE("The term of orders zero of a form on a face adds up to the "
          "integral of its coefficient over the face",
          "[bilinear_form]")
{
    const TensorBSpline<3> test(test_bases());
    const TensorBSpline<3> trial(trial_bases());
    const Quadrature<3> quadrature(rules());

    // An element of lengths 0.5, 0.25 and 0.5
    const std::array<int, 3> element{0, 1, 0};
    const std::array<std::array<double, 3>, 2> corners =
        corners_of<3>(test, element);

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    const BilinearForm<3> form(test, trial, {0, 0, 0}, {4, 3, 2}, quadrature,
                               {k, side}, {{{0, 0, 0}, {0, 0, 0}, 1.0}});

    // The coefficient kappa(u) = 2 + u_0 + u_1 + u_2, which the rule
    // integrates exactly
    Eigen::MatrixXd points;
    form.points_on(element, points);

    const Eigen::MatrixXd values =
        (points.colwise().sum().array() + 2.0).matrix().transpose();
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;
    form.matrix_on(element, values, workspace, matrix);

    // Its integral is the measure of the face, the product of the lengths
    // along it, by its value at the centre of the face
    double measure = 1.0;
    double at_centre = 2.0;

    for (int l = 0; l < 3; ++l) {
        if (l != k) {
            measure *= corners[1][l] - corners[0][l];
            at_centre += 0.5 * (corners[0][l] + corners[1][l]);
        }
        else {
            at_centre += corners[side == Side::lower ? 0 : 1][l];
        }
    }

    // Both bases add up to one, so the entries add up to that integral
    REQUIRE(matrix.rows() == test.num_active());
    REQUIRE(matrix.cols() == trial.num_active());
    REQUIRE_THAT(matrix.sum(), WithinRel(measure * at_centre, tolerance));
}

TEST_CASE("The form of two spaces on a face is the form of their bases on "
          "the elements of the rank that touch the face",
          "[bilinear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // 8 x 3 elements of unequal lengths, cut among the ranks along the
    // first direction: from 3 ranks on, some rank touches neither face of
    // that direction. Degrees 2 and 3 for the test functions, 3 and 2 for
    // the trial ones
    const std::vector<double> breakpoints_0{0.0,  0.5, 1.5, 2.0, 3.0,
                                            3.25, 4.0, 6.0, 7.0};
    const std::vector<double> breakpoints_1{-1.0, 0.0, 0.25, 2.0};
    const std::array<BSpline, 2> test{basis_over(2, breakpoints_0, 2),
                                      basis_over(3, breakpoints_1, 1)};
    const std::array<BSpline, 2> trial{basis_over(3, breakpoints_0, 1),
                                       basis_over(2, breakpoints_1, 2)};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(4)});

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const FunctionSpace<2> test_space(
        {test[0].knot_vector(), test[1].knot_vector()}, elements);
    const FunctionSpace<2> trial_space(
        {trial[0].knot_vector(), trial[1].knot_vector()}, elements);

    const int k = GENERATE(0, 1);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    const std::vector<BilinearTerm<2>> terms = terms_on<2>(k);

    // The form of the spaces, and that of bases built apart on the layer
    // of elements of the rank on the face of the grid, empty on a rank away
    // from it
    const CartesianPartition<2>::Box layer = elements.owned_box_on({k, side});
    const BilinearForm<2> of_spaces(test_space, trial_space, quadrature,
                                    {k, side}, terms);
    const BilinearForm<2> of_bases(TensorBSpline<2>(test),
                                   TensorBSpline<2>(trial), layer.begin,
                                   layer.end, quadrature, {k, side}, terms);

    // Both tabulate alike, so their values are equal to the last bit
    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd expected_matrix;
    int same_points = 1;
    int same_matrices = 1;
    int num_faces = 0;

    // Loop over the elements e_1 of the layer along direction 1
    for (int e_1 = layer.begin[1]; e_1 < layer.end[1]; ++e_1) {
        // Loop over the elements e_0 of the layer along direction 0
        for (int e_0 = layer.begin[0]; e_0 < layer.end[0]; ++e_0) {
            of_spaces.points_on({e_0, e_1}, points);
            of_bases.points_on({e_0, e_1}, expected_points);

            if (points.rows() != expected_points.rows()
                || points.cols() != expected_points.cols()
                || points != expected_points) {
                same_points = 0;
            }

            values.resize(expected_points.cols(), of_bases.num_terms());
            coefficients_at(expected_points, values);

            of_spaces.matrix_on({e_0, e_1}, values, workspace, matrix);
            of_bases.matrix_on({e_0, e_1}, values, workspace, expected_matrix);

            if (matrix.rows() != expected_matrix.rows()
                || matrix.cols() != expected_matrix.cols()
                || matrix != expected_matrix) {
                same_matrices = 0;
            }

            ++num_faces;
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    MPI_Allreduce(MPI_IN_PLACE, &same_points, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &same_matrices, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &num_faces, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    // A form remembers its face and its terms
    REQUIRE(of_spaces.face().direction == k);
    REQUIRE(of_spaces.face().side == side);
    REQUIRE(of_spaces.num_terms() == 6);

    // The ranks hold together every element on the face
    REQUIRE(num_faces == (k == 0 ? 3 : 8));
    REQUIRE(same_points == 1);
    REQUIRE(same_matrices == 1);
}

TEST_CASE("The form on a face of two spaces on other elements is refused",
          "[bilinear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // A test space on 8 x 3 elements, and trial spaces with a breakpoint
    // of the first direction moved, or with an element less in the second
    const std::vector<double> breakpoints_0{0.0,  0.5, 1.5, 2.0, 3.0,
                                            3.25, 4.0, 6.0, 7.0};
    const std::vector<double> moved_0{0.0,  0.5, 1.5, 2.25, 3.0,
                                      3.25, 4.0, 6.0, 7.0};
    const std::vector<double> breakpoints_1{-1.0, 0.0, 0.25, 2.0};
    const std::vector<double> fewer_1{-1.0, 0.0, 2.0};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(4)});
    const std::vector<BilinearTerm<2>> terms{{{0, 0}, {0, 0}, 1.0}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const CartesianPartition<2> fewer_elements(MPI_COMM_WORLD, {8, 2},
                                               {size, 1});
    const FunctionSpace<2> test({basis_over(2, breakpoints_0, 2).knot_vector(),
                                 basis_over(3, breakpoints_1, 1).knot_vector()},
                                elements);
    const FunctionSpace<2> same({basis_over(3, breakpoints_0, 1).knot_vector(),
                                 basis_over(2, breakpoints_1, 2).knot_vector()},
                                elements);
    const FunctionSpace<2> moved(
        {basis_over(3, moved_0, 1).knot_vector(),
         basis_over(2, breakpoints_1, 2).knot_vector()},
        elements);
    const FunctionSpace<2> fewer({basis_over(3, breakpoints_0, 1).knot_vector(),
                                  basis_over(2, fewer_1, 2).knot_vector()},
                                 fewer_elements);

    const Face face{1, Side::upper};

    // The elements of the spaces are the same on every rank, so all the
    // ranks throw alike, before anything is tabulated
    REQUIRE_NOTHROW(BilinearForm<2>(test, same, quadrature, face, terms));
    REQUIRE_THROWS_AS(BilinearForm<2>(test, moved, quadrature, face, terms),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(BilinearForm<2>(test, fewer, quadrature, face, terms),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(BilinearForm<2>(fewer, test, quadrature, face, terms),
                      std::invalid_argument);
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/skeleton_bilinear_form.hpp>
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
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::Quadrature;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Basis of a degree over given breakpoints, each interior one
///        repeated its own number of times
BSpline basis_over(int degree,
                   const std::vector<double>& breakpoints,
                   const std::vector<int>& multiplicities)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicities[b - 1], breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Test bases of degrees 2, 3 and 1 on 4, 3 and 2 elements of
///        unequal lengths. The knots of the first are double, simple and
///        triple, so that its faces have two, one and three functions that
///        the element after alone has, the last ones with none in common
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, {2, 1, 3}),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, {1, 1}),
            basis_over(1, {0.0, 0.5, 1.5}, {1})};
}

/// @brief Trial bases on the same elements, of other degrees and continuity
///        in every direction: 3, 2 and 2, with a double knot in the first
///        two
std::array<BSpline, 3> trial_bases()
{
    return {basis_over(3, {0.0, 0.5, 1.5, 2.0, 3.0}, {1, 2, 1}),
            basis_over(2, {-1.0, 0.0, 0.25, 2.0}, {2, 1}),
            basis_over(2, {0.0, 0.5, 1.5}, {1})};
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

/// @brief Terms on the faces normal to direction k that take the two
///        functions from every pair of sides, and tell the test functions
///        from the trial ones, the normal from the directions along the
///        face, and each term from the others. With l a direction along the
///        face, their sides and orders (test; trial) are (lower, 0; upper,
///        e_k), (upper, 0; lower, 0), (lower, 0; lower, e_l), (upper, e_k;
///        upper, 0), (upper, e_k + e_l; lower, e_k) and (lower, e_k; upper,
///        e_l), each with a constant of its own. In one direction the order
///        along the face becomes a second order along k
template<int d> std::vector<SkeletonBilinearTerm<d>> terms_on(int k)
{
    std::vector<SkeletonBilinearTerm<d>> terms(
        6, SkeletonBilinearTerm<d>{Side::lower, {}, Side::lower, {}, 0.0});

    // A direction along the face and the order taken along it, or in one
    // direction the normal again and the second order
    const int l = (k + 1) % d;
    const int along = d == 1 ? 2 : 1;

    terms[0].trial_side = Side::upper;
    terms[0].trial_orders[k] = 1;
    terms[0].constant = -2.5;

    terms[1].test_side = Side::upper;
    terms[1].constant = 0.75;

    terms[2].trial_orders[l] = along;
    terms[2].constant = 3.0;

    terms[3].test_side = Side::upper;
    terms[3].test_orders[k] = 1;
    terms[3].trial_side = Side::upper;
    terms[3].constant = -1.5;

    terms[4].test_side = Side::upper;
    terms[4].test_orders[k] = 1;
    terms[4].test_orders[l] += 1;
    terms[4].trial_orders[k] = 1;
    terms[4].constant = 0.5;

    terms[5].test_orders[k] = 1;
    terms[5].trial_side = Side::upper;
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

/// @brief Matrix of some terms on the face after an element along direction
///        k, from the derivatives of both bases at the points of the face:
///        those of the rule along the face, and across it the knot where
///        the element ends, with the weight one. Each basis is evaluated
///        there on the element and on the one after it, and each function
///        of a term is taken from the element of its side. The rows and the
///        columns are the functions of the face: those of the element and
///        then, along k, those that the element after alone has. It gives
///        the points too
template<int d>
Eigen::MatrixXd dense_face_matrix(
    const TensorBSpline<d>& test,
    const TensorBSpline<d>& trial,
    const Quadrature<d>& quadrature,
    int k,
    const std::vector<SkeletonBilinearTerm<d>>& terms,
    const std::array<int, d>& element,
    const Eigen::MatrixXd& values,
    Eigen::MatrixXd& points)
{
    // Points and weights of each direction
    std::array<Eigen::MatrixXd, d> points_of;
    std::array<Eigen::MatrixXd, d> weights_of;
    std::array<int, d> num_points_of;
    typename TensorBSpline<d>::PointGrid grid;
    int num_points = 1;

    for (int l = 0; l < d; ++l) {
        const KnotVector& knot_vector = test.bspline(l).knot_vector();
        const int span = knot_vector.element_span(element[l]);
        const double start = knot_vector.knots()[span];
        const double end = knot_vector.knots()[span + 1];

        if (l == k) {
            points_of[l] = Eigen::MatrixXd::Constant(1, 1, end);
            weights_of[l] = Eigen::MatrixXd::Ones(1, 1);
        }
        else {
            const Quadrature<1> rule({quadrature.rule(l)});
            Eigen::VectorXd weights;

            rule.map_to({start}, {end}, points_of[l], weights);
            weights_of[l] = weights;
        }

        grid[l] = {points_of[l].data(),
                   static_cast<std::size_t>(points_of[l].cols())};
        num_points_of[l] = static_cast<int>(points_of[l].cols());
        num_points *= num_points_of[l];
    }

    // Points of the face, with direction 0 fastest
    points.resize(d, num_points);

    // Loop over the points q of the face
    for (int q = 0; q < num_points; ++q) {
        const std::array<int, d> point = multi_index<d>(q, num_points_of);

        // Loop over the coordinates l of the point
        for (int l = 0; l < d; ++l) {
            points(l, q) = points_of[l](0, point[l]);
        }
    }

    // Derivatives of orders 0 to 2 of the functions of each direction, on
    // the element before the face and on the one after it
    std::array<int, d> after = element;
    ++after[k];

    std::array<typename TensorBSpline<d>::DerivativeFactors, 2> test_factors;
    std::array<typename TensorBSpline<d>::DerivativeFactors, 2> trial_factors;
    typename TensorBSpline<d>::Hessians hessians;
    test.hessians_on(element, grid, test_factors[0], hessians);
    test.hessians_on(after, grid, test_factors[1], hessians);
    trial.hessians_on(element, grid, trial_factors[0], hessians);
    trial.hessians_on(after, grid, trial_factors[1], hessians);

    // Functions of an element in each direction, those that the element
    // after alone has along k, and functions of the face
    const KnotVector& test_knots = test.bspline(k).knot_vector();
    const KnotVector& trial_knots = trial.bspline(k).knot_vector();
    const int test_new = test_knots.first_active(element[k] + 1)
                         - test_knots.first_active(element[k]);
    const int trial_new = trial_knots.first_active(element[k] + 1)
                          - trial_knots.first_active(element[k]);
    std::array<int, d> test_active;
    std::array<int, d> trial_active;
    std::array<int, d> test_across;
    std::array<int, d> trial_across;
    int num_test_across = 1;
    int num_trial_across = 1;

    for (int l = 0; l < d; ++l) {
        test_active[l] = test.bspline(l).knot_vector().num_active();
        trial_active[l] = trial.bspline(l).knot_vector().num_active();
        test_across[l] = test_active[l] + (l == k ? test_new : 0);
        trial_across[l] = trial_active[l] + (l == k ? trial_new : 0);
        num_test_across *= test_across[l];
        num_trial_across *= trial_across[l];
    }

    Eigen::MatrixXd weights;
    Eigen::MatrixXd test_table;
    Eigen::MatrixXd trial_table;
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(num_test_across, num_trial_across);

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
        const int s = terms[t].test_side == Side::lower ? 0 : 1;
        const int u = terms[t].trial_side == Side::lower ? 0 : 1;

        // D^alpha N_r(u_q) and D^beta M_s(u_q) on the element of each
        // side, of sizes (num_test,num_points) and (num_trial,num_points)
        if constexpr (d == 1) {
            kronecker_product<1>({test_factors[s][0][alpha[0]]}, test_table);
            kronecker_product<1>({trial_factors[u][0][beta[0]]}, trial_table);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>(
                {test_factors[s][0][alpha[0]], test_factors[s][1][alpha[1]]},
                test_table);
            kronecker_product<2>(
                {trial_factors[u][0][beta[0]], trial_factors[u][1][beta[1]]},
                trial_table);
        }
        else {
            kronecker_product<3>({test_factors[s][0][alpha[0]],
                                  test_factors[s][1][alpha[1]],
                                  test_factors[s][2][alpha[2]]},
                                 test_table);
            kronecker_product<3>({trial_factors[u][0][beta[0]],
                                  trial_factors[u][1][beta[1]],
                                  trial_factors[u][2][beta[2]]},
                                 trial_table);
        }

        // c sum_{q} v_q kappa(u_q) D^alpha N_r(u_q) D^beta M_s(u_q), between
        // the functions of the two elements
        const Eigen::VectorXd scale = terms[t].constant
                                      * weights.col(0).cwiseProduct(values.col(
                                          static_cast<Eigen::Index>(t)));
        const Eigen::MatrixXd block =
            test_table * scale.asDiagonal() * trial_table.transpose();

        // Loop over the test functions r of the element of the side, and
        // over its trial functions c: each goes to its place among the
        // functions of the face, those of the element after starting later
        // along k
        for (int r = 0; r < block.rows(); ++r) {
            std::array<int, d> row = multi_index<d>(r, test_active);
            row[k] += s == 0 ? 0 : test_new;

            int row_across = 0;

            for (int l = d - 1; l >= 0; --l) {
                row_across = row_across * test_across[l] + row[l];
            }

            for (int c = 0; c < block.cols(); ++c) {
                std::array<int, d> column = multi_index<d>(c, trial_active);
                column[k] += u == 0 ? 0 : trial_new;

                int column_across = 0;

                for (int l = d - 1; l >= 0; --l) {
                    column_across = column_across * trial_across[l] + column[l];
                }

                matrix(row_across, column_across) += block(r, c);
            }
        }
    }

    return matrix;
}

/// @brief Largest differences, over the elements of a box, between a form
///        on the faces after them along direction k and what the rule and
///        the bases give: in the points of the faces, and in their
///        matrices, relative to their largest entry
template<int d>
std::array<double, 2> face_errors(
    const std::array<BSpline, d>& test_bsplines,
    const std::array<BSpline, d>& trial_bsplines,
    const std::array<GaussLegendre, d>& rules,
    const std::array<int, d>& begin,
    const std::array<int, d>& end,
    int k,
    const std::vector<SkeletonBilinearTerm<d>>& terms)
{
    const TensorBSpline<d> test(test_bsplines);
    const TensorBSpline<d> trial(trial_bsplines);
    const Quadrature<d> quadrature(rules);
    const SkeletonBilinearForm<d> form(test, trial, begin, end, quadrature, k,
                                       terms);

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int l = 0; l < d; ++l) {
        sizes[l] = end[l] - begin[l];
        num_elements *= sizes[l];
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

        // Loop over the directions l of the element
        for (int l = 0; l < d; ++l) {
            element[l] += begin[l];
        }

        form.points_on(element, points);

        // The coefficients at the points of the form, which the matrix of
        // the rule and the bases takes as well
        values.resize(points.cols(), form.num_terms());
        coefficients_at(points, values);
        form.matrix_on(element, values, workspace, matrix);

        const Eigen::MatrixXd dense =
            dense_face_matrix<d>(test, trial, quadrature, k, terms, element,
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

TEST_CASE("The matrix of a face between two elements adds up its "
          "coefficients by the derivatives of both bases at the points of "
          "the face, each taken from the element of its side",
          "[skeleton_bilinear_form]")
{
    // Test and trial bases of other degrees and continuity in every
    // direction, with rules of 3, 4 and 2 points. The knots of direction 0
    // have every multiplicity up to the degree plus one, so that the
    // faces across it have different numbers of functions
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<GaussLegendre, 3> rule = rules();

    SECTION("In one direction")
    {
        // The face is a point: the matrix is the values and the
        // derivatives of the test functions at the knot, from one element,
        // by those of the trial functions, from one element
        const std::array<double, 2> errors = face_errors<1>(
            {test[0]}, {trial[0]}, {rule[0]}, {0}, {3}, 0, terms_on<1>(0));

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        // Across the direction of the many multiplicities and along it,
        // on every face
        const int k = GENERATE(0, 1);
        const std::array<int, 2> end =
            k == 0 ? std::array<int, 2>{3, 3} : std::array<int, 2>{4, 2};
        const std::array<double, 2> errors =
            face_errors<2>({test[0], test[1]}, {trial[0], trial[1]},
                           {rule[0], rule[1]}, {0, 0}, end, k, terms_on<2>(k));

        CAPTURE(k);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // The normal is the first direction, the middle one or the last,
        // on a box that starts at other elements than the first where the
        // grid allows it
        const int k = GENERATE(0, 1, 2);
        const std::array<int, 3> begin =
            k == 0 ? std::array<int, 3>{1, 1, 0} : std::array<int, 3>{1, 0, 0};
        std::array<int, 3> end{4, 3, 2};
        --end[k];

        const std::array<double, 2> errors =
            face_errors<3>(test, trial, rule, begin, end, k, terms_on<3>(k));

        CAPTURE(k);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("A face has the functions of its two elements once each, and a "
          "function taken from a side is zero when the element of that side "
          "has it not",
          "[skeleton_bilinear_form]")
{
    // Degree 2 on four elements with a simple, a double and a triple knot:
    // the element after each face has one, two and three functions that
    // the one before has not. Degree 1 for the trial functions, with a
    // simple knot and two double ones
    const std::vector<double> breakpoints{0.0, 1.0, 2.5, 3.0, 4.5};
    const TensorBSpline<1> test({basis_over(2, breakpoints, {1, 2, 3})});
    const TensorBSpline<1> trial({basis_over(1, breakpoints, {1, 2, 2})});
    const Quadrature<1> quadrature({GaussLegendre(2)});
    const std::array<int, 3> num_test{4, 5, 6};
    const std::array<int, 3> num_trial{3, 4, 4};

    // The test function from one side and the trial function from the other
    const Side side = GENERATE(Side::lower, Side::upper);
    const Side other = side == Side::lower ? Side::upper : Side::lower;
    const SkeletonBilinearForm<1> form(test, trial, {0}, {3}, quadrature, 0,
                                       {{side, {0}, other, {1}, 1.0}});

    Eigen::MatrixXd points;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;

    // Loop over the faces, each after an element e
    for (int e = 0; e < 3; ++e) {
        form.points_on({e}, points);

        const Eigen::MatrixXd values = Eigen::MatrixXd::Ones(points.cols(), 1);

        form.matrix_on({e}, values, workspace, matrix);

        CAPTURE(e, side == Side::upper);
        REQUIRE(matrix.rows() == num_test[e]);
        REQUIRE(matrix.cols() == num_trial[e]);

        // The functions that the element after alone has are the last
        // ones, and those that the element before alone has the first
        const int test_new = num_test[e] - 3;
        const int trial_new = num_trial[e] - 2;

        if (side == Side::lower) {
            REQUIRE(matrix.bottomRows(test_new).cwiseAbs().maxCoeff() == 0.0);
            REQUIRE(matrix.leftCols(trial_new).cwiseAbs().maxCoeff() == 0.0);
        }
        else {
            REQUIRE(matrix.topRows(test_new).cwiseAbs().maxCoeff() == 0.0);
            REQUIRE(matrix.rightCols(trial_new).cwiseAbs().maxCoeff() == 0.0);
        }

        // The other rows and columns are not all zero
        REQUIRE(matrix.cwiseAbs().maxCoeff() > 0.0);
    }
}

TEST_CASE("In a smooth space a function taken from either side of a face "
          "has the same values, and the same derivatives below the degree",
          "[skeleton_bilinear_form]")
{
    // Degrees 3 and 2 with simple knots, on 4 x 3 elements of unequal
    // lengths: the derivatives of order below the degree are continuous
    const std::array<BSpline, 2> bases{
        basis_over(3, {0.0, 0.5, 1.5, 2.0, 3.0}, {1, 1, 1}),
        basis_over(2, {-1.0, 0.0, 0.25, 2.0}, {1, 1})};
    const TensorBSpline<2> basis(bases);
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(3)});

    const int k = GENERATE(0, 1);
    const int degree = k == 0 ? 3 : 2;
    std::array<int, 2> end{4, 3};
    --end[k];

    Eigen::MatrixXd points;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd jump;
    Eigen::MatrixXd one_side;

    // Loop over the orders of the derivative across the faces
    for (int order = 0; order <= degree; ++order) {
        std::array<int, 2> alpha{0, 0};
        alpha[k] = order;

        // The test function from the upper side, and minus the same from
        // the lower side: with coefficients of one, its jump
        const SkeletonBilinearForm<2> form(
            basis, basis, {0, 0}, end, quadrature, k,
            {{Side::upper, alpha, Side::lower, {0, 0}, 1.0},
             {Side::lower, alpha, Side::lower, {0, 0}, -1.0}});

        double largest_jump = 0.0;
        double largest_one_side = 0.0;

        // Loop over the elements e_1 and e_0 before the faces
        for (int e_1 = 0; e_1 < end[1]; ++e_1) {
            for (int e_0 = 0; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);

                Eigen::MatrixXd values =
                    Eigen::MatrixXd::Ones(points.cols(), 2);

                form.matrix_on({e_0, e_1}, values, workspace, jump);

                // The first term alone
                values.col(1).setZero();
                form.matrix_on({e_0, e_1}, values, workspace, one_side);

                largest_jump =
                    std::max(largest_jump, jump.cwiseAbs().maxCoeff());
                largest_one_side =
                    std::max(largest_one_side, one_side.cwiseAbs().maxCoeff());
            }
        }

        CAPTURE(k, order);
        REQUIRE(largest_one_side > 0.0);

        if (order < degree) {
            REQUIRE(largest_jump <= tolerance * largest_one_side);
        }
        else {
            // The derivative of the order of the degree jumps
            REQUIRE(largest_jump > 1e-3 * largest_one_side);
        }
    }
}

TEST_CASE("The matrix of a face between two elements with more points than "
          "one product of its tables takes is that of the rule and the bases",
          "[skeleton_bilinear_form]")
{
    // Degree 6 in three directions on two elements along the normal, with
    // 7 points per direction: 392 test functions and 49 points on a face.
    // A product of the tables takes fewer points than that at once, so
    // that it needs no allocation, and the face takes two of them
    const int k = GENERATE(0, 1, 2);
    CAPTURE(k);

    std::array<std::vector<double>, 3> breakpoints{
        std::vector<double>{0.0, 1.3}, std::vector<double>{-0.5, 0.25},
        std::vector<double>{2.0, 2.5}};
    breakpoints[k].push_back(breakpoints[k].back() + 0.75);

    std::array<std::vector<int>, 3> multiplicities;
    multiplicities[k] = {1};

    const std::array<BSpline, 3> test{
        basis_over(6, breakpoints[0], multiplicities[0]),
        basis_over(6, breakpoints[1], multiplicities[1]),
        basis_over(6, breakpoints[2], multiplicities[2])};
    const std::array<BSpline, 3> trial{
        basis_over(6, breakpoints[0], multiplicities[0]),
        basis_over(5, breakpoints[1], multiplicities[1]),
        basis_over(6, breakpoints[2], multiplicities[2])};
    const GaussLegendre rule(7);

    // The premise: one product takes fewer points than a face has
    REQUIRE(
        static_cast<Eigen::Index>(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double))
            / 392
        < 49);

    const std::array<double, 2> errors =
        face_errors<3>(test, trial, {rule, rule, rule}, {0, 0, 0}, {1, 1, 1}, k,
                       terms_on<3>(k));

    REQUIRE(errors[0] <= tolerance);
    REQUIRE(errors[1] <= tolerance);
}

TEST_CASE("A face of discontinuous functions, or of the largest degree, has "
          "more functions along its normal than an element of any degree",
          "[skeleton_bilinear_form]")
{
    // Two elements along the normal. Test functions of degree 5 that are
    // discontinuous at the knot, and trial functions of degree 10: 12 of
    // each on the face along its normal, by 11 of degree 10 along another
    // direction
    const std::vector<double> across{0.0, 1.0, 2.5};
    const std::vector<double> along{-0.5, 0.25};
    const BSpline broken = basis_over(5, across, {6});
    const BSpline highest = basis_over(10, across, {1});
    const BSpline highest_along = basis_over(10, along, {});
    const BSpline linear_along = basis_over(1, along, {});

    SECTION("In two directions")
    {
        const std::array<double, 2> errors =
            face_errors<2>({broken, highest_along}, {highest, linear_along},
                           {GaussLegendre(2), GaussLegendre(3)}, {0, 0}, {1, 1},
                           0, terms_on<2>(0));

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // The normal is the first direction or the second, whose factors
        // are the ones that come first in a product
        const int k = GENERATE(0, 1);
        const int l = 1 - k;
        std::array<BSpline, 3> test{linear_along, linear_along, linear_along};
        std::array<BSpline, 3> trial{linear_along, linear_along, linear_along};
        std::array<int, 3> end{1, 1, 1};

        test[k] = broken;
        test[l] = highest_along;
        trial[k] = highest;
        trial[l] = highest_along;

        const GaussLegendre rule(2);
        const std::array<double, 2> errors = face_errors<3>(
            test, trial, {rule, rule, rule}, {0, 0, 0}, end, k, terms_on<3>(k));

        CAPTURE(k);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("The form of two spaces on the faces between two elements is the "
          "form of their bases on the faces that belong to the rank",
          "[skeleton_bilinear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // 8 x 3 elements of unequal lengths, cut among the ranks along the
    // first direction, so that with 8 ranks the last one has no face
    // across it. Degrees 2 and 3 for the test functions, 3 and 2 for the
    // trial ones
    const std::vector<double> breakpoints_0{0.0,  0.5, 1.5, 2.0, 3.0,
                                            3.25, 4.0, 6.0, 7.0};
    const std::vector<double> breakpoints_1{-1.0, 0.0, 0.25, 2.0};
    const std::array<BSpline, 2> test{
        basis_over(2, breakpoints_0, {2, 1, 2, 1, 3, 1, 2}),
        basis_over(3, breakpoints_1, {1, 1})};
    const std::array<BSpline, 2> trial{
        basis_over(3, breakpoints_0, {1, 2, 1, 1, 1, 3, 1}),
        basis_over(2, breakpoints_1, {2, 1})};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(4)});

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const FunctionSpace<2> test_space(
        {test[0].knot_vector(), test[1].knot_vector()}, elements);
    const FunctionSpace<2> trial_space(
        {trial[0].knot_vector(), trial[1].knot_vector()}, elements);

    const int k = GENERATE(0, 1);
    CAPTURE(k);

    // The faces of the rank: after its elements that have one after them
    const CartesianPartition<2>::Box box = elements.owned_box_before(k);
    const SkeletonBilinearForm<2> of_spaces(test_space, trial_space, quadrature,
                                            k, terms_on<2>(k));
    const SkeletonBilinearForm<2> of_bases(
        TensorBSpline<2>(test), TensorBSpline<2>(trial), box.begin, box.end,
        quadrature, k, terms_on<2>(k));

    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd expected;
    int match = 1;
    int num_faces = 0;

    // Loop over the elements e_1 and e_0 before the faces of the rank
    for (int e_1 = box.begin[1]; e_1 < box.end[1]; ++e_1) {
        for (int e_0 = box.begin[0]; e_0 < box.end[0]; ++e_0) {
            of_spaces.points_on({e_0, e_1}, points);
            of_bases.points_on({e_0, e_1}, expected_points);

            values.resize(points.cols(), of_spaces.num_terms());
            coefficients_at(points, values);
            of_spaces.matrix_on({e_0, e_1}, values, workspace, matrix);
            of_bases.matrix_on({e_0, e_1}, values, workspace, expected);

            match = match && points == expected_points && matrix == expected;
            ++num_faces;
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    MPI_Allreduce(MPI_IN_PLACE, &match, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &num_faces, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    // Every face between two elements belongs to one rank
    REQUIRE(match == 1);
    REQUIRE(num_faces == (k == 0 ? 7 * 3 : 8 * 2));
}

TEST_CASE("The form on the faces between two elements of two spaces on other "
          "elements is refused",
          "[skeleton_bilinear_form]")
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
    const std::vector<int> simple_0(7, 1);
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(4)});
    const std::vector<SkeletonBilinearTerm<2>> terms{
        {Side::lower, {0, 0}, Side::upper, {0, 0}, 1.0}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const CartesianPartition<2> fewer_elements(MPI_COMM_WORLD, {8, 2},
                                               {size, 1});
    const FunctionSpace<2> test(
        {basis_over(2, breakpoints_0, simple_0).knot_vector(),
         basis_over(3, breakpoints_1, {1, 1}).knot_vector()},
        elements);
    const FunctionSpace<2> same(
        {basis_over(3, breakpoints_0, simple_0).knot_vector(),
         basis_over(2, breakpoints_1, {2, 1}).knot_vector()},
        elements);
    const FunctionSpace<2> moved(
        {basis_over(3, moved_0, simple_0).knot_vector(),
         basis_over(2, breakpoints_1, {2, 1}).knot_vector()},
        elements);
    const FunctionSpace<2> fewer(
        {basis_over(3, breakpoints_0, simple_0).knot_vector(),
         basis_over(2, fewer_1, {2}).knot_vector()},
        fewer_elements);

    // The elements of the spaces are the same on every rank, so all the
    // ranks throw alike, before anything is tabulated
    REQUIRE_NOTHROW(SkeletonBilinearForm<2>(test, same, quadrature, 0, terms));
    REQUIRE_THROWS_AS(
        SkeletonBilinearForm<2>(test, moved, quadrature, 0, terms),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        SkeletonBilinearForm<2>(test, fewer, quadrature, 1, terms),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        SkeletonBilinearForm<2>(fewer, test, quadrature, 1, terms),
        std::invalid_argument);
}

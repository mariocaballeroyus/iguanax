/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/skeleton_bilinear_form.hpp>
#include <iguanax/forms/skeleton_linear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
using iguanax::Quadrature;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonLinearForm;
using iguanax::SkeletonLinearTerm;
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
///        the element after alone has
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, {2, 1, 3}),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, {1, 1}),
            basis_over(1, {0.0, 0.5, 1.5}, {1})};
}

/// @brief Other bases on the same elements, of degrees 3, 2 and 2, with a
///        double knot in the first two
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

/// @brief Terms on the faces normal to direction k that take the test
///        function from both sides and tell the normal from the directions
///        along the face. With l a direction along the face, their sides
///        and orders are (lower, 0), (upper, e_k), (lower, e_k + e_l) and
///        (upper, e_l). In one direction the order along the face becomes a
///        second order along k
template<int d> std::vector<SkeletonLinearTerm<d>> terms_on(int k)
{
    std::vector<SkeletonLinearTerm<d>> terms(
        4, SkeletonLinearTerm<d>{Side::lower, {}});

    // A direction along the face and the order taken along it, or in one
    // direction the normal again and the second order
    const int l = (k + 1) % d;
    const int along = d == 1 ? 2 : 1;

    terms[1].test_side = Side::upper;
    terms[1].test_orders[k] = 1;

    terms[2].test_orders[k] = 1;
    terms[2].test_orders[l] += 1;

    terms[3].test_side = Side::upper;
    terms[3].test_orders[l] = along;

    return terms;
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

            // Loop over the coordinates k of the point
            for (Eigen::Index k = 0; k < points.rows(); ++k) {
                phase += static_cast<double>(k + 1) * points(k, q);
            }

            values(q, t) = 1.5 + std::cos(phase);
        }
    }
}

/// @brief Largest differences, over the elements of a box, between a linear
///        form on the faces after them along direction k and the bilinear
///        form with the same test functions and, as trial functions, the
///        values of another basis taken from one side, which add up to one
///        at every point: in the points of the faces, and between the
///        vector of a face and its matrix by a vector of ones, relative to
///        the largest entry
template<int d>
std::array<double, 2> face_errors(const std::array<BSpline, d>& test_bsplines,
                                  const std::array<BSpline, d>& trial_bsplines,
                                  const std::array<GaussLegendre, d>& rules,
                                  const std::array<int, d>& begin,
                                  const std::array<int, d>& end,
                                  int k)
{
    const TensorBSpline<d> test(test_bsplines);
    const TensorBSpline<d> trial(trial_bsplines);
    const Quadrature<d> quadrature(rules);
    const std::vector<SkeletonLinearTerm<d>> terms = terms_on<d>(k);

    // The bilinear terms of the same test functions, with the trial
    // functions from one side and then from the other
    std::vector<SkeletonBilinearTerm<d>> bilinear_terms;

    for (std::size_t t = 0; t < terms.size(); ++t) {
        bilinear_terms.push_back({terms[t].test_side,
                                  terms[t].test_orders,
                                  t % 2 == 0 ? Side::upper : Side::lower,
                                  {},
                                  1.0});
    }

    const SkeletonLinearForm<d> form(test, begin, end, quadrature, k, terms);
    const SkeletonBilinearForm<d> bilinear(test, trial, begin, end, quadrature,
                                           k, bilinear_terms);

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int l = 0; l < d; ++l) {
        sizes[l] = end[l] - begin[l];
        num_elements *= sizes[l];
    }

    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    std::array<Eigen::MatrixXd, 3> bilinear_workspace;
    Eigen::VectorXd vector;
    Eigen::MatrixXd matrix;

    double points_error = 0.0;
    double vector_error = 0.0;
    double largest = 0.0;

    // Loop over the elements n of the box, with direction 0 fastest
    for (int n = 0; n < num_elements; ++n) {
        std::array<int, d> element;
        int rest = n;

        for (int l = 0; l < d; ++l) {
            element[l] = begin[l] + rest % sizes[l];
            rest /= sizes[l];
        }

        form.points_on(element, points);
        bilinear.points_on(element, expected_points);

        values.resize(points.cols(), form.num_terms());
        sources_at(points, values);
        form.vector_on(element, values, workspace, vector);
        bilinear.matrix_on(element, values, bilinear_workspace, matrix);

        if (points.rows() != expected_points.rows()
            || points.cols() != expected_points.cols()
            || vector.size() != matrix.rows()) {
            return {1.0, 1.0};
        }

        const Eigen::VectorXd expected =
            matrix * Eigen::VectorXd::Ones(matrix.cols());

        points_error = std::max(
            points_error, (points - expected_points).cwiseAbs().maxCoeff());
        vector_error =
            std::max(vector_error, (vector - expected).cwiseAbs().maxCoeff());
        largest = std::max(largest, expected.cwiseAbs().maxCoeff());
    }

    return {points_error, vector_error / largest};
}

} // namespace

TEST_CASE("The vector of a face between two elements is the matrix of the "
          "same test functions by trial functions that add up to one",
          "[skeleton_linear_form]")
{
    // Bases of different degrees and continuity in every direction, with
    // rules of 3, 4 and 2 points. The knots of direction 0 of the test
    // functions have every multiplicity up to the degree plus one
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<GaussLegendre, 3> rule = rules();

    SECTION("In one direction")
    {
        const std::array<double, 2> errors =
            face_errors<1>({test[0]}, {trial[0]}, {rule[0]}, {0}, {3}, 0);

        REQUIRE(errors[0] == 0.0);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        const int k = GENERATE(0, 1);
        const std::array<int, 2> end =
            k == 0 ? std::array<int, 2>{3, 3} : std::array<int, 2>{4, 2};
        const std::array<double, 2> errors =
            face_errors<2>({test[0], test[1]}, {trial[0], trial[1]},
                           {rule[0], rule[1]}, {0, 0}, end, k);

        CAPTURE(k);
        REQUIRE(errors[0] == 0.0);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        const int k = GENERATE(0, 1, 2);
        const std::array<int, 3> begin =
            k == 0 ? std::array<int, 3>{1, 1, 0} : std::array<int, 3>{1, 0, 0};
        std::array<int, 3> end{4, 3, 2};
        --end[k];

        const std::array<double, 2> errors =
            face_errors<3>(test, trial, rule, begin, end, k);

        CAPTURE(k);
        REQUIRE(errors[0] == 0.0);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("The vector of a face has an entry for each function of its two "
          "elements, exactly zero for those that the side of the term has "
          "not",
          "[skeleton_linear_form]")
{
    // Degree 2 on four elements with a simple, a double and a triple knot:
    // the element after each face has one, two and three functions that
    // the one before has not
    const std::vector<double> breakpoints{0.0, 1.0, 2.5, 3.0, 4.5};
    const TensorBSpline<1> test({basis_over(2, breakpoints, {1, 2, 3})});
    const Quadrature<1> quadrature({GaussLegendre(2)});
    const std::array<int, 3> num_test{4, 5, 6};

    const Side side = GENERATE(Side::lower, Side::upper);
    const SkeletonLinearForm<1> form(test, {0}, {3}, quadrature, 0,
                                     {{side, {0}}});

    Eigen::MatrixXd points;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd vector;

    // Loop over the faces, each after an element e
    for (int e = 0; e < 3; ++e) {
        form.points_on({e}, points);

        const Eigen::MatrixXd values = Eigen::MatrixXd::Ones(points.cols(), 1);

        form.vector_on({e}, values, workspace, vector);

        CAPTURE(e, side == Side::upper);
        REQUIRE(vector.size() == num_test[e]);

        // The functions that the element after alone has are the last
        // ones, and those that the element before alone has the first
        const int num_new = num_test[e] - 3;

        if (side == Side::lower) {
            REQUIRE(vector.tail(num_new).cwiseAbs().maxCoeff() == 0.0);
        }
        else {
            REQUIRE(vector.head(num_new).cwiseAbs().maxCoeff() == 0.0);
        }

        // The functions of the side add up to one at the knot
        REQUIRE(std::abs(vector.sum() - 1.0) <= tolerance);
    }
}

TEST_CASE("The form of a space on the faces between two elements is the form "
          "of its basis on the faces that belong to the rank",
          "[skeleton_linear_form]")
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // 8 x 3 elements of unequal lengths, cut among the ranks along the
    // first direction, so that with 8 ranks the last one has no face
    // across it. Degrees 2 and 3, with knots of several multiplicities
    const std::vector<double> breakpoints_0{0.0,  0.5, 1.5, 2.0, 3.0,
                                            3.25, 4.0, 6.0, 7.0};
    const std::vector<double> breakpoints_1{-1.0, 0.0, 0.25, 2.0};
    const std::array<BSpline, 2> test{
        basis_over(2, breakpoints_0, {2, 1, 2, 1, 3, 1, 2}),
        basis_over(3, breakpoints_1, {1, 1})};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(4)});

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 3}, {size, 1});
    const FunctionSpace<2> space({test[0].knot_vector(), test[1].knot_vector()},
                                 elements);

    const int k = GENERATE(0, 1);
    CAPTURE(k);

    // The faces of the rank: after its elements that have one after them
    const CartesianPartition<2>::Box box = elements.owned_box_before(k);
    const SkeletonLinearForm<2> of_space(space, quadrature, k, terms_on<2>(k));
    const SkeletonLinearForm<2> of_basis(TensorBSpline<2>(test), box.begin,
                                         box.end, quadrature, k,
                                         terms_on<2>(k));

    Eigen::MatrixXd points;
    Eigen::MatrixXd expected_points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd vector;
    Eigen::VectorXd expected;
    int match = 1;
    int num_faces = 0;

    // Loop over the elements e_1 and e_0 before the faces of the rank
    for (int e_1 = box.begin[1]; e_1 < box.end[1]; ++e_1) {
        for (int e_0 = box.begin[0]; e_0 < box.end[0]; ++e_0) {
            of_space.points_on({e_0, e_1}, points);
            of_basis.points_on({e_0, e_1}, expected_points);

            values.resize(points.cols(), of_space.num_terms());
            sources_at(points, values);
            of_space.vector_on({e_0, e_1}, values, workspace, vector);
            of_basis.vector_on({e_0, e_1}, values, workspace, expected);

            match = match && points == expected_points && vector == expected;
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

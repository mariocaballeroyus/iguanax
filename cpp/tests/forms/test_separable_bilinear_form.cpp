/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/bspline_table.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>

using Catch::Matchers::WithinRel;
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::BSplineTable;
using iguanax::CartesianPartition;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief Binomial coefficient C(n,k)
double binomial(int n, int k)
{
    double coefficient = 1.0;

    for (int j = 1; j <= k; ++j) {
        coefficient *= static_cast<double>(n - k + j) / j;
    }

    return coefficient;
}

/// @brief Basis of a degree over given breakpoints, each interior one
///        repeated a number of times
BSpline basis_over(int degree,
                   std::span<const double> breakpoints,
                   int multiplicity)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicity, breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Pairs of a test and a trial basis with the same elements, of
///        unequal lengths, and different degrees and continuity
std::vector<std::array<BSpline, 2>> univariate_pairs()
{
    const std::vector<double> breakpoints{0.0, 0.2, 0.7, 1.0, 2.5};

    return {
        // Quadratic by cubic with double interior knots
        {basis_over(2, breakpoints, 1), basis_over(3, breakpoints, 2)},
        // Quartic with triple interior knots by linear
        {basis_over(4, breakpoints, 3), basis_over(1, breakpoints, 1)},
        // Cubic by itself
        {basis_over(3, breakpoints, 1), basis_over(3, breakpoints, 1)},
    };
}

/// @brief Number of points that integrates exactly the products of the
///        functions of two bases
int num_exact_points(const BSpline& test, const BSpline& trial)
{
    return std::max(test.knot_vector().degree(), trial.knot_vector().degree())
           + 1;
}

/// @brief Form in one direction on a range of elements
SeparableBilinearForm<1> univariate_form(const BSpline& test,
                                         const BSpline& trial,
                                         int begin,
                                         int end,
                                         int num_points,
                                         std::vector<BilinearTerm<1>> terms)
{
    return {TensorBSpline<1>({test}),
            TensorBSpline<1>({trial}),
            {begin},
            {end},
            Quadrature<1>({GaussLegendre(num_points)}),
            std::move(terms)};
}

/// @brief Integrals over an element of the derivatives of one order of the
///        functions of a basis by those of another order of another: the
///        matrix of the form of that single term in one direction
Eigen::MatrixXd integrals_on(const BSpline& test,
                             const BSpline& trial,
                             int element,
                             int num_points,
                             int alpha,
                             int beta)
{
    const SeparableBilinearForm<1> form =
        univariate_form(test, trial, 0, test.knot_vector().num_elements(),
                        num_points, {{{alpha}, {beta}, 1.0}});

    Eigen::MatrixXd matrix;
    form.matrix_on({element}, matrix);

    return matrix;
}

/// @brief Test bases of three directions, of degrees 2, 3 and 1, with
///        elements of unequal lengths
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, std::vector<double>{0.0, 0.5, 1.5, 2.0}, 1),
            basis_over(3, std::vector<double>{1.0, 1.25, 2.0}, 2),
            basis_over(1, std::vector<double>{0.0, 0.4, 1.0, 3.0}, 1)};
}

/// @brief Trial bases with the elements of the test bases, of degrees 3, 2
///        and 2 and other continuity
std::array<BSpline, 3> trial_bases()
{
    return {basis_over(3, std::vector<double>{0.0, 0.5, 1.5, 2.0}, 2),
            basis_over(2, std::vector<double>{1.0, 1.25, 2.0}, 1),
            basis_over(2, std::vector<double>{0.0, 0.4, 1.0, 3.0}, 2)};
}

/// @brief Form in three directions on all the elements of its bases, with
///        four points per direction, which integrate exactly the products
///        of the tests
SeparableBilinearForm<3> form_of(const std::array<BSpline, 3>& test,
                                 const std::array<BSpline, 3>& trial,
                                 std::vector<BilinearTerm<3>> terms)
{
    return {
        TensorBSpline<3>(test),
        TensorBSpline<3>(trial),
        {0, 0, 0},
        {test[0].knot_vector().num_elements(),
         test[1].knot_vector().num_elements(),
         test[2].knot_vector().num_elements()},
        Quadrature<3>({GaussLegendre(4), GaussLegendre(4), GaussLegendre(4)}),
        std::move(terms)};
}

/// @brief Table of a basis at the points of a rule on all its elements, with
///        three orders
BSplineTable values_of(const BSpline& basis, int num_points)
{
    return {basis, 0, basis.knot_vector().num_elements(),
            GaussLegendre(num_points).points(), 3};
}

/// @brief Length of an element of a knot vector
double length_of(const KnotVector& knot_vector, int element)
{
    const std::span<const double> knots = knot_vector.knots();
    const int s = knot_vector.element_span(element);

    return knots[s + 1] - knots[s];
}

/// @brief Weights of the points of a rule on an element, as a column
Eigen::MatrixXd weights_on(const KnotVector& knot_vector,
                           int element,
                           int num_points)
{
    const GaussLegendre rule(num_points);
    Eigen::MatrixXd weights(rule.num_points(), 1);

    for (int q = 0; q < rule.num_points(); ++q) {
        weights(q, 0) = length_of(knot_vector, element) * rule.weights()[q];
    }

    return weights;
}

/// @brief Greville abscissae of the functions active on an element of a
///        knot vector of degree p >= 1, measured from the first of them, as
///        a column: with them as coefficients, the functions add up to the
///        parameter less a constant
Eigen::MatrixXd greville_on(const KnotVector& knot_vector, int element)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    const int first = knot_vector.first_active(element);

    Eigen::MatrixXd abscissae = Eigen::MatrixXd::Zero(degree + 1, 1);

    for (int r = 0; r <= degree; ++r) {
        for (int j = 1; j <= degree; ++j) {
            abscissae(r, 0) +=
                (knots[first + r + j] - knots[first + j]) / degree;
        }
    }

    return abscissae;
}

/// @brief Integral of a function of a knot vector of degree p,
///        (t_{i+p+1} - t_i) / (p + 1)
double integral_of(const KnotVector& knot_vector, int function)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();

    return (knots[function + degree + 1] - knots[function]) / (degree + 1);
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

/// @brief Row of a test function, entry by entry from the matrices of the
///        elements of its support: each adds its row of the function to the
///        trial functions active on it, placed in the stencil, which runs in
///        each direction from the first trial function active on the first
///        element of the support to the last one active on its last element
template<int d>
std::vector<double> row_from_elements(const SeparableBilinearForm<d>& form,
                                      const std::array<BSpline, d>& test,
                                      const std::array<BSpline, d>& trial,
                                      const std::array<int, d>& function)
{
    // Elements of the support, and trial functions of the stencil
    std::array<int, d> first_element;
    std::array<int, d> num_elements;
    std::array<int, d> first_column;
    std::array<int, d> width;
    std::array<int, d> num_test;
    std::array<int, d> num_trial;
    int support_size = 1;
    int stencil_size = 1;
    int num_columns = 1;

    for (int k = 0; k < d; ++k) {
        const KnotVector& test_knots = test[k].knot_vector();
        const KnotVector& trial_knots = trial[k].knot_vector();
        const int last_element = test_knots.last_element(function[k]);

        first_element[k] = test_knots.first_element(function[k]);
        num_elements[k] = last_element - first_element[k] + 1;
        first_column[k] = trial_knots.first_active(first_element[k]);
        width[k] = trial_knots.element_span(last_element) + 1 - first_column[k];
        num_test[k] = test_knots.num_active();
        num_trial[k] = trial_knots.num_active();

        support_size *= num_elements[k];
        stencil_size *= width[k];
        num_columns *= num_trial[k];
    }

    std::vector<double> row(stencil_size, 0.0);
    Eigen::MatrixXd matrix;

    // Loop over the elements n of the support
    for (int n = 0; n < support_size; ++n) {
        std::array<int, d> element = multi_index<d>(n, num_elements);

        // Row of the function in the matrix of the element, and its strides
        int r = 0;
        int stride = 1;

        for (int k = 0; k < d; ++k) {
            element[k] += first_element[k];
            r += stride
                 * (function[k]
                    - test[k].knot_vector().first_active(element[k]));
            stride *= num_test[k];
        }

        form.matrix_on(element, matrix);

        // Loop over the trial functions s active on the element
        for (int s = 0; s < num_columns; ++s) {
            const std::array<int, d> column = multi_index<d>(s, num_trial);

            // Place of the trial function in the stencil
            int place = 0;
            int stencil_stride = 1;

            for (int k = 0; k < d; ++k) {
                const int j =
                    trial[k].knot_vector().first_active(element[k]) + column[k];

                place += stencil_stride * (j - first_column[k]);
                stencil_stride *= width[k];
            }

            row[place] += matrix(r, s);
        }
    }

    return row;
}

/// @brief Largest difference, over every function of a test space, between
///        its row and the one that the matrices of the elements of its
///        support add up to, relative to the largest entry when it exceeds
///        one, and infinite when their sizes differ
template<int d>
double row_error(const SeparableBilinearForm<d>& form,
                 const std::array<BSpline, d>& test,
                 const std::array<BSpline, d>& trial)
{
    std::array<int, d> num_functions;
    int num_rows = 1;

    for (int k = 0; k < d; ++k) {
        num_functions[k] = test[k].knot_vector().num_functions();
        num_rows *= num_functions[k];
    }

    std::vector<double> row;
    double error = 0.0;
    double scale = 1.0;

    // Loop over the test functions i of the space
    for (int i = 0; i < num_rows; ++i) {
        const std::array<int, d> function = multi_index<d>(i, num_functions);
        const std::vector<double> expected =
            row_from_elements<d>(form, test, trial, function);

        form.row_of(function, row);

        if (row.size() != expected.size()) {
            return std::numeric_limits<double>::infinity();
        }

        for (std::size_t c = 0; c < row.size(); ++c) {
            error = std::max(error, std::abs(row[c] - expected[c]));
            scale = std::max(scale, std::abs(expected[c]));
        }
    }

    return error / scale;
}

/// @brief Largest difference between two matrices, relative to the largest
///        entry of the second when it exceeds one, and infinite when their
///        sizes differ
double difference(const Eigen::Ref<const Eigen::MatrixXd>& computed,
                  const Eigen::Ref<const Eigen::MatrixXd>& expected)
{
    if (computed.rows() != expected.rows()
        || computed.cols() != expected.cols()) {
        return std::numeric_limits<double>::infinity();
    }

    const double scale = std::max(1.0, expected.cwiseAbs().maxCoeff());

    return (computed - expected).cwiseAbs().maxCoeff() / scale;
}

/// @brief Whether the matrix of an element is, to the last bit, the one that
///        an empty matrix receives when the matrix held others before: one
///        of another size, and one of its own size with other entries
template<int d>
bool is_written_over(const SeparableBilinearForm<d>& form,
                     const std::array<int, d>& element)
{
    Eigen::MatrixXd expected;

    form.matrix_on(element, expected);

    Eigen::MatrixXd larger = Eigen::MatrixXd::Constant(
        expected.rows() + 1, expected.cols() + 2, 7.0);
    Eigen::MatrixXd filled =
        Eigen::MatrixXd::Constant(expected.rows(), expected.cols(), 7.0);

    form.matrix_on(element, larger);
    form.matrix_on(element, filled);

    return larger.rows() == expected.rows() && larger.cols() == expected.cols()
           && larger == expected && filled == expected;
}

} // namespace

TEST_CASE("A form in one direction is exact for Bernstein bases",
          "[separable_bilinear_form]")
{
    // One element, which starts at a with length h
    const double a = 2.0;
    const double h = 0.5;

    for (int p = 0; p <= 4; ++p) {
        std::vector<double> knots(p + 1, a);
        knots.insert(knots.end(), p + 1, a + h);

        const BSpline bernstein(KnotVector(p, knots));

        // int B_r B_s du = h C(p,r) C(p,s) / ((2p + 1) C(2p,r+s))
        Eigen::MatrixXd mass(p + 1, p + 1);

        // Loop over the test functions r
        for (int r = 0; r <= p; ++r) {
            // Loop over the trial functions s
            for (int s = 0; s <= p; ++s) {
                mass(r, s) = h * binomial(p, r) * binomial(p, s)
                             / ((2 * p + 1) * binomial(2 * p, r + s));
            }
        }

        CAPTURE(p);
        REQUIRE(
            difference(integrals_on(bernstein, bernstein, 0, p + 1, 0, 0), mass)
            <= tolerance);
    }

    // The linear element: N_0 = 1 - x and N_1 = x, with x = (u - a) / h
    const BSpline linear(KnotVector(1, {a, a, a + h, a + h}));

    Eigen::MatrixXd mass(2, 2);
    mass << 2.0, 1.0, 1.0, 2.0;
    mass *= h / 6.0;

    // int N_r D M_s du, with D M_0 = -1 / h and D M_1 = 1 / h
    Eigen::MatrixXd advection(2, 2);
    advection << -0.5, 0.5, -0.5, 0.5;

    Eigen::MatrixXd stiffness(2, 2);
    stiffness << 1.0, -1.0, -1.0, 1.0;
    stiffness /= h;

    REQUIRE(difference(integrals_on(linear, linear, 0, 2, 0, 0), mass)
            <= tolerance);
    REQUIRE(difference(integrals_on(linear, linear, 0, 2, 0, 1), advection)
            <= tolerance);
    REQUIRE(difference(integrals_on(linear, linear, 0, 2, 1, 0),
                       advection.transpose())
            <= tolerance);
    REQUIRE(difference(integrals_on(linear, linear, 0, 2, 1, 1), stiffness)
            <= tolerance);
}

TEST_CASE("The form of the derivative of a product gives its jump between "
          "the ends of the element",
          "[separable_bilinear_form]")
{
    const std::array<double, 2> ends{0.0, 1.0};

    for (const auto& [test, trial] : univariate_pairs()) {
        const int num_elements = test.knot_vector().num_elements();

        // D(N M) = D N M + N D M, as two terms
        const SeparableBilinearForm<1> form = univariate_form(
            test, trial, 0, num_elements, num_exact_points(test, trial),
            {{{1}, {0}, 1.0}, {{0}, {1}, 1.0}});

        const BSplineTable test_ends(test, 0, num_elements, ends, 1);
        const BSplineTable trial_ends(trial, 0, num_elements, ends, 1);

        Eigen::MatrixXd integral;

        for (int e = 0; e < num_elements; ++e) {
            // Values at the start, in column 0, and at the end, in column 1
            const auto test_values = test_ends.factor_on(e, 0);
            const auto trial_values = trial_ends.factor_on(e, 0);

            // int D(N_r M_s) du = N_r M_s at the end, less N_r M_s at the
            // start
            const Eigen::MatrixXd jump =
                test_values.col(1) * trial_values.col(1).transpose()
                - test_values.col(0) * trial_values.col(0).transpose();

            form.matrix_on({e}, integral);

            CAPTURE(test.knot_vector().degree(), e);
            REQUIRE(difference(integral, jump) <= tolerance);
        }
    }
}

TEST_CASE("Exchanging the bases and the orders transposes the matrix",
          "[separable_bilinear_form]")
{
    // Three orders, of which the last vanishes for a linear basis
    const int num_orders = 3;

    for (const auto& [test, trial] : univariate_pairs()) {
        const int num_elements = test.knot_vector().num_elements();
        const int num_points = num_exact_points(test, trial);

        for (int e = 0; e < num_elements; ++e) {
            // Loop over the orders alpha of the test functions
            for (int alpha = 0; alpha < num_orders; ++alpha) {
                // Loop over the orders beta of the trial functions
                for (int beta = 0; beta < num_orders; ++beta) {
                    CAPTURE(test.knot_vector().degree(), e, alpha, beta);
                    REQUIRE(difference(integrals_on(test, trial, e, num_points,
                                                    alpha, beta),
                                       integrals_on(trial, test, e, num_points,
                                                    beta, alpha)
                                           .transpose())
                            <= tolerance);
                }
            }
        }
    }
}

TEST_CASE("The matrix does not depend on the rule once it is exact",
          "[separable_bilinear_form]")
{
    const int num_orders = 3;

    for (const auto& [test, trial] : univariate_pairs()) {
        const int num_elements = test.knot_vector().num_elements();
        const int num_points = num_exact_points(test, trial);

        for (int e = 0; e < num_elements; ++e) {
            // Loop over the orders alpha of the test functions
            for (int alpha = 0; alpha < num_orders; ++alpha) {
                // Loop over the orders beta of the trial functions
                for (int beta = 0; beta < num_orders; ++beta) {
                    CAPTURE(test.knot_vector().degree(), e, alpha, beta);
                    REQUIRE(
                        difference(integrals_on(test, trial, e, num_points,
                                                alpha, beta),
                                   integrals_on(test, trial, e, num_points + 2,
                                                alpha, beta))
                        <= tolerance);
                }
            }
        }
    }
}

TEST_CASE("The form of a box of elements gives the matrices of the whole",
          "[separable_bilinear_form]")
{
    // A stiffness and an advection, of other orders for the two functions
    const std::vector<BilinearTerm<1>> terms{{{1}, {1}, 1.0}, {{0}, {1}, 2.0}};

    for (const auto& [test, trial] : univariate_pairs()) {
        const int num_elements = test.knot_vector().num_elements();
        const int num_points = num_exact_points(test, trial);

        const SeparableBilinearForm<1> whole =
            univariate_form(test, trial, 0, num_elements, num_points, terms);

        Eigen::MatrixXd of_part;
        Eigen::MatrixXd of_whole;

        // Loop over the ranges of elements, the empty ones of a rank with no
        // elements included
        for (int begin = 0; begin <= num_elements; ++begin) {
            for (int end = begin; end <= num_elements; ++end) {
                const SeparableBilinearForm<1> part =
                    univariate_form(test, trial, begin, end, num_points, terms);

                for (int e = begin; e < end; ++e) {
                    part.matrix_on({e}, of_part);
                    whole.matrix_on({e}, of_whole);

                    CAPTURE(begin, end, e);
                    REQUIRE(of_part == of_whole);
                }
            }
        }
    }

    // In three directions, a box that starts at another element in each
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::vector<BilinearTerm<3>> terms_3d{{{1, 0, 0}, {0, 1, 0}, 1.0},
                                                {{0, 0, 1}, {0, 0, 0}, -1.0}};

    const SeparableBilinearForm<3> whole = form_of(test, trial, terms_3d);
    const SeparableBilinearForm<3> part(
        TensorBSpline<3>(test), TensorBSpline<3>(trial), {2, 1, 0}, {3, 2, 2},
        Quadrature<3>({GaussLegendre(4), GaussLegendre(4), GaussLegendre(4)}),
        terms_3d);

    Eigen::MatrixXd of_part;
    Eigen::MatrixXd of_whole;

    // Loop over the elements e_2 of the box along direction 2
    for (int e_2 = 0; e_2 < 2; ++e_2) {
        part.matrix_on({2, 1, e_2}, of_part);
        whole.matrix_on({2, 1, e_2}, of_whole);

        CAPTURE(e_2);
        REQUIRE(of_part == of_whole);
    }
}

TEST_CASE("The matrix of a term equals its quadrature with the formed "
          "functions",
          "[separable_bilinear_form]")
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();

    // An element with a different index in each direction
    const std::array<int, 3> e{2, 1, 0};

    // A different rule in each direction. That of direction 1 is not exact:
    // the matrix is the quadrature, whatever the rule
    const std::array<int, 3> n{4, 2, 3};
    const std::array<GaussLegendre, 3> rules{
        GaussLegendre(n[0]), GaussLegendre(n[1]), GaussLegendre(n[2])};

    // Derivatives of the functions of each direction at its points, and the
    // weights of those points
    const std::array<BSplineTable, 3> rows{values_of(test[0], n[0]),
                                           values_of(test[1], n[1]),
                                           values_of(test[2], n[2])};
    const std::array<BSplineTable, 3> columns{values_of(trial[0], n[0]),
                                              values_of(trial[1], n[1]),
                                              values_of(trial[2], n[2])};
    const std::array<Eigen::MatrixXd, 3> weights{
        weights_on(test[0].knot_vector(), e[0], n[0]),
        weights_on(test[1].knot_vector(), e[1], n[1]),
        weights_on(test[2].knot_vector(), e[2], n[2])};

    // Orders below the degrees, different for the two functions and for
    // each direction
    const std::vector<BilinearTerm<3>> terms{{{0, 0, 0}, {0, 0, 0}, 1.0},
                                             {{1, 2, 0}, {2, 0, 1}, -2.5},
                                             {{0, 1, 1}, {1, 1, 0}, 0.75}};

    Eigen::MatrixXd test_values;
    Eigen::MatrixXd trial_values;
    Eigen::MatrixXd all_weights;
    Eigen::MatrixXd matrix;

    // Loop over the terms t, each a form of its own, whose matrix is
    //     A[r, s] = c sum_{q} v_q D^alpha N_r(u_q) D^beta M_s(u_q)
    for (std::size_t t = 0; t < terms.size(); ++t) {
        const std::array<int, 3>& alpha = terms[t].test_orders;
        const std::array<int, 3>& beta = terms[t].trial_orders;
        const double c = terms[t].constant;

        CAPTURE(t);

        // In one direction
        const SeparableBilinearForm<1> form_1d = univariate_form(
            test[0], trial[0], 0, 3, n[0], {{{alpha[0]}, {beta[0]}, c}});

        form_1d.matrix_on({e[0]}, matrix);

        const Eigen::MatrixXd expected_1d =
            c * rows[0].factor_on(e[0], alpha[0])
            * weights[0].col(0).asDiagonal()
            * columns[0].factor_on(e[0], beta[0]).transpose();

        REQUIRE(difference(matrix, expected_1d) <= tolerance);

        // In two directions
        const SeparableBilinearForm<2> form_2d(
            TensorBSpline<2>({test[0], test[1]}),
            TensorBSpline<2>({trial[0], trial[1]}), {0, 0}, {3, 2},
            Quadrature<2>({rules[0], rules[1]}),
            {{{alpha[0], alpha[1]}, {beta[0], beta[1]}, c}});

        form_2d.matrix_on({e[0], e[1]}, matrix);

        kronecker_product<2>({rows[0].factor_on(e[0], alpha[0]),
                              rows[1].factor_on(e[1], alpha[1])},
                             test_values);
        kronecker_product<2>({columns[0].factor_on(e[0], beta[0]),
                              columns[1].factor_on(e[1], beta[1])},
                             trial_values);
        kronecker_product<2>({weights[0], weights[1]}, all_weights);

        const Eigen::MatrixXd expected_2d = c * test_values
                                            * all_weights.col(0).asDiagonal()
                                            * trial_values.transpose();

        REQUIRE(difference(matrix, expected_2d) <= tolerance);

        // In three directions
        const SeparableBilinearForm<3> form_3d(
            TensorBSpline<3>(test), TensorBSpline<3>(trial), {0, 0, 0},
            {3, 2, 3}, Quadrature<3>(rules), {terms[t]});

        form_3d.matrix_on(e, matrix);

        kronecker_product<3>({rows[0].factor_on(e[0], alpha[0]),
                              rows[1].factor_on(e[1], alpha[1]),
                              rows[2].factor_on(e[2], alpha[2])},
                             test_values);
        kronecker_product<3>({columns[0].factor_on(e[0], beta[0]),
                              columns[1].factor_on(e[1], beta[1]),
                              columns[2].factor_on(e[2], beta[2])},
                             trial_values);
        kronecker_product<3>({weights[0], weights[1], weights[2]}, all_weights);

        const Eigen::MatrixXd expected_3d = c * test_values
                                            * all_weights.col(0).asDiagonal()
                                            * trial_values.transpose();

        REQUIRE(difference(matrix, expected_3d) <= tolerance);
    }
}

TEST_CASE("The matrix of several terms is the sum of theirs",
          "[separable_bilinear_form]")
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<int, 3> e{2, 0, 1};

    // A reaction first, so that the terms after it need higher orders: a
    // diffusion of constant 0.5, an advection along direction 1 and a
    // second derivative along direction 0
    const std::vector<BilinearTerm<3>> terms{
        {{0, 0, 0}, {0, 0, 0}, 2.0},  {{1, 0, 0}, {1, 0, 0}, 0.5},
        {{0, 1, 0}, {0, 1, 0}, 0.5},  {{0, 0, 1}, {0, 0, 1}, 0.5},
        {{0, 0, 0}, {0, 1, 0}, -3.0}, {{0, 0, 0}, {2, 0, 0}, 1.5}};

    Eigen::MatrixXd matrix;
    Eigen::MatrixXd of_term;

    form_of(test, trial, terms).matrix_on(e, matrix);

    Eigen::MatrixXd expected =
        Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());

    // Loop over the terms t, each a form of its own
    for (std::size_t t = 0; t < terms.size(); ++t) {
        form_of(test, trial, {terms[t]}).matrix_on(e, of_term);
        expected += of_term;
    }

    REQUIRE(matrix.rows() == 3 * 4 * 2);
    REQUIRE(matrix.cols() == 4 * 3 * 3);
    REQUIRE(difference(matrix, expected) <= tolerance);

    // The same in one direction, with the orders of the terms along
    // direction 0
    std::vector<BilinearTerm<1>> terms_1d;

    for (const BilinearTerm<3>& term : terms) {
        terms_1d.push_back(
            {{term.test_orders[0]}, {term.trial_orders[0]}, term.constant});
    }

    univariate_form(test[0], trial[0], 0, 3, 4, terms_1d)
        .matrix_on({e[0]}, matrix);

    expected.setZero(matrix.rows(), matrix.cols());

    // Loop over the terms, each a form of its own
    for (const BilinearTerm<1>& term : terms_1d) {
        univariate_form(test[0], trial[0], 0, 3, 4, {term})
            .matrix_on({e[0]}, of_term);
        expected += of_term;
    }

    REQUIRE(matrix.rows() == 3);
    REQUIRE(matrix.cols() == 4);
    REQUIRE(difference(matrix, expected) <= tolerance);

    // And in two directions, with their orders along directions 0 and 1
    std::vector<BilinearTerm<2>> terms_2d;

    for (const BilinearTerm<3>& term : terms) {
        terms_2d.push_back({{term.test_orders[0], term.test_orders[1]},
                            {term.trial_orders[0], term.trial_orders[1]},
                            term.constant});
    }

    const TensorBSpline<2> test_2d({test[0], test[1]});
    const TensorBSpline<2> trial_2d({trial[0], trial[1]});
    const Quadrature<2> rule_2d({GaussLegendre(4), GaussLegendre(4)});

    SeparableBilinearForm<2>(test_2d, trial_2d, {0, 0}, {3, 2}, rule_2d,
                             terms_2d)
        .matrix_on({e[0], e[1]}, matrix);

    expected.setZero(matrix.rows(), matrix.cols());

    // Loop over the terms, each a form of its own
    for (const BilinearTerm<2>& term : terms_2d) {
        SeparableBilinearForm<2>(test_2d, trial_2d, {0, 0}, {3, 2}, rule_2d,
                                 {term})
            .matrix_on({e[0], e[1]}, of_term);
        expected += of_term;
    }

    REQUIRE(matrix.rows() == 3 * 4);
    REQUIRE(matrix.cols() == 4 * 3);
    REQUIRE(difference(matrix, expected) <= tolerance);

    // And in three directions with cubic bases, which have as many
    // functions along the last direction as along the others: the
    // Laplacian and a reaction
    const BSpline cubic =
        basis_over(3, std::vector<double>{0.0, 0.5, 1.5, 2.0}, 1);
    const std::array<BSpline, 3> cubics{cubic, cubic, cubic};
    const std::array<int, 3> e_cubic{1, 2, 0};
    const std::vector<BilinearTerm<3>> terms_cubic{{{1, 0, 0}, {1, 0, 0}, 1.0},
                                                   {{0, 1, 0}, {0, 1, 0}, 1.0},
                                                   {{0, 0, 1}, {0, 0, 1}, 1.0},
                                                   {{0, 0, 0}, {0, 0, 0}, 2.0}};

    form_of(cubics, cubics, terms_cubic).matrix_on(e_cubic, matrix);

    expected.setZero(matrix.rows(), matrix.cols());

    // Loop over the terms, each a form of its own
    for (const BilinearTerm<3>& term : terms_cubic) {
        form_of(cubics, cubics, {term}).matrix_on(e_cubic, of_term);
        expected += of_term;
    }

    REQUIRE(matrix.rows() == 4 * 4 * 4);
    REQUIRE(matrix.cols() == 4 * 4 * 4);
    REQUIRE(difference(matrix, expected) <= tolerance);
}

TEST_CASE("The matrix of an element does not depend on what the matrix held "
          "before",
          "[separable_bilinear_form]")
{
    // A form writes its first term to the matrix and adds the others to it,
    // so the matrix must take its size, and lose its entries, with the first
    // one. Forms of several terms, and of one, in one, two and three
    // directions
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();

    const SeparableBilinearForm<1> several_1d =
        univariate_form(test[0], trial[0], 0, 3, 4,
                        {{{0}, {0}, 2.0}, {{1}, {1}, 0.5}, {{1}, {0}, -3.0}});
    const SeparableBilinearForm<1> single_1d =
        univariate_form(test[0], trial[0], 0, 3, 4, {{{1}, {2}, 1.5}});

    REQUIRE(is_written_over<1>(several_1d, {2}));
    REQUIRE(is_written_over<1>(single_1d, {1}));

    const TensorBSpline<2> test_2d({test[0], test[1]});
    const TensorBSpline<2> trial_2d({trial[0], trial[1]});
    const Quadrature<2> rule_2d({GaussLegendre(4), GaussLegendre(4)});
    const SeparableBilinearForm<2> several_2d(
        test_2d, trial_2d, {0, 0}, {3, 2}, rule_2d,
        {{{0, 0}, {0, 0}, 2.0}, {{1, 0}, {1, 0}, 0.5}, {{0, 1}, {0, 1}, 0.5}});
    const SeparableBilinearForm<2> single_2d(test_2d, trial_2d, {0, 0}, {3, 2},
                                             rule_2d, {{{1, 0}, {0, 1}, -3.0}});

    REQUIRE(is_written_over<2>(several_2d, {2, 0}));
    REQUIRE(is_written_over<2>(single_2d, {0, 1}));

    const SeparableBilinearForm<3> several_3d =
        form_of(test, trial,
                {{{0, 0, 0}, {0, 0, 0}, 2.0},
                 {{1, 0, 0}, {1, 0, 0}, 0.5},
                 {{0, 1, 0}, {0, 1, 0}, 0.5},
                 {{0, 0, 1}, {0, 0, 1}, 0.5}});
    const SeparableBilinearForm<3> single_3d =
        form_of(test, trial, {{{0, 1, 1}, {1, 0, 0}, -3.0}});

    REQUIRE(is_written_over<3>(several_3d, {2, 0, 1}));
    REQUIRE(is_written_over<3>(single_3d, {1, 1, 2}));
}

TEST_CASE("The mass of an element adds up to its size, and its Laplacian "
          "gives a coordinate the energy of that size",
          "[separable_bilinear_form]")
{
    // The same basis for both functions
    const std::array<BSpline, 3> bases = test_bases();
    const std::array<int, 3> e{1, 0, 2};

    double size = 1.0;

    for (int k = 0; k < 3; ++k) {
        size *= length_of(bases[k].knot_vector(), e[k]);
    }

    const SeparableBilinearForm<3> mass_form =
        form_of(bases, bases, {{{0, 0, 0}, {0, 0, 0}, 1.0}});
    const SeparableBilinearForm<3> laplacian_form =
        form_of(bases, bases,
                {{{1, 0, 0}, {1, 0, 0}, 1.0},
                 {{0, 1, 0}, {0, 1, 0}, 1.0},
                 {{0, 0, 1}, {0, 0, 1}, 1.0}});

    Eigen::MatrixXd mass;
    Eigen::MatrixXd laplacian;

    mass_form.matrix_on(e, mass);
    laplacian_form.matrix_on(e, laplacian);

    // The functions add up to one, so their mass to the size of the element
    REQUIRE_THAT(mass.sum(), WithinRel(size, tolerance));

    // A constant has no gradient
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(laplacian.cols());
    REQUIRE((laplacian * ones).cwiseAbs().maxCoeff()
            <= tolerance * laplacian.cwiseAbs().maxCoeff());

    // The coordinate u_k, less a constant, has the Greville abscissae of
    // direction k as coefficients along it, and a unit gradient
    const std::array<Eigen::MatrixXd, 3> greville{
        greville_on(bases[0].knot_vector(), e[0]),
        greville_on(bases[1].knot_vector(), e[1]),
        greville_on(bases[2].knot_vector(), e[2])};
    const std::array<Eigen::MatrixXd, 3> constant{
        Eigen::MatrixXd::Ones(greville[0].rows(), 1),
        Eigen::MatrixXd::Ones(greville[1].rows(), 1),
        Eigen::MatrixXd::Ones(greville[2].rows(), 1)};

    Eigen::MatrixXd coordinate;

    kronecker_product<3>({greville[0], constant[1], constant[2]}, coordinate);
    REQUIRE_THAT(coordinate.col(0).dot(laplacian * coordinate.col(0)),
                 WithinRel(size, tolerance));

    kronecker_product<3>({constant[0], greville[1], constant[2]}, coordinate);
    REQUIRE_THAT(coordinate.col(0).dot(laplacian * coordinate.col(0)),
                 WithinRel(size, tolerance));

    kronecker_product<3>({constant[0], constant[1], greville[2]}, coordinate);
    REQUIRE_THAT(coordinate.col(0).dot(laplacian * coordinate.col(0)),
                 WithinRel(size, tolerance));
}

TEST_CASE("The row of a function adds up its rows in the matrices of the "
          "elements of its support",
          "[separable_bilinear_form]")
{
    // In one direction, a stiffness, an advection and a second derivative,
    // of other orders for the two functions
    for (const auto& [test, trial] : univariate_pairs()) {
        const SeparableBilinearForm<1> form = univariate_form(
            test, trial, 0, test.knot_vector().num_elements(),
            num_exact_points(test, trial),
            {{{1}, {1}, 1.0}, {{0}, {1}, 2.0}, {{1}, {0}, -0.5}});

        REQUIRE(row_error<1>(form, {test}, {trial}) <= tolerance);
    }

    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();

    // In two directions, with a different rule in each
    const SeparableBilinearForm<2> form_2d(
        TensorBSpline<2>({test[0], test[1]}),
        TensorBSpline<2>({trial[0], trial[1]}), {0, 0}, {3, 2},
        Quadrature<2>({GaussLegendre(4), GaussLegendre(3)}),
        {{{0, 0}, {0, 0}, 2.0},
         {{1, 0}, {0, 1}, -1.5},
         {{0, 2}, {1, 0}, 0.25}});

    REQUIRE(row_error<2>(form_2d, {test[0], test[1]}, {trial[0], trial[1]})
            <= tolerance);

    // In three directions, with orders that differ between the two functions
    // and between the directions
    const SeparableBilinearForm<3> form_3d =
        form_of(test, trial,
                {{{0, 0, 0}, {0, 0, 0}, 1.0},
                 {{1, 2, 0}, {2, 0, 1}, -2.5},
                 {{0, 1, 1}, {1, 1, 0}, 0.75}});

    REQUIRE(row_error<3>(form_3d, test, trial) <= tolerance);
}

TEST_CASE("A form knows the number of its trial functions on the whole "
          "grid",
          "[separable_bilinear_form]")
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();

    const std::int64_t trial_0 = trial[0].knot_vector().num_functions();
    const std::int64_t trial_1 = trial[1].knot_vector().num_functions();
    const std::int64_t trial_2 = trial[2].knot_vector().num_functions();

    // The test functions are fewer or more, so they are not taken for the
    // trial ones
    REQUIRE(test[0].knot_vector().num_functions() != trial_0);
    REQUIRE(test[1].knot_vector().num_functions() != trial_1);

    // On all the elements of the grid, and on a box of one element, which
    // holds fewer functions
    const SeparableBilinearForm<3> on_the_grid =
        form_of(test, trial, {{{0, 0, 0}, {0, 0, 0}, 1.0}});
    const SeparableBilinearForm<2> on_a_box(
        TensorBSpline<2>({test[0], test[1]}),
        TensorBSpline<2>({trial[0], trial[1]}), {1, 0}, {2, 1},
        Quadrature<2>({GaussLegendre(4), GaussLegendre(3)}),
        {{{0, 0}, {0, 0}, 1.0}});

    REQUIRE(on_the_grid.num_trial_functions() == trial_0 * trial_1 * trial_2);
    REQUIRE(on_a_box.num_trial_functions() == trial_0 * trial_1);
}

TEST_CASE("The form of a box of elements gives the rows of the whole",
          "[separable_bilinear_form]")
{
    // A stiffness and an advection, of other orders for the two functions
    const std::vector<BilinearTerm<1>> terms{{{1}, {1}, 1.0}, {{0}, {1}, 2.0}};

    for (const auto& [test, trial] : univariate_pairs()) {
        const KnotVector& knot_vector = test.knot_vector();
        const int num_elements = knot_vector.num_elements();
        const int num_points = num_exact_points(test, trial);

        const SeparableBilinearForm<1> whole =
            univariate_form(test, trial, 0, num_elements, num_points, terms);

        std::vector<double> of_part;
        std::vector<double> of_whole;

        // Loop over the ranges of elements that are not empty
        for (int begin = 0; begin < num_elements; ++begin) {
            for (int end = begin + 1; end <= num_elements; ++end) {
                const SeparableBilinearForm<1> part =
                    univariate_form(test, trial, begin, end, num_points, terms);

                // Loop over the functions i active on the range, whose
                // supports leave it
                const int last = knot_vector.element_span(end - 1);

                for (int i = knot_vector.first_active(begin); i <= last; ++i) {
                    part.row_of({i}, of_part);
                    whole.row_of({i}, of_whole);

                    CAPTURE(begin, end, i);
                    REQUIRE(of_part == of_whole);
                }
            }
        }
    }

    // In three directions, a box that starts at another element in each
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::vector<BilinearTerm<3>> terms_3d{{{1, 0, 0}, {0, 1, 0}, 1.0},
                                                {{0, 0, 1}, {0, 0, 0}, -1.0}};
    const std::array<int, 3> begin{2, 1, 0};
    const std::array<int, 3> end{3, 2, 2};

    const SeparableBilinearForm<3> whole = form_of(test, trial, terms_3d);
    const SeparableBilinearForm<3> part(
        TensorBSpline<3>(test), TensorBSpline<3>(trial), begin, end,
        Quadrature<3>({GaussLegendre(4), GaussLegendre(4), GaussLegendre(4)}),
        terms_3d);

    // Functions active on the box in each direction
    std::array<int, 3> first;
    std::array<int, 3> last;

    for (int k = 0; k < 3; ++k) {
        first[k] = test[k].knot_vector().first_active(begin[k]);
        last[k] = test[k].knot_vector().element_span(end[k] - 1);
    }

    std::vector<double> of_part;
    std::vector<double> of_whole;

    // Loop over the functions active on the box, direction 0 fastest
    for (int i_2 = first[2]; i_2 <= last[2]; ++i_2) {
        for (int i_1 = first[1]; i_1 <= last[1]; ++i_1) {
            for (int i_0 = first[0]; i_0 <= last[0]; ++i_0) {
                part.row_of({i_0, i_1, i_2}, of_part);
                whole.row_of({i_0, i_1, i_2}, of_whole);

                CAPTURE(i_0, i_1, i_2);
                REQUIRE(of_part == of_whole);
            }
        }
    }
}

TEST_CASE("The row of a function in the mass adds up to its integral, and in "
          "the Laplacian to zero",
          "[separable_bilinear_form]")
{
    // The same basis for both functions
    const std::array<BSpline, 3> bases = test_bases();

    const SeparableBilinearForm<3> mass_form =
        form_of(bases, bases, {{{0, 0, 0}, {0, 0, 0}, 1.0}});
    const SeparableBilinearForm<3> laplacian_form =
        form_of(bases, bases,
                {{{1, 0, 0}, {1, 0, 0}, 1.0},
                 {{0, 1, 0}, {0, 1, 0}, 1.0},
                 {{0, 0, 1}, {0, 0, 1}, 1.0}});

    const std::array<int, 3> num_functions{
        bases[0].knot_vector().num_functions(),
        bases[1].knot_vector().num_functions(),
        bases[2].knot_vector().num_functions()};

    std::vector<double> mass;
    std::vector<double> laplacian;
    double mass_error = 0.0;
    double laplacian_error = 0.0;

    // Loop over the functions i of the space
    for (int i = 0; i < num_functions[0] * num_functions[1] * num_functions[2];
         ++i) {
        const std::array<int, 3> function = multi_index<3>(i, num_functions);

        mass_form.row_of(function, mass);
        laplacian_form.row_of(function, laplacian);

        // The functions add up to one, so the row of the mass adds up to
        // the integral of its function, the product of one per direction,
        // and a constant has no gradient
        double integral = 1.0;
        double mass_sum = 0.0;
        double laplacian_sum = 0.0;
        double largest = 0.0;

        for (int k = 0; k < 3; ++k) {
            integral *= integral_of(bases[k].knot_vector(), function[k]);
        }

        for (std::size_t c = 0; c < mass.size(); ++c) {
            mass_sum += mass[c];
            laplacian_sum += laplacian[c];
            largest = std::max(largest, std::abs(laplacian[c]));
        }

        mass_error =
            std::max(mass_error, std::abs(mass_sum - integral) / integral);
        laplacian_error =
            std::max(laplacian_error, std::abs(laplacian_sum) / largest);
    }

    REQUIRE(mass_error <= tolerance);
    REQUIRE(laplacian_error <= tolerance);
}

TEST_CASE("The masses of the elements of every rank add up to the size of "
          "the domain",
          "[separable_bilinear_form]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // 5 x 3 elements of unequal lengths on [0, 4] x [1, 3]
    const std::vector<double> breakpoints_0{0.0, 0.5, 1.5, 2.0, 3.5, 4.0};
    const std::vector<double> breakpoints_1{1.0, 1.25, 2.0, 3.0};
    const TensorBSpline<2> test(
        {basis_over(2, breakpoints_0, 1), basis_over(3, breakpoints_1, 2)});
    const TensorBSpline<2> trial(
        {basis_over(3, breakpoints_0, 2), basis_over(1, breakpoints_1, 1)});

    // Each rank integrates on the elements of its box, and on no other
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const CartesianPartition<2>::Box box = elements.owned_box();
    const SeparableBilinearForm<2> mass_form(
        test, trial, box.begin, box.end,
        Quadrature<2>({GaussLegendre(4), GaussLegendre(4)}),
        {{{0, 0}, {0, 0}, 1.0}});

    Eigen::MatrixXd mass;
    double owned_size = 0.0;

    // Loop over the elements e_1 of the box along direction 1
    for (int e_1 = box.begin[1]; e_1 < box.end[1]; ++e_1) {
        // Loop over the elements e_0 of the box along direction 0
        for (int e_0 = box.begin[0]; e_0 < box.end[0]; ++e_0) {
            mass_form.matrix_on({e_0, e_1}, mass);
            owned_size += mass.sum();
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    double domain_size = 0.0;
    MPI_Allreduce(&owned_size, &domain_size, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);

    REQUIRE_THAT(domain_size, WithinRel(4.0 * 2.0, tolerance));
}

TEST_CASE("The form of two spaces is the form of their bases on the elements "
          "of the rank",
          "[separable_bilinear_form]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // 5 x 3 elements of unequal lengths, with other degrees and continuity
    // for the trial functions
    const std::vector<double> breakpoints_0{0.0, 0.5, 1.5, 2.0, 3.5, 4.0};
    const std::vector<double> breakpoints_1{1.0, 1.25, 2.0, 3.0};
    const std::array<BSpline, 2> test{basis_over(2, breakpoints_0, 1),
                                      basis_over(3, breakpoints_1, 2)};
    const std::array<BSpline, 2> trial{basis_over(3, breakpoints_0, 2),
                                       basis_over(1, breakpoints_1, 1)};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(3)});
    const std::vector<BilinearTerm<2>> terms{{{0, 0}, {0, 0}, 1.0},
                                             {{1, 0}, {0, 1}, -2.0}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const FunctionSpace<2> test_space(
        {test[0].knot_vector(), test[1].knot_vector()}, elements);
    const FunctionSpace<2> trial_space(
        {trial[0].knot_vector(), trial[1].knot_vector()}, elements);

    // The form of the spaces, and that of bases built apart on the box of
    // elements that the rank owns
    const CartesianPartition<2>::Box box = elements.owned_box();
    const SeparableBilinearForm<2> of_spaces(test_space, trial_space,
                                             quadrature, terms);
    const SeparableBilinearForm<2> of_bases(TensorBSpline<2>(test),
                                            TensorBSpline<2>(trial), box.begin,
                                            box.end, quadrature, terms);

    // Both integrate alike, so their values are equal to the last bit
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd expected_matrix;
    int same_matrices = 1;

    // Loop over the elements e_1 of the box along direction 1
    for (int e_1 = box.begin[1]; e_1 < box.end[1]; ++e_1) {
        // Loop over the elements e_0 of the box along direction 0
        for (int e_0 = box.begin[0]; e_0 < box.end[0]; ++e_0) {
            of_spaces.matrix_on({e_0, e_1}, matrix);
            of_bases.matrix_on({e_0, e_1}, expected_matrix);

            if (matrix.rows() != expected_matrix.rows()
                || matrix.cols() != expected_matrix.cols()
                || matrix != expected_matrix) {
                same_matrices = 0;
            }
        }
    }

    const auto [first, last] = test_space.owned_functions();
    std::vector<double> row;
    std::vector<double> expected_row;
    int same_rows = 1;

    // Loop over the functions i_1 that the rank owns along direction 1
    for (int i_1 = first[1]; i_1 < last[1]; ++i_1) {
        // Loop over the functions i_0 that the rank owns along direction 0
        for (int i_0 = first[0]; i_0 < last[0]; ++i_0) {
            of_spaces.row_of({i_0, i_1}, row);
            of_bases.row_of({i_0, i_1}, expected_row);

            if (row != expected_row) {
                same_rows = 0;
            }
        }
    }

    // Reduced across the ranks before asserting, so that all agree
    MPI_Allreduce(MPI_IN_PLACE, &same_matrices, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &same_rows, 1, MPI_INT, MPI_LAND,
                  MPI_COMM_WORLD);

    REQUIRE(same_matrices == 1);
    REQUIRE(same_rows == 1);
}

TEST_CASE("The form of two spaces on other elements is refused",
          "[separable_bilinear_form]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // A test space on 5 x 3 elements, and trial spaces with a breakpoint of
    // the first direction moved, or with an element less in the second one
    const std::vector<double> breakpoints_0{0.0, 0.5, 1.5, 2.0, 3.5, 4.0};
    const std::vector<double> moved_0{0.0, 0.5, 1.5, 2.25, 3.5, 4.0};
    const std::vector<double> breakpoints_1{1.0, 1.25, 2.0, 3.0};
    const std::vector<double> fewer_1{1.0, 2.0, 3.0};
    const Quadrature<2> quadrature({GaussLegendre(4), GaussLegendre(3)});
    const std::vector<BilinearTerm<2>> terms{{{0, 0}, {0, 0}, 1.0}};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const CartesianPartition<2> fewer_elements(MPI_COMM_WORLD, {5, 2},
                                               grids.at(size));
    const FunctionSpace<2> test({basis_over(2, breakpoints_0, 1).knot_vector(),
                                 basis_over(3, breakpoints_1, 2).knot_vector()},
                                elements);
    const FunctionSpace<2> same({basis_over(3, breakpoints_0, 2).knot_vector(),
                                 basis_over(1, breakpoints_1, 1).knot_vector()},
                                elements);
    const FunctionSpace<2> moved(
        {basis_over(3, moved_0, 2).knot_vector(),
         basis_over(1, breakpoints_1, 1).knot_vector()},
        elements);
    const FunctionSpace<2> fewer({basis_over(3, breakpoints_0, 2).knot_vector(),
                                  basis_over(1, fewer_1, 1).knot_vector()},
                                 fewer_elements);

    // The elements of the spaces are the same on every rank, so all the
    // ranks throw alike, before anything is integrated
    REQUIRE_NOTHROW(SeparableBilinearForm<2>(test, same, quadrature, terms));
    REQUIRE_THROWS_AS(SeparableBilinearForm<2>(test, moved, quadrature, terms),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(SeparableBilinearForm<2>(test, fewer, quadrature, terms),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(SeparableBilinearForm<2>(fewer, test, quadrature, terms),
                      std::invalid_argument);
}

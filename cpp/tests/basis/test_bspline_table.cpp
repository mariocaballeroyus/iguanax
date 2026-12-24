/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/bspline_table.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>

using iguanax::BSpline;
using iguanax::BSplineTable;
using iguanax::CartesianPartition;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::Side;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in a derivative, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Bases of several degrees, with uniform, non-uniform and repeated
///        knots
std::vector<BSpline> test_bases()
{
    return {
        // Degree zero
        BSpline(KnotVector(0, {0.0, 1.0, 2.0, 3.0})),
        // Linear, with an interior knot repeated p + 1 times
        BSpline(KnotVector(1, {0.0, 0.0, 0.5, 0.5, 1.0, 1.0})),
        // Quadratic, with a double interior knot
        BSpline(KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 3.0, 3.0})),
        // Cubic, with non-uniform knots
        BSpline(
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 0.2, 0.7, 1.0, 1.0, 1.0, 1.0})),
        // Quartic, with a triple interior knot
        BSpline(KnotVector(4, {0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.3, 0.3, 1.0, 1.0,
                               1.0, 1.0, 1.0})),
    };
}

/// @brief Points of an element, given on the reference interval [0, 1]
std::vector<double> points_on(const KnotVector& knot_vector,
                              int element,
                              std::span<const double> reference)
{
    const std::span<const double> knots = knot_vector.knots();
    const int s = knot_vector.element_span(element);
    const double a = knots[s];
    const double h = knots[s + 1] - a;

    std::vector<double> points;

    for (const double x : reference) {
        points.push_back(a + h * x);
    }

    return points;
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

} // namespace

TEST_CASE("A table holds the derivatives at the points of each element",
          "[bspline_table]")
{
    // Four orders, of which those above the degree vanish
    const int num_orders = 4;

    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();

        // One point more than active functions, so that no view is square
        const GaussLegendre rule(knot_vector.num_active() + 1);

        // A range that leaves out the first element
        const int begin = 1;
        const int end = knot_vector.num_elements();
        const BSplineTable table(basis, begin, end, rule.points(), num_orders);

        std::vector<Eigen::MatrixXd> expected(num_orders);

        for (int e = begin; e < end; ++e) {
            basis.derivatives_on(e, points_on(knot_vector, e, rule.points()),
                                 expected);

            for (int k = 0; k < num_orders; ++k) {
                CAPTURE(knot_vector.degree(), e, k);
                REQUIRE(difference(table.factor_on(e, k), expected[k])
                        <= tolerance);
            }
        }

        // A rank with no elements holds an empty table
        REQUIRE_NOTHROW(BSplineTable(basis, end, end, rule.points(), 1));
    }
}

TEST_CASE("A table at the element ends is continuous where the functions are",
          "[bspline_table]")
{
    // The start and the end of every element
    const std::array<double, 2> ends{0.0, 1.0};

    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();
        const int degree = knot_vector.degree();
        const int num_elements = knot_vector.num_elements();
        const BSplineTable table(basis, 0, num_elements, ends, degree + 1);

        for (int e = 0; e + 1 < num_elements; ++e) {
            // The knot between two elements repeats m times, and the
            // functions are p - m times differentiable across it
            const int m =
                knot_vector.element_span(e + 1) - knot_vector.element_span(e);

            for (int k = 0; k <= degree - m; ++k) {
                // The two elements share p - m + 1 functions: the last of
                // one at its end and the first of the next at its start
                const int shared = degree - m + 1;

                CAPTURE(degree, e, k);
                REQUIRE(
                    difference(table.factor_on(e, k).col(1).tail(shared),
                               table.factor_on(e + 1, k).col(0).head(shared))
                    <= tolerance);
            }
        }
    }
}

TEST_CASE("A table at an end of the elements holds the derivatives at the "
          "knot",
          "[bspline_table]")
{
    // Four orders, of which those above the degree vanish
    const int num_orders = 4;

    // The start of every element, as a reference point
    const std::array<double, 1> start{0.0};

    // Loop over the bases
    for (const BSpline& basis : test_bases()) {
        const KnotVector& knot_vector = basis.knot_vector();
        const std::span<const double> knots = knot_vector.knots();

        // A range that leaves out the first element
        const int begin = 1;
        const int end = knot_vector.num_elements();
        const BSplineTable lower(basis, begin, end, Side::lower, num_orders);
        const BSplineTable upper(basis, begin, end, Side::upper, num_orders);
        const BSplineTable at_start(basis, begin, end, start, num_orders);

        std::vector<Eigen::MatrixXd> at_lower_knot(num_orders);
        std::vector<Eigen::MatrixXd> at_upper_knot(num_orders);

        // Loop over the elements e of the range
        for (int e = begin; e < end; ++e) {
            // The element lies between the knots t_s and t_{s+1}
            const int s = knot_vector.element_span(e);

            basis.derivatives_on(e, {&knots[s], 1}, at_lower_knot);
            basis.derivatives_on(e, {&knots[s + 1], 1}, at_upper_knot);

            // Loop over the orders k
            for (int k = 0; k < num_orders; ++k) {
                CAPTURE(knot_vector.degree(), e, k);

                // One point per element, the knot of that side
                REQUIRE(difference(lower.factor_on(e, k), at_lower_knot[k])
                        <= tolerance);
                REQUIRE(difference(upper.factor_on(e, k), at_upper_knot[k])
                        <= tolerance);

                // The start of an element is the reference point 0 exactly,
                // so both tables agree there to the last bit
                REQUIRE(
                    difference(lower.factor_on(e, k), at_start.factor_on(e, k))
                    == 0.0);
            }
        }

        // A rank with no elements holds an empty table
        REQUIRE_NOTHROW(BSplineTable(basis, end, end, Side::upper, 1));
    }
}

TEST_CASE("A table at an end of the elements takes the knot itself, where "
          "the functions that vanish are exactly zero",
          "[bspline_table]")
{
    // Elements whose start plus their length is not their end, in floating
    // point
    const auto [a, b] = GENERATE(std::pair<double, double>{0.1, 0.45},
                                 std::pair<double, double>{0.2, 0.85});
    CAPTURE(a, b);
    REQUIRE(a + (b - a) != b);

    // Degree 1 on the elements [a, b] and [b, 1]: each has two functions,
    // one of which vanishes at each of its ends
    const BSpline basis(KnotVector(1, {a, a, b, 1.0, 1.0}));
    const BSplineTable lower(basis, 0, 2, Side::lower, 2);
    const BSplineTable upper(basis, 0, 2, Side::upper, 2);

    // Loop over the two elements e
    for (int e = 0; e < 2; ++e) {
        CAPTURE(e);

        // At its start the second function vanishes, and at its end the
        // first one
        REQUIRE(lower.factor_on(e, 0).rows() == 2);
        REQUIRE(lower.factor_on(e, 0).cols() == 1);
        REQUIRE(lower.factor_on(e, 0)(1, 0) == 0.0);
        REQUIRE(upper.factor_on(e, 0)(0, 0) == 0.0);

        // The other one is one there
        REQUIRE(std::abs(lower.factor_on(e, 0)(0, 0) - 1.0) <= tolerance);
        REQUIRE(std::abs(upper.factor_on(e, 0)(1, 0) - 1.0) <= tolerance);
    }
}

TEST_CASE("The tables of each direction give the tensor-product basis on the "
          "elements of each rank",
          "[bspline_table]")
{
    const int size = num_ranks();

    // 4 x 3 x 2 elements of different lengths, with degrees 2, 3 and 1 and
    // a double knot in direction 0
    const TensorBSpline<3> basis(
        {BSpline(
             KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0})),
         BSpline(KnotVector(
             3, {1.0, 1.0, 1.0, 1.0, 1.25, 2.0, 4.0, 4.0, 4.0, 4.0})),
         BSpline(KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5}))});

    // A grid of ranks on 4 x 3 x 2 elements for each number of ranks the
    // tests run on
    const std::map<int, CartesianPartition<3>::MultiIndex> grids{
        {1, {1, 1, 1}},
        {2, {1, 2, 1}},
        {3, {3, 1, 1}},
        {4, {2, 1, 2}},
        {8, {2, 2, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<3> partition(MPI_COMM_WORLD, {4, 3, 2},
                                          grids.at(size));

    // Each rank tabulates each direction on its own range of elements, at a
    // number of points that differs from that of the active functions
    const std::array<GaussLegendre, 3> rules{GaussLegendre(2), GaussLegendre(3),
                                             GaussLegendre(4)};
    const auto [begin, end] = partition.owned_box();

    const std::array<BSplineTable, 3> tables{
        BSplineTable(basis.bspline(0), begin[0], end[0], rules[0].points(), 3),
        BSplineTable(basis.bspline(1), begin[1], end[1], rules[1].points(), 3),
        BSplineTable(basis.bspline(2), begin[2], end[2], rules[2].points(), 3)};

    // Order of the derivative in each direction of the values, the three
    // gradients and the six Hessians, as the basis orders them
    const std::array<std::array<int, 3>, 10> orders{{{0, 0, 0},
                                                     {1, 0, 0},
                                                     {0, 1, 0},
                                                     {0, 0, 1},
                                                     {2, 0, 0},
                                                     {0, 2, 0},
                                                     {0, 0, 2},
                                                     {1, 1, 0},
                                                     {1, 0, 1},
                                                     {0, 1, 1}}};

    TensorBSpline<3>::DerivativeFactors factors;
    TensorBSpline<3>::Factors value_factors;
    TensorBSpline<3>::Gradients gradients;
    TensorBSpline<3>::Hessians hessians;
    Eigen::MatrixXd values;
    Eigen::MatrixXd product;

    const std::array<const Eigen::MatrixXd*, 10> expected{
        &values,      &gradients[0], &gradients[1], &gradients[2],
        &hessians[0], &hessians[1],  &hessians[2],  &hessians[3],
        &hessians[4], &hessians[5]};

    double error = 0.0;
    int num_elements = 0;

    // Loop over the elements e_2 of direction 2
    for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
        // Loop over the elements e_1 of direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const std::array<int, 3> element{e_0, e_1, e_2};
                std::array<std::vector<double>, 3> points;

                for (int k = 0; k < 3; ++k) {
                    points[k] = points_on(basis.bspline(k).knot_vector(),
                                          element[k], rules[k].points());
                }

                const TensorBSpline<3>::PointGrid grid{points[0], points[1],
                                                       points[2]};

                basis.evaluate_on(element, grid, value_factors, values);
                basis.gradients_on(element, grid, factors, gradients);
                basis.hessians_on(element, grid, factors, hessians);

                // Loop over the derivatives c, each the Kronecker product
                // of the factors of its orders
                for (std::size_t c = 0; c < orders.size(); ++c) {
                    kronecker_product<3>(
                        {tables[0].factor_on(e_0, orders[c][0]),
                         tables[1].factor_on(e_1, orders[c][1]),
                         tables[2].factor_on(e_2, orders[c][2])},
                        product);

                    error = std::max(error, difference(product, *expected[c]));
                }

                ++num_elements;
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    MPI_Allreduce(MPI_IN_PLACE, &num_elements, 1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    // Every element of the grid was compared, by the rank that owns it
    REQUIRE(num_elements == 4 * 3 * 2);
    REQUIRE(error <= tolerance);
}

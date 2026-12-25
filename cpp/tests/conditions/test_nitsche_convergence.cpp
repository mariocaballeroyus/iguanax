/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/linear_solver.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::assemble;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearSolver;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::NitscheCondition;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::TensorBSpline;
using iguanax::Vector;

namespace
{

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief A grid of ranks on 4 elements per direction or more, for each
///        number of ranks the tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief The same in three directions
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief The same entry in each direction
template<int d, typename T> std::array<T, d> in_each_direction(const T& entry)
{
    if constexpr (d == 2) {
        return {entry, entry};
    }
    else {
        return {entry, entry, entry};
    }
}

/// @brief Knot vector of a degree on a number of elements of the same
///        length, which fill [0, 1]
KnotVector uniform(int degree, int num_elements)
{
    std::vector<double> knots(degree + 1, 0.0);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back(static_cast<double>(e) / num_elements);
    }

    knots.insert(knots.end(), degree + 1, 1.0);

    return KnotVector(degree, knots);
}

/// @brief The solution of the tests at a point, and its gradient:
///        u = sin(3 x + 0.3) cos(2 y + 0.1), by exp(z / 2) in three
///        directions. It is no polynomial, and neither it nor its normal
///        derivative vanishes on a face of the unit box
template<int d>
double solution_at(const Eigen::MatrixXd& points,
                   Eigen::Index q,
                   std::array<double, d>& gradient)
{
    const double sine = std::sin(3.0 * points(0, q) + 0.3);
    const double cosine = std::cos(2.0 * points(1, q) + 0.1);
    const double third = d == 3 ? std::exp(0.5 * points(d - 1, q)) : 1.0;

    gradient[0] = 3.0 * std::cos(3.0 * points(0, q) + 0.3) * cosine * third;
    gradient[1] = -2.0 * sine * std::sin(2.0 * points(1, q) + 0.1) * third;

    if constexpr (d == 3) {
        gradient[2] = 0.5 * sine * cosine * third;
    }

    return sine * cosine * third;
}

/// @brief Minus the Laplacian of the solution over the solution: 9 + 4,
///        less 1 / 4 in three directions
template<int d> constexpr double source_factor = d == 3 ? 12.75 : 13.0;

/// @brief Norm in L2 and seminorm in H1 of the solution itself on the unit
///        box, in closed form: products of the integrals over [0, 1] of
///        the squares of its factors and of their derivatives
template<int d> std::array<double, 2> norms_of_solution()
{
    // Integrals of sin^2(a u + b) and of cos^2(a u + b)
    const double sine_3 = 0.5 - (std::sin(6.6) - std::sin(0.6)) / 12.0;
    const double cosine_3 = 1.0 - sine_3;
    const double cosine_2 = 0.5 + (std::sin(4.2) - std::sin(0.2)) / 8.0;
    const double sine_2 = 1.0 - cosine_2;

    // Integral of exp(z), in three directions
    const double third = d == 3 ? std::numbers::e - 1.0 : 1.0;

    const double squared = sine_3 * cosine_2 * third;
    const double squared_gradient =
        (9.0 * cosine_3 * cosine_2 + 4.0 * sine_3 * sine_2) * third
        + (d == 3 ? 0.25 * squared : 0.0);

    return {std::sqrt(squared), std::sqrt(squared_gradient)};
}

/// @brief Norm in L2 and seminorm in H1 of the difference between the
///        solution and the function of a space with the values of a vector,
///        whose ghosts are up to date. Each rank integrates on its own
///        elements with a rule of a number of points per direction, and the
///        squares are added over the ranks of the space
template<int d>
std::array<double, 2> error_norms(const FunctionSpace<d>& space,
                                  const Vector& vector,
                                  int num_points)
{
    const TensorBSpline<d>& basis = space.basis();
    const GaussLegendre rule(num_points);
    const Quadrature<d> quadrature(in_each_direction<d, GaussLegendre>(rule));
    const Quadrature<1> univariate({rule});
    const std::span<const double> local_values = vector.local_values();

    const typename CartesianPartition<d>::Box owned =
        space.elements().owned_box();

    std::array<int, d> sizes;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        sizes[k] = owned.end[k] - owned.begin[k];
        num_elements *= sizes[k];
    }

    Eigen::MatrixXd points;
    Eigen::VectorXd weights;
    std::array<Eigen::MatrixXd, d> points_of;
    Eigen::VectorXd weights_of;
    typename TensorBSpline<d>::PointGrid grid;
    typename TensorBSpline<d>::Factors factors;
    typename TensorBSpline<d>::DerivativeFactors derivative_factors;
    typename TensorBSpline<d>::Gradients gradients;
    Eigen::MatrixXd values;
    Eigen::VectorXd coefficients;
    std::array<double, d> gradient;

    std::array<double, 2> squares{0.0, 0.0};

    // Loop over the elements e of the rank, in the order of the space:
    // their box with direction 0 fastest
    for (std::int32_t e = 0; e < num_elements; ++e) {
        std::array<int, d> element;
        std::array<double, d> lower;
        std::array<double, d> upper;
        int rest = e;

        // Loop over the directions k of the element
        for (int k = 0; k < d; ++k) {
            element[k] = owned.begin[k] + rest % sizes[k];
            rest /= sizes[k];

            const KnotVector& knot_vector = basis.bspline(k).knot_vector();
            const int span = knot_vector.element_span(element[k]);

            lower[k] = knot_vector.knots()[span];
            upper[k] = knot_vector.knots()[span + 1];

            univariate.map_to({lower[k]}, {upper[k]}, points_of[k], weights_of);
            grid[k] = {points_of[k].data(),
                       static_cast<std::size_t>(points_of[k].cols())};
        }

        quadrature.map_to(lower, upper, points, weights);
        basis.evaluate_on(element, grid, factors, values);
        basis.gradients_on(element, grid, derivative_factors, gradients);

        // Coefficients of the functions active on the element
        const std::span<const std::int32_t> dofs = space.dofs_on(e);
        coefficients.resize(static_cast<Eigen::Index>(dofs.size()));

        // Loop over the functions r active on the element
        for (std::size_t r = 0; r < dofs.size(); ++r) {
            coefficients(static_cast<Eigen::Index>(r)) =
                local_values[static_cast<std::size_t>(dofs[r])];
        }

        // Loop over the points q of the element
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            const double exact = solution_at<d>(points, q, gradient);
            const double difference = values.col(q).dot(coefficients) - exact;

            squares[0] += weights(q) * difference * difference;

            // Loop over the directions k of the gradient
            for (int k = 0; k < d; ++k) {
                const double derivative =
                    gradients[k].col(q).dot(coefficients) - gradient[k];

                squares[1] += weights(q) * derivative * derivative;
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, squares.data(), 2, MPI_DOUBLE, MPI_SUM,
                  space.index_map().comm());

    return {std::sqrt(squares[0]), std::sqrt(squares[1])};
}

/// @brief Errors in L2 and in the H1 seminorm of the Poisson problem with
///        the solution of the tests, on uniform knots of a degree with a
///        number of elements per direction, and its values imposed by a
///        method of Nitsche on every face. The forms are integrated with
///        p + 2 points per direction and the errors with p + 4
template<int d>
std::array<double, 2> errors_of(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    int num_elements,
    double theta,
    double chi)
{
    typename CartesianPartition<d>::MultiIndex elements_per_direction;
    elements_per_direction.fill(num_elements);

    const CartesianPartition<d> elements(comm, elements_per_direction,
                                         grid_of_ranks);
    const FunctionSpace<d> space(
        in_each_direction<d, KnotVector>(uniform(degree, num_elements)),
        elements);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));

    Matrix matrix(space, space);
    Vector load(space.index_map());
    Vector solution = load.duplicate();

    // The stiffness, by rows, and the flux of the Laplacian: the gradient
    std::vector<BilinearTerm<d>> terms(d, BilinearTerm<d>{{}, {}, 1.0});
    Flux<d> flux;

    for (int k = 0; k < d; ++k) {
        terms[k].test_orders[k] = 1;
        terms[k].trial_orders[k] = 1;

        FluxTerm<d> term{{}, 1.0};
        term.orders[k] = 1;
        flux[k] = {term};
    }

    const SeparableBilinearForm<d> form(space, space, quadrature, terms);

    assemble(form, space, matrix);

    // The source, minus the Laplacian of the solution
    const LinearForm<d> load_form(space, quadrature, {LinearTerm<d>{{}}});

    assemble(
        load_form, space,
        [](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            std::array<double, d> gradient;

            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, 0) =
                    source_factor<d> * solution_at<d>(points, q, gradient);
            }
        },
        load);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const NitscheCondition<d> condition(space, quadrature, {k, side},
                                                flux, theta, chi);

            assemble(condition, space, matrix);
            assemble(
                condition, space,
                [](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                    std::array<double, d> gradient;

                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        values(q, 0) = solution_at<d>(points, q, gradient);
                    }
                },
                load);
        }
    }

    matrix.finalize();
    load.finalize();

    LinearSolver solver(matrix);
    solver.solve(load, solution);
    solution.update_ghosts();

    return error_norms<d>(space, solution, degree + 4);
}

/// @brief Orders of convergence of a method at a degree, in L2 and in the
///        H1 seminorm, between 4 and 8 elements per direction. The errors
///        are added over the ranks, so every rank has the same orders
template<int d>
std::array<double, 2> orders_of(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    double theta,
    double chi)
{
    const std::array<double, 2> coarse =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks, degree, 4, theta, chi);
    const std::array<double, 2> fine =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks, degree, 8, theta, chi);

    // Halving the elements divides an error of order r by 2^r
    return {std::log2(coarse[0] / fine[0]), std::log2(coarse[1] / fine[1])};
}

/// @brief Differences, relative to their size, between the errors of a
///        problem solved by all the ranks and those of the same problem
///        solved by the calling rank alone
template<int d>
std::array<double, 2> differences_alone(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    double theta,
    double chi)
{
    typename CartesianPartition<d>::MultiIndex one_rank;
    one_rank.fill(1);

    const std::array<double, 2> together =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks, degree, 4, theta, chi);
    const std::array<double, 2> alone =
        errors_of<d>(MPI_COMM_SELF, one_rank, degree, 4, theta, chi);

    return {std::abs(together[0] - alone[0]) / alone[0],
            std::abs(together[1] - alone[1]) / alone[1]};
}

} // namespace

TEST_CASE("The norms of an error computed by the tests are those of the "
          "solution when the function is zero",
          "[nitsche_convergence]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // On 4 elements per direction, a rule of 7 points integrates the
    // squares of the solution and of its gradient to round-off
    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {4, 4},
                                             grids_2d.at(size));
        const FunctionSpace<2> space(
            in_each_direction<2, KnotVector>(uniform(2, 4)), elements);

        Vector zero(space.index_map());
        zero.finalize();
        zero.update_ghosts();

        const std::array<double, 2> norms = error_norms<2>(space, zero, 7);
        const std::array<double, 2> exact = norms_of_solution<2>();

        REQUIRE(std::abs(norms[0] - exact[0]) <= 1e-10 * exact[0]);
        REQUIRE(std::abs(norms[1] - exact[1]) <= 1e-10 * exact[1]);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 4, 4},
                                             grids_3d.at(size));
        const FunctionSpace<3> space(
            in_each_direction<3, KnotVector>(uniform(2, 4)), elements);

        Vector zero(space.index_map());
        zero.finalize();
        zero.update_ghosts();

        const std::array<double, 2> norms = error_norms<3>(space, zero, 7);
        const std::array<double, 2> exact = norms_of_solution<3>();

        REQUIRE(std::abs(norms[0] - exact[0]) <= 1e-10 * exact[0]);
        REQUIRE(std::abs(norms[1] - exact[1]) <= 1e-10 * exact[1]);
    }
}

TEST_CASE("The Poisson problem with its values imposed by Nitsche's method "
          "converges at the orders of the degree",
          "[nitsche_convergence]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The symmetric, the skew-symmetric and the penalty-free method, each
    // the factor of its adjoint term and the constant of its penalty
    const std::array<std::array<double, 2>, 3> methods{
        {{1.0, 2.0}, {-1.0, 2.0}, {-1.0, 0.0}}};

    // Between 4 and 8 elements per direction, the orders are above p + 0.7
    // in L2 and above p - 0.2 in the H1 seminorm. The order p + 1 in L2 is
    // proven for the symmetric method. For the skew-symmetric one, with or
    // without a penalty, the proven order is lower by a half, and p + 1 is
    // what smooth solutions show: the test holds it as an observation
    SECTION("In two directions")
    {
        // Loop over the methods
        for (const std::array<double, 2>& method : methods) {
            // Loop over the degrees p
            for (int degree = 1; degree <= 3; ++degree) {
                const std::array<double, 2> orders = orders_of<2>(
                    grids_2d.at(size), degree, method[0], method[1]);

                CAPTURE(method[0], method[1], degree);
                REQUIRE(orders[0] > degree + 0.7);
                REQUIRE(orders[1] > degree - 0.2);
            }
        }
    }

    SECTION("In three directions")
    {
        // Loop over the methods
        for (const std::array<double, 2>& method : methods) {
            // Loop over the degrees p
            for (int degree = 1; degree <= 3; ++degree) {
                const std::array<double, 2> orders = orders_of<3>(
                    grids_3d.at(size), degree, method[0], method[1]);

                CAPTURE(method[0], method[1], degree);
                REQUIRE(orders[0] > degree + 0.7);
                REQUIRE(orders[1] > degree - 0.2);
            }
        }
    }
}

TEST_CASE("The errors of Nitsche's method are those of each rank alone",
          "[nitsche_convergence]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Every rank solves the problem again on its own, and the outcome is
    // reduced over the ranks before it is asserted. The errors agree to
    // 1e-8 of their size: round-off is small against the solution, not
    // against its error
    SECTION("In two directions")
    {
        const std::array<double, 2> symmetric =
            differences_alone<2>(grids_2d.at(size), 3, 1.0, 2.0);
        const std::array<double, 2> penalty_free =
            differences_alone<2>(grids_2d.at(size), 2, -1.0, 0.0);

        INFO("differences " << symmetric[0] << ", " << symmetric[1] << ", "
                            << penalty_free[0] << " and " << penalty_free[1]);
        REQUIRE(on_every_rank(symmetric[0] <= 1e-8 && symmetric[1] <= 1e-8));
        REQUIRE(
            on_every_rank(penalty_free[0] <= 1e-8 && penalty_free[1] <= 1e-8));
    }

    SECTION("In three directions")
    {
        const std::array<double, 2> symmetric =
            differences_alone<3>(grids_3d.at(size), 2, 1.0, 2.0);
        const std::array<double, 2> penalty_free =
            differences_alone<3>(grids_3d.at(size), 1, -1.0, 0.0);

        INFO("differences " << symmetric[0] << ", " << symmetric[1] << ", "
                            << penalty_free[0] << " and " << penalty_free[1]);
        REQUIRE(on_every_rank(symmetric[0] <= 1e-8 && symmetric[1] <= 1e-8));
        REQUIRE(
            on_every_rank(penalty_free[0] <= 1e-8 && penalty_free[1] <= 1e-8));
    }
}

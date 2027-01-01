/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/flux.hpp>
#include <iguanax/conditions/skeleton_ghost_penalty.hpp>
#include <iguanax/conditions/skeleton_nitsche_condition.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/element_weights.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/linear_solver.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscmat.h>
#include <petscvec.h>

using iguanax::assemble;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::ElementWeights;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearSolver;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::SkeletonGhostPenalty;
using iguanax::SkeletonNitscheCondition;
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

/// @brief Stops every rank when a PETSc call fails
void check(PetscErrorCode code)
{
    PetscCallAbort(MPI_COMM_WORLD, code);
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief A grid of ranks on 6 elements per direction or more, for each
///        number of ranks the tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief The same in three directions
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief Length of the elements of each direction of a coarse grid, which
///        are not cubes
constexpr std::array<double, 3> lengths{0.125, 0.2, 0.25};

/// @brief Constant of the ghost penalty of the tests
constexpr double kappa = 1.5;

/// @brief Weights of the cut elements of the tests, in turn: two fractions
///        and a tiny one
constexpr std::array<double, 3> fractions{0.75, 0.25, 1e-8};

/// @brief Number of elements around the full ones, up to each face of a
///        grid: the layer next to them, which may be cut, and an empty one
constexpr int margin = 2;

/// @brief Number of full elements of a coarse grid in each direction
template<int d> std::array<int, d> coarse_box()
{
    if constexpr (d == 1) {
        return {4};
    }
    else if constexpr (d == 2) {
        return {4, 4};
    }
    else {
        return {3, 3, 2};
    }
}

/// @brief Uniform knot vector of a degree on some elements of a length,
///        whose full ones start at zero: on every grid they cover the same
///        box
KnotVector uniform(int degree, int num_elements, double length)
{
    std::vector<double> knots(degree + 1, -margin * length);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back((e - margin) * length);
    }

    knots.insert(knots.end(), degree + 1, (num_elements - margin) * length);

    return KnotVector(degree, knots);
}

/// @brief Uniform knot vectors of a degree on a grid, each element of a
///        coarse grid cut in a number of them along every direction
template<int d>
std::array<KnotVector, d> knots_of(int degree,
                                   const std::array<int, d>& num_elements,
                                   int refinement)
{
    if constexpr (d == 1) {
        return {uniform(degree, num_elements[0], lengths[0] / refinement)};
    }
    else if constexpr (d == 2) {
        return {uniform(degree, num_elements[0], lengths[0] / refinement),
                uniform(degree, num_elements[1], lengths[1] / refinement)};
    }
    else {
        return {uniform(degree, num_elements[0], lengths[0] / refinement),
                uniform(degree, num_elements[1], lengths[1] / refinement),
                uniform(degree, num_elements[2], lengths[2] / refinement)};
    }
}

/// @brief The same entry in each direction
template<int d, typename T> std::array<T, d> in_each_direction(const T& entry)
{
    if constexpr (d == 1) {
        return {entry};
    }
    else if constexpr (d == 2) {
        return {entry, entry};
    }
    else {
        return {entry, entry, entry};
    }
}

/// @brief The solution of the tests at a point, and its gradient:
///        u = sin(3 x + 0.3), by cos(2 y + 0.1) in two directions and by
///        exp(z / 2) as well in three. It is no polynomial, and neither it
///        nor its normal derivative vanishes on a face of a box
template<int d>
double solution_at(const Eigen::MatrixXd& points,
                   Eigen::Index q,
                   std::array<double, d>& gradient)
{
    const double sine = std::sin(3.0 * points(0, q) + 0.3);
    const double derivative = 3.0 * std::cos(3.0 * points(0, q) + 0.3);

    if constexpr (d == 1) {
        gradient[0] = derivative;

        return sine;
    }
    else {
        const double cosine = std::cos(2.0 * points(1, q) + 0.1);
        const double third = d == 3 ? std::exp(0.5 * points(d - 1, q)) : 1.0;

        gradient[0] = derivative * cosine * third;
        gradient[1] = -2.0 * sine * std::sin(2.0 * points(1, q) + 0.1) * third;

        if constexpr (d == 3) {
            gradient[2] = 0.5 * sine * cosine * third;
        }

        return sine * cosine * third;
    }
}

/// @brief Minus the Laplacian of the solution over the solution: 9, with 4
///        more from two directions on, and 1 / 4 less in three
template<int d>
constexpr double source_factor = d == 1 ? 9.0 : (d == 2 ? 13.0 : 12.75);

/// @brief The source of the problem at the points of an element
template<int d>
void source_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    std::array<double, d> gradient;

    // Loop over the points q of the element
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        values(q, 0) = source_factor<d> * solution_at<d>(points, q, gradient);
    }
}

/// @brief The values to impose at the points of a face: the solution
template<int d>
void values_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    std::array<double, d> gradient;

    // Loop over the points q of the face
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        values(q, 0) = solution_at<d>(points, q, gradient);
    }
}

/// @brief Terms of the stiffness of the Laplacian
template<int d> std::vector<BilinearTerm<d>> stiffness_terms()
{
    std::vector<BilinearTerm<d>> terms(d, BilinearTerm<d>{{}, {}, 1.0});

    for (int k = 0; k < d; ++k) {
        terms[k].test_orders[k] = 1;
        terms[k].trial_orders[k] = 1;
    }

    return terms;
}

/// @brief Flux of the Laplacian: the gradient
template<int d> Flux<d> gradient_flux()
{
    Flux<d> flux;

    for (int k = 0; k < d; ++k) {
        FluxTerm<d> term{{}, 1.0};

        term.orders[k] = 1;
        flux[k] = {term};
    }

    return flux;
}

/// @brief Norm in L2 and seminorm in H1 of the difference between the
///        solution and the function of a space with the values of a vector,
///        whose ghosts are up to date, with the square of the difference
///        multiplied on each element by its weight. Each rank integrates on
///        its own elements of weight other than zero, with a rule of a
///        number of points per direction, and the squares are added over
///        the ranks of the space
template<int d>
std::array<double, 2> error_norms(const FunctionSpace<d>& space,
                                  const Vector& vector,
                                  std::span<const double> weight_of,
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
        const double weight = weight_of[static_cast<std::size_t>(e)];

        if (weight == 0.0) {
            continue;
        }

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

            squares[0] += weight * weights(q) * difference * difference;

            // Loop over the directions k of the gradient
            for (int k = 0; k < d; ++k) {
                const double derivative =
                    gradients[k].col(q).dot(coefficients) - gradient[k];

                squares[1] += weight * weights(q) * derivative * derivative;
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, squares.data(), 2, MPI_DOUBLE, MPI_SUM,
                  space.index_map().comm());

    return {std::sqrt(squares[0]), std::sqrt(squares[1])};
}

/// @brief What a solve of the problem of the tests gives
struct Solve
{
    /// @brief Errors in L2 and in the H1 seminorm, with the squares
    ///        multiplied by the weights of the elements
    std::array<double, 2> errors;

    /// @brief Number of rows of the matrix, on all the ranks, without an
    ///        entry on the diagonal
    std::int64_t num_empty;

    /// @brief Largest size of a coefficient of the solution, the functions
    ///        that only elements of weight zero hold included
    double largest_coefficient;
};

/// @brief Solves the Poisson problem with the solution of the tests on a
///        uniform grid of a communicator, with the full elements of a coarse
///        grid cut in a number of them along every direction. Around the
///        full elements, up to each face of the grid, lie two layers of
///        elements: an empty one, and next to the full ones another that is
///        empty or, when asked, cut. The stiffness and the source are
///        multiplied by the weights, the values are imposed on the faces
///        where the weights differ, and the ghost penalty is added next to
///        every element that is not full. No function is fixed
template<int d>
Solve solve_on(MPI_Comm comm,
               const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
               int degree,
               int refinement,
               bool cut,
               double theta,
               double chi)
{
    std::array<int, d> num_elements = coarse_box<d>();

    for (int k = 0; k < d; ++k) {
        num_elements[k] = refinement * num_elements[k] + 2 * margin;
    }

    const CartesianPartition<d> elements(comm, num_elements, grid_of_ranks);
    const FunctionSpace<d> space(knots_of<d>(degree, num_elements, refinement),
                                 elements);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));

    // Weight of each element of the rank, in the order of their global
    // indices
    const auto [begin, end] = elements.owned_box();
    std::vector<double> owned(static_cast<std::size_t>(elements.num_owned()));

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        bool full = true;
        bool around = true;
        int sum = 0;
        std::int32_t rest = e;

        // Loop over the directions k of the element
        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];
            const int e_k = begin[k] + rest % width;
            const int first = margin;
            const int last = num_elements[k] - margin;

            rest /= width;
            full = full && first <= e_k && e_k < last;
            around = around && first - 1 <= e_k && e_k <= last;
            sum += e_k;
        }

        owned[static_cast<std::size_t>(e)] =
            full              ? 1.0
            : (cut && around) ? fractions[static_cast<std::size_t>(sum % 3)]
                              : 0.0;
    }

    const ElementWeights<d> weights(elements, owned);

    Matrix matrix(space, space, Pattern::faces);
    Vector load(space.index_map());
    Vector solution = load.duplicate();

    const SeparableBilinearForm<d> form(space, space, quadrature,
                                        stiffness_terms<d>());
    const LinearForm<d> load_form(space, quadrature, {LinearTerm<d>{{}}});
    const SkeletonNitscheCondition<d> condition(space, quadrature,
                                                gradient_flux<d>(), theta, chi);
    const SkeletonGhostPenalty<d> penalty(space, quadrature, kappa);

    assemble(form, space, space, weights, matrix);
    assemble(load_form, space, source_at<d>, weights, load);
    assemble(condition, space, weights, matrix);
    assemble(condition, space, values_at<d>, weights, load);
    assemble(penalty, space, weights, matrix);

    matrix.finalize();
    load.finalize();

    // Rows without an entry on the diagonal: a function that no element of
    // a weight other than zero holds has one, unless the penalty reaches it
    Vec diagonal = nullptr;
    check(MatCreateVecs(matrix.mat(), nullptr, &diagonal));
    check(MatGetDiagonal(matrix.mat(), diagonal));

    PetscInt num_rows = 0;
    check(VecGetLocalSize(diagonal, &num_rows));

    const PetscScalar* entries = nullptr;
    check(VecGetArrayRead(diagonal, &entries));

    std::int64_t num_empty = 0;

    // Loop over the rows that the rank owns
    for (PetscInt row = 0; row < num_rows; ++row) {
        if (entries[row] == 0.0) {
            ++num_empty;
        }
    }

    check(VecRestoreArrayRead(diagonal, &entries));
    check(VecDestroy(&diagonal));

    MPI_Allreduce(MPI_IN_PLACE, &num_empty, 1, MPI_INT64_T, MPI_SUM, comm);

    LinearSolver solver(matrix);
    solver.solve(load, solution);
    solution.update_ghosts();

    PetscReal largest = 0.0;
    check(VecNorm(solution.vec(), NORM_INFINITY, &largest));

    return {error_norms<d>(space, solution, weights.values(), degree + 4),
            num_empty, largest};
}

/// @brief A problem of the tests: the factor of the adjoint term and the
///        constant of the penalty of its method of Nitsche, its degree, and
///        whether the elements around the full ones are cut
struct Problem
{
    /// @brief Factor of the adjoint term of the method
    double theta;

    /// @brief Constant of the penalty of the method
    double chi;

    /// @brief Degree of the space in every direction
    int degree;

    /// @brief Whether the elements around the full ones are cut, or empty
    bool cut;
};

/// @brief What two solves of a problem give, on a grid and with each of its
///        full elements cut in two along every direction
struct Convergence
{
    /// @brief Orders of the errors in L2 and in the H1 seminorm: halving
    ///        the elements divides an error of order r by 2^r
    std::array<double, 2> orders;

    /// @brief Number of rows without an entry on the diagonal, on the two
    ///        grids together
    std::int64_t num_empty;

    /// @brief Largest size of a coefficient of the two solutions
    double largest_coefficient;
};

/// @brief Solves a problem with the full elements of the coarse grid cut in
///        a number of them along every direction, and in twice as many
template<int d>
Convergence convergence_of(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    const Problem& problem,
    int refinement)
{
    const Solve coarse =
        solve_on<d>(MPI_COMM_WORLD, grid_of_ranks, problem.degree, refinement,
                    problem.cut, problem.theta, problem.chi);
    const Solve fine =
        solve_on<d>(MPI_COMM_WORLD, grid_of_ranks, problem.degree,
                    2 * refinement, problem.cut, problem.theta, problem.chi);

    return {{std::log2(coarse.errors[0] / fine.errors[0]),
             std::log2(coarse.errors[1] / fine.errors[1])},
            coarse.num_empty + fine.num_empty,
            std::max(coarse.largest_coefficient, fine.largest_coefficient)};
}

/// @brief Differences, relative to their size, between the errors of a
///        problem solved by all the ranks on a coarse grid and those of the
///        same problem solved by the calling rank alone
template<int d>
std::array<double, 2> differences_alone(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    const Problem& problem)
{
    typename CartesianPartition<d>::MultiIndex one_rank;
    one_rank.fill(1);

    const Solve together =
        solve_on<d>(MPI_COMM_WORLD, grid_of_ranks, problem.degree, 1,
                    problem.cut, problem.theta, problem.chi);
    const Solve alone = solve_on<d>(MPI_COMM_SELF, one_rank, problem.degree, 1,
                                    problem.cut, problem.theta, problem.chi);

    return {std::abs(together.errors[0] - alone.errors[0]) / alone.errors[0],
            std::abs(together.errors[1] - alone.errors[1]) / alone.errors[1]};
}

} // namespace

TEST_CASE("With the ghost penalty, the Poisson problem on full and empty "
          "elements, with or without cut ones between them, has no empty "
          "row, and its solution converges at the orders of the degree with "
          "no function fixed",
          "[skeleton_ghost_penalty_convergence]")
{
    const int size = num_ranks();

    // The orders are above p + 0.7 in L2 and above p - 0.2 in the H1
    // seminorm, as those of the fitted problem are. A function that only
    // empty elements hold takes its value from the penalty, which extends
    // the solution: no coefficient is far above the values of the solution

    // The skew-symmetric method without a penalty, and the symmetric one
    const std::array<std::array<double, 2>, 2> methods{
        {{-1.0, 0.0}, {1.0, 2.0}}};

    SECTION("In one direction, on full and empty elements")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // The empty elements on either side of the full ones meet them at
        // one face alone, x = a. Take the function that is (x - a)^p on
        // those elements and zero elsewhere: its derivative of order p
        // jumps at that face and at no other, so that without the penalty
        // there, between a full element and an empty one, nothing would
        // determine it

        // Loop over the methods
        for (const std::array<double, 2>& method : methods) {
            // Loop over the degrees p
            for (int degree = 1; degree <= 3; ++degree) {
                const Convergence result = convergence_of<1>(
                    {size}, {method[0], method[1], degree, false}, 1);

                CAPTURE(method[0], degree, result.orders[0], result.orders[1],
                        result.largest_coefficient);
                REQUIRE(result.num_empty == 0);
                REQUIRE(result.orders[0] > degree + 0.7);
                REQUIRE(result.orders[1] > degree - 0.2);
                REQUIRE(result.largest_coefficient < 10.0);
            }
        }
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // On the coarse grid itself the orders still show the error that
        // the ghost penalty adds: they are taken from the next one

        // Loop over the methods
        for (const std::array<double, 2>& method : methods) {
            // Loop over the elements around the full ones: empty, and cut
            for (const bool cut : {false, true}) {
                // Loop over the degrees p
                for (int degree = 1; degree <= 3; ++degree) {
                    const Convergence result = convergence_of<2>(
                        grids_2d.at(size), {method[0], method[1], degree, cut},
                        2);

                    CAPTURE(method[0], cut, degree, result.orders[0],
                            result.orders[1], result.largest_coefficient);
                    REQUIRE(result.num_empty == 0);
                    REQUIRE(result.orders[0] > degree + 0.7);
                    REQUIRE(result.orders[1] > degree - 0.2);
                    REQUIRE(result.largest_coefficient < 10.0);
                }
            }
        }
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The method without a penalty at the degree 1 with empty elements
        // and at the degree 2 with cut ones, and the symmetric one at the
        // degree 1 with cut ones
        const std::array<Problem, 3> problems{
            {{-1.0, 0.0, 1, false}, {-1.0, 0.0, 2, true}, {1.0, 2.0, 1, true}}};

        for (const Problem& problem : problems) {
            const Convergence result =
                convergence_of<3>(grids_3d.at(size), problem, 1);

            CAPTURE(problem.theta, problem.cut, problem.degree,
                    result.orders[0], result.orders[1],
                    result.largest_coefficient);
            REQUIRE(result.num_empty == 0);
            REQUIRE(result.orders[0] > problem.degree + 0.7);
            REQUIRE(result.orders[1] > problem.degree - 0.2);
            REQUIRE(result.largest_coefficient < 10.0);
        }
    }
}

TEST_CASE("The errors of the problem with the ghost penalty are those of "
          "each rank alone",
          "[skeleton_ghost_penalty_convergence]")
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
        const std::array<double, 2> penalty_free =
            differences_alone<2>(grids_2d.at(size), {-1.0, 0.0, 2, true});
        const std::array<double, 2> symmetric =
            differences_alone<2>(grids_2d.at(size), {1.0, 2.0, 3, false});

        INFO("differences " << penalty_free[0] << ", " << penalty_free[1]
                            << ", " << symmetric[0] << " and " << symmetric[1]);
        REQUIRE(
            on_every_rank(penalty_free[0] <= 1e-8 && penalty_free[1] <= 1e-8));
        REQUIRE(on_every_rank(symmetric[0] <= 1e-8 && symmetric[1] <= 1e-8));
    }

    SECTION("In three directions")
    {
        const std::array<double, 2> penalty_free =
            differences_alone<3>(grids_3d.at(size), {-1.0, 0.0, 1, true});

        INFO("differences " << penalty_free[0] << " and " << penalty_free[1]);
        REQUIRE(
            on_every_rank(penalty_free[0] <= 1e-8 && penalty_free[1] <= 1e-8));
    }
}

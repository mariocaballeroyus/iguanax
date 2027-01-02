/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/flux.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/conditions/skeleton_ghost_penalty.hpp>
#include <iguanax/conditions/skeleton_nitsche_condition.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/geometry/closest_point_search.hpp>
#include <iguanax/geometry/faceted_boundary.hpp>
#include <iguanax/geometry/volume_fractions.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/element_weights.hpp>
#include <iguanax/grid/face.hpp>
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
#include <functional>
#include <map>
#include <numbers>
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
using iguanax::ClosestPoints;
using iguanax::ClosestPointSearch;
using iguanax::ElementWeights;
using iguanax::FacetedBoundary;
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
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::SkeletonGhostPenalty;
using iguanax::SkeletonNitscheCondition;
using iguanax::TensorBSpline;
using iguanax::Vector;
using iguanax::volume_fractions;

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

/// @brief A grid of ranks on 3 elements per direction or more, for each
///        number of ranks the tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief The same in three directions, on 3 x 3 x 2 elements or more
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief Length of the elements of each direction, which are not cubes
constexpr std::array<double, 3> lengths{0.125, 0.2, 0.25};

/// @brief Knot vector of a degree on some of the elements of a uniform
///        direction, from a first one: the elements of a box of a larger
///        grid have the breakpoints of that grid, to the last bit
KnotVector knots_on(int degree, int first, int num_elements, double length)
{
    std::vector<double> knots(degree + 1, first * length);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back((first + e) * length);
    }

    knots.insert(knots.end(), degree + 1, (first + num_elements) * length);

    return KnotVector(degree, knots);
}

/// @brief Knot vectors of a degree on the elements of a box of a uniform
///        grid, in each direction
template<int d>
std::array<KnotVector, d> knots_of_box(int degree,
                                       const std::array<int, d>& begin,
                                       const std::array<int, d>& end)
{
    if constexpr (d == 2) {
        return {knots_on(degree, begin[0], end[0] - begin[0], lengths[0]),
                knots_on(degree, begin[1], end[1] - begin[1], lengths[1])};
    }
    else {
        return {knots_on(degree, begin[0], end[0] - begin[0], lengths[0]),
                knots_on(degree, begin[1], end[1] - begin[1], lengths[1]),
                knots_on(degree, begin[2], end[2] - begin[2], lengths[2])};
    }
}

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

/// @brief The solution of the tests at a point, and its gradient:
///        u = sin(3 x + 0.3) cos(2 y + 0.1), by exp(z / 2) in three
///        directions. It is no polynomial, and neither it nor its normal
///        derivative vanishes on a face of a box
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

/// @brief Terms of the stiffness of the Laplacian, and its flux: the
///        gradient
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
///        multiplied on each element by its weight, or by one without
///        weights. Each rank integrates on its own elements of weight other
///        than zero, with a rule of a number of points per direction, and
///        the squares are added over the ranks of the space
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
        const double weight =
            weight_of.empty() ? 1.0 : weight_of[static_cast<std::size_t>(e)];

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

/// @brief Errors in L2 and in the H1 seminorm of the Poisson problem with
///        the solution of the tests on a box of elements as a grid of its
///        own, with its values imposed by a method of Nitsche on every
///        face of that grid. The forms are integrated with p + 2 points per
///        direction and the errors with p + 4
template<int d>
std::array<double, 2> fitted_errors(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    const std::array<int, d>& box_begin,
    const std::array<int, d>& box_end,
    double theta,
    double chi)
{
    typename CartesianPartition<d>::MultiIndex num_elements;

    for (int k = 0; k < d; ++k) {
        num_elements[k] = box_end[k] - box_begin[k];
    }

    const CartesianPartition<d> elements(MPI_COMM_WORLD, num_elements,
                                         grid_of_ranks);
    const FunctionSpace<d> space(knots_of_box<d>(degree, box_begin, box_end),
                                 elements);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));

    Matrix matrix(space, space);
    Vector load(space.index_map());
    Vector solution = load.duplicate();

    const SeparableBilinearForm<d> form(space, space, quadrature,
                                        stiffness_terms<d>());
    const LinearForm<d> load_form(space, quadrature, {LinearTerm<d>{{}}});

    assemble(form, space, space, matrix);
    assemble(load_form, space, source_at<d>, load);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const NitscheCondition<d> condition(space, quadrature, {k, side},
                                                gradient_flux<d>(), theta, chi);

            assemble(condition, space, matrix);
            assemble(condition, space, values_at<d>, load);
        }
    }

    matrix.finalize();
    load.finalize();

    LinearSolver solver(matrix);
    solver.solve(load, solution);
    solution.update_ghosts();

    return error_norms<d>(space, solution, {}, degree + 4);
}

/// @brief What the same problem gives on the elements of weight one of a
///        larger grid
struct WeightedSolve
{
    /// @brief Errors in L2 and in the H1 seminorm, with the squares
    ///        multiplied by the weights of the elements
    std::array<double, 2> errors;

    /// @brief Number of functions, on all the ranks, that no element of
    ///        weight one holds, which the test fixes to zero
    std::int64_t num_fixed;
};

/// @brief Solves the Poisson problem with the solution of the tests on a
///        uniform grid, with the weight one on the elements of a box and
///        zero on the others: the stiffness and the source by the weights,
///        and the values imposed on the faces where the weights differ. The
///        functions that no element of weight one holds have empty rows,
///        and are fixed to zero here
template<int d>
WeightedSolve weighted_solve(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    const std::array<int, d>& num_elements,
    const std::array<int, d>& box_begin,
    const std::array<int, d>& box_end,
    double theta,
    double chi)
{
    const CartesianPartition<d> elements(MPI_COMM_WORLD, num_elements,
                                         grid_of_ranks);
    const FunctionSpace<d> space(
        knots_of_box<d>(degree, std::array<int, d>{}, num_elements), elements);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));

    // Weight of each element of the rank, in the order of their global
    // indices: one inside the box
    const auto [begin, end] = elements.owned_box();
    std::vector<double> owned(static_cast<std::size_t>(elements.num_owned()));

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        bool inside = true;
        std::int32_t rest = e;

        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];
            const int e_k = begin[k] + rest % width;

            rest /= width;
            inside = inside && box_begin[k] <= e_k && e_k < box_end[k];
        }

        owned[static_cast<std::size_t>(e)] = inside ? 1.0 : 0.0;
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

    assemble(form, space, space, weights, matrix);
    assemble(load_form, space, source_at<d>, weights, load);
    assemble(condition, space, weights, matrix);
    assemble(condition, space, values_at<d>, weights, load);

    matrix.finalize();
    load.finalize();

    // A function that no element of weight one holds has an empty row, the
    // diagonal included. Its row and its column are zeroed, with a one on
    // the diagonal, by the rank that owns it. The solution holds zeros, so
    // the load there becomes zero
    Vec diagonal = nullptr;
    check(MatCreateVecs(matrix.mat(), nullptr, &diagonal));
    check(MatGetDiagonal(matrix.mat(), diagonal));

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    const PetscScalar* entries = nullptr;
    check(VecGetArrayRead(diagonal, &entries));

    std::vector<PetscInt> empty_rows;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        if (entries[row - first_row] == 0.0) {
            empty_rows.push_back(row);
        }
    }

    check(VecRestoreArrayRead(diagonal, &entries));
    check(VecDestroy(&diagonal));
    check(MatZeroRowsColumns(
        matrix.mat(), static_cast<PetscInt>(empty_rows.size()),
        empty_rows.data(), 1.0, solution.vec(), load.vec()));

    std::int64_t num_fixed = static_cast<std::int64_t>(empty_rows.size());

    MPI_Allreduce(MPI_IN_PLACE, &num_fixed, 1, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);

    LinearSolver solver(matrix);
    solver.solve(load, solution);
    solution.update_ghosts();

    return {error_norms<d>(space, solution, weights.values(), degree + 4),
            num_fixed};
}

/// @brief Number of functions of a degree on a uniform grid that no element
///        of a box holds: all, less those active on an element of the box,
///        which are in each direction as many as its elements and its
///        degree
template<int d>
std::int64_t num_outside(int degree,
                         const std::array<int, d>& num_elements,
                         const std::array<int, d>& box_begin,
                         const std::array<int, d>& box_end)
{
    std::int64_t all = 1;
    std::int64_t inside = 1;

    for (int k = 0; k < d; ++k) {
        all *= num_elements[k] + degree;
        inside *= box_end[k] - box_begin[k] + degree;
    }

    return all - inside;
}

/// @brief Largest difference between the errors of two solves
double largest_difference(const std::array<double, 2>& errors,
                          const std::array<double, 2>& other_errors)
{
    return std::max(std::abs(errors[0] - other_errors[0]),
                    std::abs(errors[1] - other_errors[1]));
}

/// @brief What the errors of the two solves may differ by: the round-off
///        of two direct solves of the same problem written in two bases
constexpr double tolerance = 1e-11;

/// @brief Centre of the disk or the ball of the tests, off the knots of
///        every grid, and its radius
constexpr std::array<double, 3> centre{0.03, -0.02, 0.05};
constexpr double radius = 0.5;

/// @brief Constant of the ghost penalty of the tests
constexpr double kappa = 1.5;

/// @brief Uniform knot vector of a degree on a number of elements of
///        [-1, 1]
KnotVector uniform_on(int degree, int num_elements)
{
    const double length = 2.0 / num_elements;
    std::vector<double> knots(degree + 1, -1.0);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back(-1.0 + e * length);
    }

    knots.insert(knots.end(), degree + 1, 1.0);

    return KnotVector(degree, knots);
}

/// @brief Closest points of the circle or the sphere of the tests to some
///        points, none of them its centre
template<int d>
void closest_on_body(const Eigen::MatrixXd& points, Eigen::MatrixXd& closest)
{
    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double distance = 0.0;

        // Loop over the directions k, for the distance to the centre
        for (int k = 0; k < d; ++k) {
            distance += (points(k, q) - centre[k]) * (points(k, q) - centre[k]);
        }

        distance = std::sqrt(distance);

        // Loop over the directions k of the closest point
        for (int k = 0; k < d; ++k) {
            closest(k, q) =
                centre[k] + radius * (points(k, q) - centre[k]) / distance;
        }
    }
}

/// @brief Fraction outside the disk or the ball of the tests of each element
///        that the calling rank owns of a uniform grid of [-1, 1] in every
///        direction, in the order of their global indices: one and zero
///        where the element lies wholly outside or inside, and elsewhere
///        the share of a grid of points of the element that lie outside
template<int d>
std::vector<double> fractions_outside(const CartesianPartition<d>& elements,
                                      int num_elements)
{
    // Points per direction of a cut element
    constexpr int num_samples = 8;

    const double length = 2.0 / num_elements;
    const double half_diagonal =
        0.5 * length * std::sqrt(static_cast<double>(d));
    const auto [begin, end] = elements.owned_box();
    std::vector<double> owned(static_cast<std::size_t>(elements.num_owned()));

    int num_points = 1;

    for (int k = 0; k < d; ++k) {
        num_points *= num_samples;
    }

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        std::array<double, d> lower;
        std::int32_t rest = e;
        double distance = 0.0;

        // Loop over the directions k, direction 0 fastest
        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];

            lower[k] = -1.0 + (begin[k] + rest % width) * length;
            rest /= width;

            const double middle = lower[k] + 0.5 * length - centre[k];

            distance += middle * middle;
        }

        distance = std::sqrt(distance);

        if (distance >= radius + half_diagonal) {
            owned[static_cast<std::size_t>(e)] = 1.0;
        }
        else if (distance <= radius - half_diagonal) {
            owned[static_cast<std::size_t>(e)] = 0.0;
        }
        else {
            int num_outside = 0;

            // Loop over the points s of the element
            for (int s = 0; s < num_points; ++s) {
                int index = s;
                double square = 0.0;

                // Loop over the directions k, direction 0 fastest
                for (int k = 0; k < d; ++k) {
                    const double x =
                        lower[k]
                        + (index % num_samples + 0.5) * length / num_samples
                        - centre[k];

                    index /= num_samples;
                    square += x * x;
                }

                num_outside += square > radius * radius ? 1 : 0;
            }

            owned[static_cast<std::size_t>(e)] =
                static_cast<double>(num_outside) / num_points;
        }
    }

    return owned;
}

/// @brief Fractions of the elements of the calling rank outside a body, from
///        the knot vectors and the partition of the elements
template<int d>
using Fractions = std::function<std::vector<double>(
    const std::array<KnotVector, d>&, const CartesianPartition<d>&)>;

/// @brief Errors in L2 and in the H1 seminorm, by the weights of the
///        elements, of the Poisson problem with the solution of the tests on
///        [-1, 1] in every direction without a body, on a uniform grid: the
///        stiffness and the source by the fraction of each element outside
///        the body, the values imposed at the closest points of the body
///        from the faces where the fractions differ, the ghost penalty, and
///        on the faces of the grid the fitted method. The fractions and the
///        closest points of the body are given
template<int d>
std::array<double, 2> errors_with(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    int num_elements,
    double theta,
    double chi,
    const Fractions<d>& fractions,
    const ClosestPoints& closest)
{
    const CartesianPartition<d> elements(
        comm, in_each_direction<d, int>(num_elements), grid_of_ranks);
    const std::array<KnotVector, d> knot_vectors =
        in_each_direction<d, KnotVector>(uniform_on(degree, num_elements));
    const FunctionSpace<d> space(knot_vectors, elements);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));
    const ElementWeights<d> weights(elements,
                                    fractions(knot_vectors, elements));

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
    assemble(condition, space, closest, weights, matrix);
    assemble(condition, space, closest, values_at<d>, weights, load);
    assemble(penalty, space, weights, matrix);

    // Loop over the directions k normal to the faces of the grid
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const NitscheCondition<d> fitted(space, quadrature, {k, side},
                                             gradient_flux<d>(), theta, chi);

            assemble(fitted, space, matrix);
            assemble(fitted, space, values_at<d>, load);
        }
    }

    matrix.finalize();
    load.finalize();

    LinearSolver solver(matrix);
    solver.solve(load, solution);
    solution.update_ghosts();

    return error_norms<d>(space, solution, weights.values(), degree + 4);
}

/// @brief Those errors around the disk or the ball of the tests, with the
///        fractions by samples and the closest points in closed form
template<int d>
std::array<double, 2> errors_around(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    int num_elements,
    double theta,
    double chi)
{
    return errors_with<d>(
        comm, grid_of_ranks, degree, num_elements, theta, chi,
        [num_elements](const std::array<KnotVector, d>&,
                       const CartesianPartition<d>& elements) {
            return fractions_outside<d>(elements, num_elements);
        },
        closest_on_body<d>);
}

/// @brief Those errors around a body of flat facets, with the fractions and
///        the closest points that the library finds from its boundary, and
///        the method without a penalty
template<int d>
std::array<double, 2> errors_around(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    int num_elements,
    const FacetedBoundary<d>& boundary)
{
    const ClosestPointSearch<d> search(boundary);

    return errors_with<d>(
        comm, grid_of_ranks, degree, num_elements, -1.0, 0.0,
        [&boundary](const std::array<KnotVector, d>& knot_vectors,
                    const CartesianPartition<d>& elements) {
            return volume_fractions<d>(boundary, knot_vectors, elements);
        },
        [&search](const Eigen::MatrixXd& points, Eigen::MatrixXd& closest) {
            search.closest_to(points, closest);
        });
}

/// @brief Boundary of the domain around a star of five points, whose
///        corners lie in turn at the distances 0.5 and 0.25 from the centre
///        of the tests: its facets run clockwise, and point into it
FacetedBoundary<2> around_star()
{
    Eigen::MatrixXd vertices(2, 10);
    std::vector<FacetedBoundary<2>::Facet> facets;

    for (std::int32_t v = 0; v < 10; ++v) {
        const double distance = v % 2 == 0 ? 0.5 : 0.25;
        const double angle = 0.3 + std::numbers::pi * v / 5.0;

        vertices(0, v) = centre[0] + distance * std::cos(angle);
        vertices(1, v) = centre[1] + distance * std::sin(angle);
        facets.push_back({(v + 1) % 10, v});
    }

    return FacetedBoundary<2>(vertices, facets);
}

/// @brief Boundary of the domain around an octahedron whose six corners lie
///        at the distance 0.5 from the centre of the tests, along three
///        directions that are none of the grid: its facets point into it
FacetedBoundary<3> around_octahedron()
{
    // Three directions across one another, turned about every direction
    // of the grid
    Eigen::Matrix3d about_0;
    Eigen::Matrix3d about_1;
    Eigen::Matrix3d about_2;

    about_0 << 1.0, 0.0, 0.0, 0.0, std::cos(0.4), -std::sin(0.4), 0.0,
        std::sin(0.4), std::cos(0.4);
    about_1 << std::cos(0.7), 0.0, std::sin(0.7), 0.0, 1.0, 0.0, -std::sin(0.7),
        0.0, std::cos(0.7);
    about_2 << std::cos(0.2), -std::sin(0.2), 0.0, std::sin(0.2), std::cos(0.2),
        0.0, 0.0, 0.0, 1.0;

    const Eigen::Matrix3d directions = about_2 * about_1 * about_0;
    const Eigen::Vector3d middle(centre[0], centre[1], centre[2]);
    Eigen::MatrixXd vertices(3, 6);
    std::vector<FacetedBoundary<3>::Facet> facets;

    // Loop over the three directions l: a corner on each side of the centre
    for (int l = 0; l < 3; ++l) {
        vertices.col(2 * l) = middle + 0.5 * directions.col(l);
        vertices.col(2 * l + 1) = middle - 0.5 * directions.col(l);
    }

    // Loop over the eight faces, each with a corner of each direction: the
    // bits of its number are the sides s_0, s_1 and s_2 of the centre on
    // which those corners lie
    for (std::int32_t face = 0; face < 8; ++face) {
        const std::int32_t s_0 = face % 2;
        const std::int32_t s_1 = face / 2 % 2;
        const std::int32_t s_2 = face / 4;

        // The order of the corners that points into the body turns with
        // every corner taken on the other side
        if ((s_0 + s_1 + s_2) % 2 == 0) {
            facets.push_back({s_0, 4 + s_2, 2 + s_1});
        }
        else {
            facets.push_back({s_0, 2 + s_1, 4 + s_2});
        }
    }

    return FacetedBoundary<3>(vertices, facets);
}

} // namespace

TEST_CASE("With the weight one on the elements of a box and zero on the "
          "others, the Poisson problem with its values imposed where the "
          "weights differ has the solution of the fitted problem on that "
          "box",
          "[skeleton_nitsche_convergence]")
{
    const int size = num_ranks();

    // The symmetric method and the skew-symmetric one without a penalty
    const std::array<std::array<double, 2>, 2> methods{
        {{1.0, 2.0}, {-1.0, 0.0}}};

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // A box of 4 x 4 elements inside 8 x 7, away from every face of
        // the grid, which some grids of ranks cut
        const std::array<int, 2> num_elements{8, 7};
        const std::array<int, 2> box_begin{2, 1};
        const std::array<int, 2> box_end{6, 5};

        for (int degree = 1; degree <= 3; ++degree) {
            for (const std::array<double, 2>& method : methods) {
                const std::array<double, 2> fitted =
                    fitted_errors<2>(grids_2d.at(size), degree, box_begin,
                                     box_end, method[0], method[1]);
                const WeightedSolve weighted =
                    weighted_solve<2>(grids_2d.at(size), degree, num_elements,
                                      box_begin, box_end, method[0], method[1]);

                CAPTURE(degree, method[0], method[1], fitted[0], fitted[1],
                        weighted.errors[0], weighted.errors[1]);
                REQUIRE(weighted.num_fixed
                        == num_outside<2>(degree, num_elements, box_begin,
                                          box_end));
                REQUIRE(fitted[0] < 5e-2);
                REQUIRE(largest_difference(weighted.errors, fitted)
                        <= tolerance);
            }
        }
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // A box of 3 x 3 x 2 elements inside 6 x 5 x 4
        const std::array<int, 3> num_elements{6, 5, 4};
        const std::array<int, 3> box_begin{2, 1, 1};
        const std::array<int, 3> box_end{5, 4, 3};

        for (int degree = 1; degree <= 2; ++degree) {
            for (const std::array<double, 2>& method : methods) {
                const std::array<double, 2> fitted =
                    fitted_errors<3>(grids_3d.at(size), degree, box_begin,
                                     box_end, method[0], method[1]);
                const WeightedSolve weighted =
                    weighted_solve<3>(grids_3d.at(size), degree, num_elements,
                                      box_begin, box_end, method[0], method[1]);

                CAPTURE(degree, method[0], method[1], fitted[0], fitted[1],
                        weighted.errors[0], weighted.errors[1]);
                REQUIRE(weighted.num_fixed
                        == num_outside<3>(degree, num_elements, box_begin,
                                          box_end));
                REQUIRE(fitted[0] < 5e-2);
                REQUIRE(largest_difference(weighted.errors, fitted)
                        <= tolerance);
            }
        }
    }
}

TEST_CASE("Around a circle and a sphere, the Poisson problem with its values "
          "imposed at the closest points converges at the orders of the degree",
          "[skeleton_nitsche_convergence]")
{
    const int size = num_ranks();

    SECTION("Around a circle")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The skew-symmetric method without a penalty, and the symmetric one
        const std::array<std::array<double, 2>, 2> methods{
            {{-1.0, 0.0}, {1.0, 2.0}}};

        // Elements per direction of the coarse grid of each degree. The fine
        // one has four times as many, so the orders are those of two
        // refinements: from one to the next they vary with how the circle
        // cuts the elements
        const std::array<int, 3> coarse_sizes{16, 8, 8};

        // Loop over the degrees
        for (int degree = 1; degree <= 3; ++degree) {
            const int num_elements =
                coarse_sizes[static_cast<std::size_t>(degree) - 1];

            // Loop over the methods m
            for (std::size_t m = 0; m < methods.size(); ++m) {
                // With a penalty the errors of degree 3 vary widely from one
                // grid to the next, whatever theta, so a method with one is
                // solved up to degree 2
                if (m == 1 && degree == 3) {
                    continue;
                }

                const std::array<double, 2> coarse = errors_around<2>(
                    MPI_COMM_WORLD, grids_2d.at(size), degree, num_elements,
                    methods[m][0], methods[m][1]);
                const std::array<double, 2> fine = errors_around<2>(
                    MPI_COMM_WORLD, grids_2d.at(size), degree, 4 * num_elements,
                    methods[m][0], methods[m][1]);
                const std::array<double, 2> orders{
                    0.5 * std::log2(coarse[0] / fine[0]),
                    0.5 * std::log2(coarse[1] / fine[1])};

                // Half an order below the best one is asked in L2, where
                // degree 1 stays below its best order on these grids, and
                // the degree less a margin in H1
                CAPTURE(degree, m, coarse[0], coarse[1], fine[0], fine[1],
                        orders[0], orders[1]);
                REQUIRE(orders[0] > degree + 0.5);
                REQUIRE(orders[1] > degree - 0.2);
            }
        }
    }

    SECTION("Around a sphere")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // Degree 2 without a penalty, on 8 and on 12 elements per direction
        const std::array<double, 2> coarse = errors_around<3>(
            MPI_COMM_WORLD, grids_3d.at(size), 2, 8, -1.0, 0.0);
        const std::array<double, 2> fine = errors_around<3>(
            MPI_COMM_WORLD, grids_3d.at(size), 2, 12, -1.0, 0.0);
        const std::array<double, 2> orders{
            std::log(coarse[0] / fine[0]) / std::log(1.5),
            std::log(coarse[1] / fine[1]) / std::log(1.5)};

        CAPTURE(coarse[0], coarse[1], fine[0], fine[1], orders[0], orders[1]);
        REQUIRE(orders[0] > 2.5);
        REQUIRE(orders[1] > 1.8);
    }

    SECTION("Around a circle, with the errors of a rank alone")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The same problem on every rank by itself and on all of them
        // together: the errors agree to the round-off of the two solves
        const std::array<double, 2> alone =
            errors_around<2>(MPI_COMM_SELF, {1, 1}, 2, 16, -1.0, 0.0);
        const std::array<double, 2> together = errors_around<2>(
            MPI_COMM_WORLD, grids_2d.at(size), 2, 16, -1.0, 0.0);

        double difference = largest_difference(alone, together);

        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        CAPTURE(alone[0], alone[1], together[0], together[1]);
        REQUIRE(together[0] < 5e-3);
        REQUIRE(difference <= 1e-8);
    }
}

TEST_CASE("Around a polygon and a polyhedron, the Poisson problem with the "
          "fractions of the elements and the closest points found from "
          "their facets converges at the orders of the degree",
          "[skeleton_nitsche_convergence]")
{
    const int size = num_ranks();

    SECTION("Around a star")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The domain around the star, which is not bounded. The orders are
        // those of two refinements, from 8 to 32 elements per direction
        const FacetedBoundary<2> boundary = around_star();

        REQUIRE_FALSE(boundary.bounded());

        for (int degree = 1; degree <= 3; ++degree) {
            const std::array<double, 2> coarse = errors_around<2>(
                MPI_COMM_WORLD, grids_2d.at(size), degree, 8, boundary);
            const std::array<double, 2> fine = errors_around<2>(
                MPI_COMM_WORLD, grids_2d.at(size), degree, 32, boundary);
            const std::array<double, 2> orders{
                0.5 * std::log2(coarse[0] / fine[0]),
                0.5 * std::log2(coarse[1] / fine[1])};

            // Half an order below the best one is asked in L2, and the
            // degree less a margin in H1, as around the circle
            CAPTURE(degree, coarse[0], coarse[1], fine[0], fine[1], orders[0],
                    orders[1]);
            REQUIRE(orders[0] > degree + 0.5);
            REQUIRE(orders[1] > degree - 0.2);
        }
    }

    SECTION("Around an octahedron")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // Degree 2, on 8 and on 12 elements per direction
        const FacetedBoundary<3> boundary = around_octahedron();

        REQUIRE_FALSE(boundary.bounded());

        const std::array<double, 2> coarse =
            errors_around<3>(MPI_COMM_WORLD, grids_3d.at(size), 2, 8, boundary);
        const std::array<double, 2> fine = errors_around<3>(
            MPI_COMM_WORLD, grids_3d.at(size), 2, 12, boundary);
        const std::array<double, 2> orders{
            std::log(coarse[0] / fine[0]) / std::log(1.5),
            std::log(coarse[1] / fine[1]) / std::log(1.5)};

        CAPTURE(coarse[0], coarse[1], fine[0], fine[1], orders[0], orders[1]);
        REQUIRE(orders[0] > 2.5);
        REQUIRE(orders[1] > 1.8);
    }

    SECTION("Around a star, with the errors of a rank alone")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The same problem on every rank by itself and on all of them
        // together: the errors agree to the round-off of the two solves
        const FacetedBoundary<2> boundary = around_star();
        const std::array<double, 2> alone =
            errors_around<2>(MPI_COMM_SELF, {1, 1}, 2, 16, boundary);
        const std::array<double, 2> together = errors_around<2>(
            MPI_COMM_WORLD, grids_2d.at(size), 2, 16, boundary);

        double difference = largest_difference(alone, together);

        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        CAPTURE(alone[0], alone[1], together[0], together[1]);
        REQUIRE(together[0] < 5e-3);
        REQUIRE(difference <= 1e-8);
    }
}

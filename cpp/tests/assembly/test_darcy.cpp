/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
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
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscsys.h>

using iguanax::assemble;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::divergence_conforming;
using iguanax::Face;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearSolver;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::MixedFunctionSpace;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::TensorBSpline;
using iguanax::Vector;

// The Darcy problem of the tests, on a box: a velocity u and a pressure p
// with
//
//     u + K grad p = 0,    div u = f,
//
// for a constant tensor K, and the pressure p_D given on the whole boundary.
// With v and q the test functions of the velocity and of the pressure, and n
// the outward normal,
//
//     (K^{-1} u, v) - (p, div v) = -<p_D, v.n>,    -(q, div u) = -(f, q)
//
// The spaces are the divergence-conforming ones of a pressure space, with a
// field per component of the velocity and one for the pressure, so every
// term is a form between two fields, added to their block. A face normal to
// direction k takes only component k of the velocity: its load is +p_D on
// the lower face and -p_D on the upper one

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

/// @brief Whether PETSc has MUMPS, which factorizes the matrix of the
///        problem: its own factorization refuses a matrix without entries
///        on the diagonal of the pressure
bool has_mumps()
{
    PetscBool has = PETSC_FALSE;
    check(PetscHasExternalPackage("mumps", &has));

    return has == PETSC_TRUE;
}

/// @brief Leaves MUMPS three times the workspace that it estimates, while
///        it lives. MUMPS delays the pivots that it finds too small, of
///        which a matrix with zeros on its diagonal has many, and the room
///        that it leaves for them by default, a fifth of its estimate, is
///        too little on some partitions: the factorization then fails for
///        lack of workspace
struct LargerWorkspace
{
    LargerWorkspace()
    {
        check(PetscOptionsSetValue(nullptr, "-mat_mumps_icntl_14", "200"));
    }

    ~LargerWorkspace()
    {
        check(PetscOptionsClearValue(nullptr, "-mat_mumps_icntl_14"));
    }

    LargerWorkspace(const LargerWorkspace&) = delete;
    LargerWorkspace& operator=(const LargerWorkspace&) = delete;
};

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief A grid of ranks on 3 elements per direction or more, with 5 along
///        direction 0 for 8 ranks, for each number of ranks the tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief The same in three directions, with 2 elements or more per
///        direction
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

/// @brief Knot vectors of a pressure of degrees 2, 2 and 1 on 5 x 3 x 2
///        elements of unequal lengths that fill the unit box, with a double
///        knot in direction 0, or the first two of them
template<int d> std::array<KnotVector, d> patch_pressure()
{
    const KnotVector knots_0(
        2, {0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.6, 0.85, 1.0, 1.0, 1.0});
    const KnotVector knots_1(2, {0.0, 0.0, 0.0, 0.3, 0.55, 1.0, 1.0, 1.0});
    const KnotVector knots_2(1, {0.0, 0.0, 0.4, 1.0, 1.0});

    if constexpr (d == 2) {
        return {knots_0, knots_1};
    }
    else {
        return {knots_0, knots_1, knots_2};
    }
}

/// @brief A tensor with every entry, symmetric and positive definite
template<int d> Eigen::MatrixXd full_tensor()
{
    Eigen::MatrixXd tensor(3, 3);
    tensor << 2.0, 0.5, 0.2, 0.5, 1.0, 0.3, 0.2, 0.3, 1.5;

    return tensor.topLeftCorner(d, d);
}

/// @brief A diagonal tensor: 2, 1 / 2 and 1
template<int d> Eigen::MatrixXd diagonal_tensor()
{
    Eigen::MatrixXd tensor = Eigen::MatrixXd::Zero(3, 3);
    tensor.diagonal() << 2.0, 0.5, 1.0;

    return tensor.topLeftCorner(d, d);
}

/// @brief First and second derivatives of a pressure at a point
template<int d> struct Derivatives
{
    /// @brief First derivative along each direction
    std::array<double, d> gradient;

    /// @brief Second derivative along each pair of directions
    std::array<std::array<double, d>, d> hessian;
};

/// @brief A pressure of the tests: its value at a point of a list, of which
///        each column holds the coordinates of one, and its derivatives
///        there
template<int d>
using Pressure = std::function<double(const Eigen::MatrixXd& points,
                                      Eigen::Index q,
                                      Derivatives<d>& derivatives)>;

/// @brief A polynomial pressure of given degrees, 1 or 2 in each direction,
///        which is neither symmetric in its coordinates nor a product of
///        functions of one of them: with q_k = 1 + b_k x_k + c_k x_k^2, and
///        c_k = 0 for a degree of 1,
///
///            p = prod_{k} q_k(x_k) + sum_{k} s_k x_k
///
///        The space of a pressure of those degrees holds it, and those of
///        the velocity hold its velocity for any constant tensor
template<int d>
Pressure<d> polynomial_pressure(const std::array<int, d>& degrees)
{
    return [degrees](const Eigen::MatrixXd& points, Eigen::Index q,
                     Derivatives<d>& derivatives) {
        const std::array<double, 3> b{0.7, -1.3, 0.5};
        const std::array<double, 3> c{-0.9, 0.6, 1.1};
        const std::array<double, 3> s{0.4, -0.8, 1.2};

        // Each factor with its two derivatives
        std::array<std::array<double, 3>, d> factor;
        double value = 0.0;

        for (int k = 0; k < d; ++k) {
            const double x = points(k, q);
            const double c_k = degrees[k] >= 2 ? c[k] : 0.0;

            factor[k] = {1.0 + b[k] * x + c_k * x * x, b[k] + 2.0 * c_k * x,
                         2.0 * c_k};
            value += s[k] * x;
        }

        double product = 1.0;

        for (int k = 0; k < d; ++k) {
            product *= factor[k][0];
        }

        // Loop over the directions k and l of the derivatives
        for (int k = 0; k < d; ++k) {
            for (int l = 0; l < d; ++l) {
                // Factors of the other directions m
                double others = 1.0;

                for (int m = 0; m < d; ++m) {
                    if (m != k && m != l) {
                        others *= factor[m][0];
                    }
                }

                derivatives.hessian[k][l] =
                    k == l ? factor[k][2] * others
                           : factor[k][1] * factor[l][1] * others;

                if (k == l) {
                    derivatives.gradient[k] = factor[k][1] * others + s[k];
                }
            }
        }

        return product + value;
    };
}

/// @brief The pressure of the tests of convergence, that of the tests of
///        Nitsche's method: sin(3 x + 0.3) cos(2 y + 0.1), by exp(z / 2) in
///        three directions. It is no polynomial, and it does not vanish on
///        a face of the unit box
template<int d> Pressure<d> smooth_pressure()
{
    return [](const Eigen::MatrixXd& points, Eigen::Index q,
              Derivatives<d>& derivatives) {
        const double sine = std::sin(3.0 * points(0, q) + 0.3);
        const double cosine_3 = std::cos(3.0 * points(0, q) + 0.3);
        const double cosine = std::cos(2.0 * points(1, q) + 0.1);
        const double sine_2 = std::sin(2.0 * points(1, q) + 0.1);
        const double third = d == 3 ? std::exp(0.5 * points(d - 1, q)) : 1.0;

        derivatives.gradient[0] = 3.0 * cosine_3 * cosine * third;
        derivatives.gradient[1] = -2.0 * sine * sine_2 * third;
        derivatives.hessian[0][0] = -9.0 * sine * cosine * third;
        derivatives.hessian[1][1] = -4.0 * sine * cosine * third;
        derivatives.hessian[0][1] = -6.0 * cosine_3 * sine_2 * third;
        derivatives.hessian[1][0] = derivatives.hessian[0][1];

        if constexpr (d == 3) {
            derivatives.gradient[2] = 0.5 * sine * cosine * third;
            derivatives.hessian[2][2] = 0.25 * sine * cosine * third;
            derivatives.hessian[0][2] = 0.5 * derivatives.gradient[0];
            derivatives.hessian[2][0] = derivatives.hessian[0][2];
            derivatives.hessian[1][2] = 0.5 * derivatives.gradient[1];
            derivatives.hessian[2][1] = derivatives.hessian[1][2];
        }

        return sine * cosine * third;
    };
}

/// @brief A pressure whose source with the diagonal tensor of the tests is
///        one, while its velocity is no polynomial: with the tensor
///        diag(2, 1 / 2, 1),
///
///            p = sin(x) cosh(2 y) - x^2 / 4
///
///        in two directions, and sin(x) sin(2 y) cosh(2 z) - x^2 / 4 in
///        three. The first term has no source, since 2 = (1 / 2) 4 in two
///        directions and 2 + (1 / 2) 4 = 4 in three, and the second has the
///        source one
template<int d> Pressure<d> pressure_of_unit_source()
{
    return [](const Eigen::MatrixXd& points, Eigen::Index q,
              Derivatives<d>& derivatives) {
        const double x = points(0, q);
        const double y = points(1, q);
        const double sine = std::sin(x);
        const double cosine = std::cos(x);

        if constexpr (d == 2) {
            const double c = std::cosh(2.0 * y);
            const double s = std::sinh(2.0 * y);

            derivatives.gradient = {cosine * c - 0.5 * x, 2.0 * sine * s};
            derivatives.hessian[0] = {-sine * c - 0.5, 2.0 * cosine * s};
            derivatives.hessian[1] = {2.0 * cosine * s, 4.0 * sine * c};

            return sine * c - 0.25 * x * x;
        }
        else {
            const double z = points(2, q);
            const double sine_y = std::sin(2.0 * y);
            const double cosine_y = std::cos(2.0 * y);
            const double c = std::cosh(2.0 * z);
            const double s = std::sinh(2.0 * z);

            derivatives.gradient = {cosine * sine_y * c - 0.5 * x,
                                    2.0 * sine * cosine_y * c,
                                    2.0 * sine * sine_y * s};
            derivatives.hessian[0] = {-sine * sine_y * c - 0.5,
                                      2.0 * cosine * cosine_y * c,
                                      2.0 * cosine * sine_y * s};
            derivatives.hessian[1] = {2.0 * cosine * cosine_y * c,
                                      -4.0 * sine * sine_y * c,
                                      4.0 * sine * cosine_y * s};
            derivatives.hessian[2] = {2.0 * cosine * sine_y * s,
                                      4.0 * sine * cosine_y * s,
                                      4.0 * sine * sine_y * c};

            return sine * sine_y * c - 0.25 * x * x;
        }
    };
}

/// @brief Errors of a solution of the Darcy problem
struct Errors
{
    /// @brief Norm in L2 of the error of the velocity
    double velocity;

    /// @brief Norm in L2 of the divergence of the velocity less the source
    double divergence;

    /// @brief Norm in L2 of the error of the pressure
    double pressure;

    /// @brief Largest error of a component of the velocity at a point
    double velocity_at_points;

    /// @brief Largest difference between the divergence of the velocity and
    ///        the source at a point
    double divergence_at_points;

    /// @brief Largest error of the pressure at a point
    double pressure_at_points;

    /// @brief Largest derivative of a component of the velocity along its
    ///        own direction at a point: the size of the terms that the
    ///        divergence adds up
    double largest_derivative;
};

/// @brief Errors of the Darcy problem with a tensor and a pressure, on the
///        divergence-conforming spaces of some pressure knots. The matrix
///        has a block for each pair of a component of the velocity with the
///        pressure, both ways, and for each pair of components that the
///        inverse of the tensor couples: all of them added by rows. The
///        forms are integrated with two points more than the largest degree
///        of the pressure, and the errors with four more, on the elements
///        of each rank. The values of each field are read from the local
///        values of the solution after those of the fields before it
template<int d>
Errors errors_of(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    const std::array<KnotVector, d>& pressure_knots,
    const Eigen::MatrixXd& tensor,
    const Pressure<d>& pressure)
{
    typename CartesianPartition<d>::MultiIndex elements_per_direction;
    int degree = 0;

    for (int k = 0; k < d; ++k) {
        elements_per_direction[k] = pressure_knots[k].num_elements();
        degree = std::max(degree, pressure_knots[k].degree());
    }

    const CartesianPartition<d> elements(comm, elements_per_direction,
                                         grid_of_ranks);

    // The components of the velocity, and then the pressure
    const MixedFunctionSpace<d> mixed(divergence_conforming<d>(pressure_knots),
                                      elements);
    const FunctionSpace<d>& pressure_space = mixed.field(d);
    const Quadrature<d> quadrature(
        in_each_direction<d, GaussLegendre>(GaussLegendre(degree + 2)));

    const Eigen::MatrixXd inverse =
        tensor.llt().solve(Eigen::MatrixXd::Identity(d, d));

    std::vector<std::array<int, 2>> pairs;

    // Loop over the components k and l of the velocity
    for (int k = 0; k < d; ++k) {
        pairs.push_back({k, d});
        pairs.push_back({d, k});

        for (int l = 0; l < d; ++l) {
            if (inverse(k, l) != 0.0) {
                pairs.push_back({k, l});
            }
        }
    }

    Matrix matrix(mixed, pairs);
    Vector load(mixed);
    Vector solution = load.duplicate();

    // Loop over the components k of the velocity
    for (int k = 0; k < d; ++k) {
        const FunctionSpace<d>& component = mixed.field(k);

        // (K^{-1} u, v): the components l that the inverse couples with k
        for (int l = 0; l < d; ++l) {
            if (inverse(k, l) == 0.0) {
                continue;
            }

            const SeparableBilinearForm<d> mass(
                component, mixed.field(l), quadrature,
                {BilinearTerm<d>{{}, {}, inverse(k, l)}});

            assemble(mass, component, matrix.block(k, l));
        }

        // -(p, div v) and -(q, div u)
        BilinearTerm<d> gradient_term{{}, {}, -1.0};
        BilinearTerm<d> divergence_term{{}, {}, -1.0};
        gradient_term.test_orders[k] = 1;
        divergence_term.trial_orders[k] = 1;

        const SeparableBilinearForm<d> gradient(component, pressure_space,
                                                quadrature, {gradient_term});
        const SeparableBilinearForm<d> divergence(
            pressure_space, component, quadrature, {divergence_term});

        assemble(gradient, component, matrix.block(k, d));
        assemble(divergence, pressure_space, matrix.block(d, k));

        // -<p_D, v.n> on the two faces normal to k, where v.n is -v_k on
        // the lower one and v_k on the upper one
        for (const Side side : {Side::lower, Side::upper}) {
            const double sign = side == Side::lower ? 1.0 : -1.0;
            const LinearForm<d> face_load(component, quadrature, Face{k, side},
                                          {LinearTerm<d>{{}}});

            assemble(
                face_load, component,
                [&pressure, sign](const Eigen::MatrixXd& points,
                                  Eigen::MatrixXd& values) {
                    Derivatives<d> derivatives;

                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        values(q, 0) = sign * pressure(points, q, derivatives);
                    }
                },
                load.block(k));
        }
    }

    // -(f, q), with the source f = div u = -sum_{k,l} K_{kl} d_k d_l p
    const LinearForm<d> source_load(pressure_space, quadrature,
                                    {LinearTerm<d>{{}}});

    assemble(
        source_load, pressure_space,
        [&pressure, &tensor](const Eigen::MatrixXd& points,
                             Eigen::MatrixXd& values) {
            Derivatives<d> derivatives;

            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                pressure(points, q, derivatives);

                double minus_source = 0.0;

                // Loop over the directions k and l of the derivatives
                for (int k = 0; k < d; ++k) {
                    for (int l = 0; l < d; ++l) {
                        minus_source +=
                            tensor(k, l) * derivatives.hessian[k][l];
                    }
                }

                values(q, 0) = minus_source;
            }
        },
        load.block(d));

    matrix.finalize();
    load.finalize();

    // The option is read when the matrix is factorized, in the first solve,
    // and cleared when the block ends, also if the solve throws
    {
        const LargerWorkspace workspace;

        LinearSolver solver(matrix);
        solver.solve(load, solution);
    }

    solution.update_ghosts();

    // The errors, on the elements of the rank
    const GaussLegendre rule(degree + 4);
    const Quadrature<d> error_quadrature(
        in_each_direction<d, GaussLegendre>(rule));
    const Quadrature<1> univariate({rule});
    const std::span<const double> local_values = solution.local_values();

    // First local value of each field
    std::array<std::size_t, 4> first_local{};

    for (int f = 0; f < d; ++f) {
        first_local[f + 1] =
            first_local[f]
            + static_cast<std::size_t>(mixed.field(f).index_map().num_local());
    }

    const typename CartesianPartition<d>::Box owned = elements.owned_box();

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
    Eigen::MatrixXd velocity;
    Eigen::VectorXd divergence_of_velocity;
    Derivatives<d> derivatives;

    std::array<double, 3> squares{0.0, 0.0, 0.0};
    std::array<double, 4> largest{0.0, 0.0, 0.0, 0.0};

    // Loop over the elements e of the rank, in the order of the spaces:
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

            const int span = pressure_knots[k].element_span(element[k]);

            lower[k] = pressure_knots[k].knots()[span];
            upper[k] = pressure_knots[k].knots()[span + 1];

            univariate.map_to({lower[k]}, {upper[k]}, points_of[k], weights_of);
            grid[k] = {points_of[k].data(),
                       static_cast<std::size_t>(points_of[k].cols())};
        }

        error_quadrature.map_to(lower, upper, points, weights);

        velocity.resize(d, points.cols());
        divergence_of_velocity.setZero(points.cols());

        // Loop over the components k of the velocity
        for (int k = 0; k < d; ++k) {
            const FunctionSpace<d>& component = mixed.field(k);
            const std::span<const std::int32_t> dofs = component.dofs_on(e);

            component.basis().evaluate_on(element, grid, factors, values);
            component.basis().gradients_on(element, grid, derivative_factors,
                                           gradients);
            coefficients.resize(static_cast<Eigen::Index>(dofs.size()));

            // Loop over the functions r active on the element
            for (std::size_t r = 0; r < dofs.size(); ++r) {
                coefficients(static_cast<Eigen::Index>(r)) =
                    local_values[first_local[k]
                                 + static_cast<std::size_t>(dofs[r])];
            }

            velocity.row(k) = coefficients.transpose() * values;

            const Eigen::VectorXd derivative =
                gradients[k].transpose() * coefficients;

            divergence_of_velocity += derivative;
            largest[3] = std::max(largest[3], derivative.cwiseAbs().maxCoeff());
        }

        const std::span<const std::int32_t> dofs = pressure_space.dofs_on(e);

        pressure_space.basis().evaluate_on(element, grid, factors, values);
        coefficients.resize(static_cast<Eigen::Index>(dofs.size()));

        // Loop over the functions r active on the element
        for (std::size_t r = 0; r < dofs.size(); ++r) {
            coefficients(static_cast<Eigen::Index>(r)) =
                local_values[first_local[d]
                             + static_cast<std::size_t>(dofs[r])];
        }

        // Loop over the points q of the element
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            const double exact = pressure(points, q, derivatives);
            const double pressure_error =
                values.col(q).dot(coefficients) - exact;

            double source = 0.0;

            // Loop over the components k of the velocity
            for (int k = 0; k < d; ++k) {
                double exact_velocity = 0.0;

                // Loop over the directions l of the gradient
                for (int l = 0; l < d; ++l) {
                    exact_velocity -= tensor(k, l) * derivatives.gradient[l];
                    source -= tensor(k, l) * derivatives.hessian[k][l];
                }

                const double velocity_error = velocity(k, q) - exact_velocity;

                squares[0] += weights(q) * velocity_error * velocity_error;
                largest[0] = std::max(largest[0], std::abs(velocity_error));
            }

            const double divergence_error = divergence_of_velocity(q) - source;

            squares[1] += weights(q) * divergence_error * divergence_error;
            squares[2] += weights(q) * pressure_error * pressure_error;
            largest[1] = std::max(largest[1], std::abs(divergence_error));
            largest[2] = std::max(largest[2], std::abs(pressure_error));
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, squares.data(), 3, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, largest.data(), 4, MPI_DOUBLE, MPI_MAX, comm);

    return {.velocity = std::sqrt(squares[0]),
            .divergence = std::sqrt(squares[1]),
            .pressure = std::sqrt(squares[2]),
            .velocity_at_points = largest[0],
            .divergence_at_points = largest[1],
            .pressure_at_points = largest[2],
            .largest_derivative = largest[3]};
}

/// @brief Orders of convergence of the velocity, of its divergence and of
///        the pressure in L2 at a degree of the pressure, between 4 and 8
///        elements per direction, with the full tensor and the pressure of
///        the tests of convergence. The errors are added over the ranks, so
///        every rank has the same orders
template<int d>
std::array<double, 3> orders_of(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks, int degree)
{
    const Errors coarse =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks,
                     in_each_direction<d, KnotVector>(uniform(degree, 4)),
                     full_tensor<d>(), smooth_pressure<d>());
    const Errors fine =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks,
                     in_each_direction<d, KnotVector>(uniform(degree, 8)),
                     full_tensor<d>(), smooth_pressure<d>());

    // Halving the elements divides an error of order r by 2^r
    return {std::log2(coarse.velocity / fine.velocity),
            std::log2(coarse.divergence / fine.divergence),
            std::log2(coarse.pressure / fine.pressure)};
}

/// @brief Largest difference, relative to their size, between the errors in
///        L2 of a problem solved by all the ranks and those of the same
///        problem solved by the calling rank alone
template<int d>
double difference_alone(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks, int degree)
{
    typename CartesianPartition<d>::MultiIndex one_rank;
    one_rank.fill(1);

    const std::array<KnotVector, d> knots =
        in_each_direction<d, KnotVector>(uniform(degree, 4));

    const Errors together =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks, knots, full_tensor<d>(),
                     smooth_pressure<d>());
    const Errors alone = errors_of<d>(MPI_COMM_SELF, one_rank, knots,
                                      full_tensor<d>(), smooth_pressure<d>());

    return std::max(
        {std::abs(together.velocity - alone.velocity) / alone.velocity,
         std::abs(together.divergence - alone.divergence) / alone.divergence,
         std::abs(together.pressure - alone.pressure) / alone.pressure});
}

} // namespace

TEST_CASE("A velocity and a pressure of the spaces are the solution of their "
          "Darcy problem",
          "[darcy]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // A polynomial pressure of the degrees of the pressure space, with the
    // full tensor, on elements of unequal lengths. Both fields are found
    // at the points to 1e-10, since a defect in the rows of the velocity
    // can leave the velocity right and the pressure wrong, and the
    // divergence to 1e-10 of the derivatives that add up to it
    SECTION("In two directions")
    {
        const Errors errors =
            errors_of<2>(MPI_COMM_WORLD, grids_2d.at(size), patch_pressure<2>(),
                         full_tensor<2>(), polynomial_pressure<2>({2, 2}));

        INFO("errors " << errors.velocity_at_points << ", "
                       << errors.divergence_at_points << " of "
                       << errors.largest_derivative << " and "
                       << errors.pressure_at_points);
        REQUIRE(errors.velocity_at_points <= 1e-10);
        REQUIRE(errors.divergence_at_points
                <= 1e-10 * errors.largest_derivative);
        REQUIRE(errors.pressure_at_points <= 1e-10);
        REQUIRE(errors.largest_derivative > 1.0);
    }

    SECTION("In three directions")
    {
        const Errors errors =
            errors_of<3>(MPI_COMM_WORLD, grids_3d.at(size), patch_pressure<3>(),
                         full_tensor<3>(), polynomial_pressure<3>({2, 2, 1}));

        INFO("errors " << errors.velocity_at_points << ", "
                       << errors.divergence_at_points << " of "
                       << errors.largest_derivative << " and "
                       << errors.pressure_at_points);
        REQUIRE(errors.velocity_at_points <= 1e-10);
        REQUIRE(errors.divergence_at_points
                <= 1e-10 * errors.largest_derivative);
        REQUIRE(errors.pressure_at_points <= 1e-10);
        REQUIRE(errors.largest_derivative > 1.0);
    }
}

TEST_CASE("The divergence of the velocity is a source of the pressure space "
          "at every point",
          "[darcy]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // A source of one with a velocity that is no polynomial, and a diagonal
    // tensor, which couples no two components. The divergence of a velocity
    // of the spaces lies in the pressure space, so it is the projection of
    // the source there: the source itself, to round-off against the
    // derivatives that add up to it, while the velocity has an error
    SECTION("In two directions")
    {
        const Errors errors =
            errors_of<2>(MPI_COMM_WORLD, grids_2d.at(size),
                         in_each_direction<2, KnotVector>(uniform(1, 4)),
                         diagonal_tensor<2>(), pressure_of_unit_source<2>());

        INFO("divergence " << errors.divergence_at_points << " of "
                           << errors.largest_derivative << ", velocity "
                           << errors.velocity);
        REQUIRE(errors.divergence_at_points
                <= 1e-10 * errors.largest_derivative);
        REQUIRE(errors.largest_derivative > 1.0);
        REQUIRE(errors.velocity > 1e-4);
    }

    SECTION("In three directions")
    {
        const Errors errors =
            errors_of<3>(MPI_COMM_WORLD, grids_3d.at(size),
                         in_each_direction<3, KnotVector>(uniform(1, 4)),
                         diagonal_tensor<3>(), pressure_of_unit_source<3>());

        INFO("divergence " << errors.divergence_at_points << " of "
                           << errors.largest_derivative << ", velocity "
                           << errors.velocity);
        REQUIRE(errors.divergence_at_points
                <= 1e-10 * errors.largest_derivative);
        REQUIRE(errors.largest_derivative > 1.0);
        REQUIRE(errors.velocity > 1e-4);
    }
}

TEST_CASE("The Darcy problem converges at the order of the degree of the "
          "pressure plus one",
          "[darcy]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // Between 4 and 8 elements per direction, the orders of the velocity,
    // of its divergence and of the pressure in L2 are above p + 0.8
    SECTION("In two directions")
    {
        // Loop over the degrees p of the pressure
        for (int degree = 1; degree <= 2; ++degree) {
            const std::array<double, 3> orders =
                orders_of<2>(grids_2d.at(size), degree);

            CAPTURE(degree, orders[0], orders[1], orders[2]);
            REQUIRE(orders[0] > degree + 0.8);
            REQUIRE(orders[1] > degree + 0.8);
            REQUIRE(orders[2] > degree + 0.8);
        }
    }

    SECTION("In three directions")
    {
        const std::array<double, 3> orders = orders_of<3>(grids_3d.at(size), 1);

        CAPTURE(orders[0], orders[1], orders[2]);
        REQUIRE(orders[0] > 1.8);
        REQUIRE(orders[1] > 1.8);
        REQUIRE(orders[2] > 1.8);
    }
}

TEST_CASE("The errors of the Darcy problem are those of each rank alone",
          "[darcy]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // Every rank solves the problem again on its own, and the outcome is
    // reduced over the ranks before it is asserted. The errors agree to
    // 1e-8 of their size: round-off is small against the solution, not
    // against its error
    SECTION("In two directions")
    {
        const double difference = difference_alone<2>(grids_2d.at(size), 2);

        INFO("difference " << difference);
        REQUIRE(on_every_rank(difference <= 1e-8));
    }

    SECTION("In three directions")
    {
        const double difference = difference_alone<3>(grids_3d.at(size), 1);

        INFO("difference " << difference);
        REQUIRE(on_every_rank(difference <= 1e-8));
    }
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/forms/bilinear_form.hpp>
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
#include <map>
#include <numbers>
#include <optional>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscmat.h>
#include <petscsys.h>

using iguanax::assemble;
using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::divergence_conforming;
using iguanax::Face;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearSolver;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::MixedFunctionSpace;
using iguanax::NitscheCondition;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::TensorBSpline;
using iguanax::Vector;

// The Stokes problem of the tests, on a box: a velocity u and a pressure p
// with
//
//     -div(2 mu eps(u)) + grad p = f,    div u = 0,
//
// for the symmetric gradient eps(u) and a constant viscosity mu. With the
// stress sigma(u, p) = 2 mu eps(u) - p I and the outward normal n, the
// velocity g is given on some faces and the traction t = sigma n on the
// others. Nitsche's method imposes the velocity: with v and q the test
// functions of the velocity and of the pressure,
//
//     (2 mu eps(u), eps(v)) - (p, div v) - <sigma(u, p) n, v>
//         - theta <2 mu eps(v) n, u - g> + beta <u - g, v> = (f, v) + <t, v>
//     -(q, div u) + phi <q, (u - g).n> = 0
//
// with the faces of the velocity in the terms of u - g and of sigma, and
// those of the traction in <t, v>. The factor theta is 1 for the symmetric
// method and -1 for the skew-symmetric one, and phi is 1 when the pressure
// functions take part in the test side and 0 when they are left out of it,
// which leaves the equations of the divergence as they are. The penalty
// beta is that of each component on each face, chi c (p + 1)^2 / h_n, with
// the constant c of the flux of that component, its degree p along the
// normal and the length h_n of the elements of the face along it
//
// The spaces are the divergence-conforming ones of a pressure space, with a
// field per component of the velocity and one for the pressure, so every
// term is a form between two fields, added to their block. On the face
// normal to direction m, with s = -1 on the lower side and +1 on the upper
// one, component k of the traction is
//
//     s (mu (d_m u_k + d_k u_m) - p delta_km)
//
// Its first term is the flux of component k alone, which the condition of
// that component takes as its flux, with the constant c = mu. When k = m
// the second term is that same derivative, so c = 2 mu. Otherwise it pairs
// component k with the normal one. The pressure pairs with the normal
// component

namespace
{

/// @brief Viscosity mu of the fluid
constexpr double viscosity = 1.5;

/// @brief Constant chi of the penalty, which the viscosity of each flux
///        multiplies
constexpr double chi = 10.0;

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

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief A grid of ranks for each number of ranks the tests run on, which
///        4 elements or more along direction 0 and 2 or more along
///        direction 1 hold
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief The same in three directions, which 3 elements or more along
///        direction 0 and 2 or more along the others hold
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
///        knot in direction 0, or the first two of them. The velocity of
///        their spaces is continuous: no knot is repeated more than the
///        degree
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

/// @brief A function of one coordinate, with every derivative: a polynomial
///        of degree three or less, a sine or an exponential
struct Univariate
{
    /// @brief Kind of function
    enum class Kind
    {
        /// @brief c_0 + c_1 x + c_2 x^2 + c_3 x^3
        polynomial,

        /// @brief sin(c_0 x + c_1)
        sine,

        /// @brief exp(c_0 x)
        exponential
    };

    /// @brief Kind of the function
    Kind kind;

    /// @brief Constants c of the function
    std::array<double, 4> c;
};

/// @brief Derivative of an order of a function of one coordinate at x
double derivative_of(const Univariate& function, int order, double x)
{
    const std::array<double, 4>& c = function.c;

    if (function.kind == Univariate::Kind::sine) {
        // Each derivative multiplies by c_0 and advances a quarter of a turn
        return std::pow(c[0], order)
               * std::sin(c[0] * x + c[1] + order * 0.5 * std::numbers::pi);
    }

    if (function.kind == Univariate::Kind::exponential) {
        return std::pow(c[0], order) * std::exp(c[0] * x);
    }

    // sum_{n >= order} c_n n (n - 1) ... (n - order + 1) x^{n - order}, by
    // Horner's rule
    double value = 0.0;

    // Loop over the powers n of the polynomial, from the highest
    for (int n = 3; n >= order; --n) {
        double factor = 1.0;

        // Loop over the factors n - j of the derivative
        for (int j = 0; j < order; ++j) {
            factor *= n - j;
        }

        value = value * x + c[static_cast<std::size_t>(n)] * factor;
    }

    return value;
}

/// @brief A constant by the product of a function of each coordinate
template<int d> struct Product
{
    /// @brief Constant of the product
    double constant;

    /// @brief Function of each coordinate
    std::array<Univariate, d> factors;
};

/// @brief Derivative of a sum of products, of an order along each of three
///        directions, at a point of a list, of which each column holds the
///        coordinates of one. It vanishes for an order along a direction
///        that the points do not have
template<int d>
double derivative_of(const std::vector<Product<d>>& sum,
                     const std::array<int, 3>& orders,
                     const Eigen::MatrixXd& points,
                     Eigen::Index q)
{
    // Loop over the directions l that the points do not have
    for (std::size_t l = d; l < 3; ++l) {
        if (orders[l] > 0) {
            return 0.0;
        }
    }

    double value = 0.0;

    // Loop over the products of the sum
    for (const Product<d>& product : sum) {
        double term = product.constant;

        // Loop over the directions l of the factors
        for (std::size_t l = 0; l < d; ++l) {
            term *= derivative_of(product.factors[l], orders[l],
                                  points(static_cast<Eigen::Index>(l), q));
        }

        value += term;
    }

    return value;
}

/// @brief A flow of the tests: a velocity that is the curl of a potential,
///        so that its divergence vanishes, and a pressure, both sums of
///        products. Component k of the velocity is d_i psi_j - d_j psi_i
///        with (k, i, j) a cyclic permutation of the directions. In two
///        directions only the last component of the potential is not zero,
///        the stream function: u = (d_1 psi_2, -d_0 psi_2)
template<int d> struct Flow
{
    /// @brief Components psi of the potential
    std::array<std::vector<Product<d>>, 3> potential;

    /// @brief Pressure
    std::vector<Product<d>> pressure;
};

/// @brief Values of a flow at a point
template<int d> struct FlowValues
{
    /// @brief Component k of the velocity
    std::array<double, d> velocity;

    /// @brief Derivative along l of component k of the velocity, at [k][l]
    std::array<std::array<double, d>, d> gradient;

    /// @brief Laplacian of component k of the velocity
    std::array<double, d> laplacian;

    /// @brief Pressure
    double pressure;

    /// @brief Derivative of the pressure along each direction
    std::array<double, d> pressure_gradient;
};

/// @brief Evaluates a flow at a point of a list, of which each column holds
///        the coordinates of one
template<int d>
void evaluate(const Flow<d>& flow,
              const Eigen::MatrixXd& points,
              Eigen::Index q,
              FlowValues<d>& values)
{
    // Loop over the components k of the velocity
    for (std::size_t k = 0; k < d; ++k) {
        const std::size_t i = (k + 1) % 3;
        const std::size_t j = (k + 2) % 3;

        // The orders of d_i, which acts on psi_j, and of d_j, on psi_i
        std::array<int, 3> along_i{};
        std::array<int, 3> along_j{};
        along_i[i] = 1;
        along_j[j] = 1;

        values.velocity[k] =
            derivative_of(flow.potential[j], along_i, points, q)
            - derivative_of(flow.potential[i], along_j, points, q);
        values.laplacian[k] = 0.0;

        // Loop over the directions l of the derivatives of the velocity
        for (std::size_t l = 0; l < d; ++l) {
            std::array<int, 3> once_i = along_i;
            std::array<int, 3> once_j = along_j;
            std::array<int, 3> twice_i = along_i;
            std::array<int, 3> twice_j = along_j;
            once_i[l] += 1;
            once_j[l] += 1;
            twice_i[l] += 2;
            twice_j[l] += 2;

            values.gradient[k][l] =
                derivative_of(flow.potential[j], once_i, points, q)
                - derivative_of(flow.potential[i], once_j, points, q);
            values.laplacian[k] +=
                derivative_of(flow.potential[j], twice_i, points, q)
                - derivative_of(flow.potential[i], twice_j, points, q);
        }

        std::array<int, 3> along_k{};
        along_k[k] = 1;

        values.pressure_gradient[k] =
            derivative_of(flow.pressure, along_k, points, q);
    }

    values.pressure = derivative_of(flow.pressure, {0, 0, 0}, points, q);
}

/// @brief A polynomial flow that the spaces of a pressure of given degrees,
///        1 or 2 in each direction, hold. With p_l the degree of the
///        pressure along direction l, r_l a polynomial of degree p_l + 1
///        and t_l one of degree p_l, component j of the potential is
///
///            psi_j = a_j t_j(x_j) prod_{l != j} r_l(x_l)
///
///        so that component k of the velocity has the degree p_k + 1 along
///        its own direction and p_l along the others. In two directions the
///        stream function is a_2 r_0(x) r_1(y) + 0.8 x y, which is no
///        product.
///        The pressure is that of the tests of the Darcy problem,
///
///            p = prod_{k} q_k(x_k) + sum_{k} s_k x_k
///
///        with q_k of degree p_k. Nothing is symmetric in the coordinates
template<int d> Flow<d> polynomial_flow(const std::array<int, d>& degrees)
{
    const Univariate::Kind polynomial = Univariate::Kind::polynomial;
    const Univariate one{polynomial, {1.0, 0.0, 0.0, 0.0}};
    const Univariate identity{polynomial, {0.0, 1.0, 0.0, 0.0}};

    // r_l = 0.6 + x + r_2 x^2 + r_3 x^3, t_l = 1 + t_1 x + t_2 x^2 and
    // q_l = 1 + q_1 x + q_2 x^2, each with its highest power only where the
    // pressure has the degree 2 along direction l
    const std::array<double, 3> a{1.0, -0.8, 1.2};
    const std::array<double, 3> r_2{0.7, -1.1, 0.9};
    const std::array<double, 3> r_3{-0.5, 0.8, 0.6};
    const std::array<double, 3> t_1{0.9, -0.6, 1.3};
    const std::array<double, 3> t_2{-0.7, 0.5, 0.4};
    const std::array<double, 3> q_1{0.7, -1.3, 0.5};
    const std::array<double, 3> q_2{-0.9, 0.6, 1.1};
    const std::array<double, 3> s{0.4, -0.8, 1.2};

    std::array<Univariate, d> r;
    std::array<Univariate, d> t;
    std::array<Univariate, d> pressure_factors;

    for (std::size_t l = 0; l < d; ++l) {
        const bool quadratic = degrees[l] >= 2;

        r[l] = {polynomial, {0.6, 1.0, r_2[l], quadratic ? r_3[l] : 0.0}};
        t[l] = {polynomial, {1.0, t_1[l], quadratic ? t_2[l] : 0.0, 0.0}};
        pressure_factors[l] = {polynomial,
                               {1.0, q_1[l], quadratic ? q_2[l] : 0.0, 0.0}};
    }

    Flow<d> flow;

    if constexpr (d == 2) {
        flow.potential[2] = {Product<2>{a[2], {r[0], r[1]}},
                             Product<2>{0.8, {identity, identity}}};
    }
    else {
        flow.potential[0] = {Product<3>{a[0], {t[0], r[1], r[2]}}};
        flow.potential[1] = {Product<3>{a[1], {r[0], t[1], r[2]}}};
        flow.potential[2] = {Product<3>{a[2], {r[0], r[1], t[2]}}};
    }

    flow.pressure = {Product<d>{1.0, pressure_factors}};

    for (std::size_t k = 0; k < d; ++k) {
        std::array<Univariate, d> factors = in_each_direction<d>(one);
        factors[k] = identity;

        flow.pressure.push_back(Product<d>{s[k], factors});
    }

    return flow;
}

/// @brief The flow of the tests of convergence, which is no polynomial: the
///        stream function sin(3 x + 0.3) sin(2 y + 0.1) and the pressure
///        cos(x) exp(y) in two directions, and in three a potential of
///        products of sines with different phases and that pressure by
///        sin(z + 0.5). Neither the velocity nor the pressure vanishes on a
///        face of the unit box
template<int d> Flow<d> smooth_flow()
{
    const Univariate::Kind sine = Univariate::Kind::sine;
    const Univariate cosine{sine, {1.0, 0.5 * std::numbers::pi, 0.0, 0.0}};
    const Univariate exponential{Univariate::Kind::exponential,
                                 {1.0, 0.0, 0.0, 0.0}};

    Flow<d> flow;

    if constexpr (d == 2) {
        flow.potential[2] = {Product<2>{
            1.0, {Univariate{sine, {3.0, 0.3}}, Univariate{sine, {2.0, 0.1}}}}};
        flow.pressure = {Product<2>{1.0, {cosine, exponential}}};
    }
    else {
        flow.potential[0] = {Product<3>{0.5,
                                        {Univariate{sine, {1.0, 0.7}},
                                         Univariate{sine, {2.0, 0.4}},
                                         Univariate{sine, {1.5, 0.1}}}}};
        flow.potential[1] = {Product<3>{-0.7,
                                        {Univariate{sine, {3.0, 0.2}},
                                         Univariate{sine, {1.0, 0.5}},
                                         Univariate{sine, {1.5, 0.9}}}}};
        flow.potential[2] = {Product<3>{1.0,
                                        {Univariate{sine, {3.0, 0.3}},
                                         Univariate{sine, {2.0, 0.1}},
                                         Univariate{sine, {1.0, 1.2}}}}};
        flow.pressure = {Product<3>{
            1.0, {cosine, exponential, Univariate{sine, {1.0, 0.5}}}}};
    }

    return flow;
}

/// @brief Variant of Nitsche's method for the velocity
struct Method
{
    /// @brief Factor theta of the adjoint term: 1 for the symmetric method
    ///        and -1 for the skew-symmetric one
    double theta;

    /// @brief Whether the pressure functions take part in the test side
    bool test_pressure;
};

/// @brief The symmetric method, with a symmetric matrix
constexpr Method symmetric{1.0, true};

/// @brief The symmetric method without the pressure on the test side
constexpr Method pressure_free{1.0, false};

/// @brief The skew-symmetric method without the pressure on the test side
constexpr Method skew_pressure_free{-1.0, false};

/// @brief The three methods of the tests
constexpr std::array<Method, 3> methods{symmetric, pressure_free,
                                        skew_pressure_free};

/// @brief Errors of a solution of the Stokes problem
struct Errors
{
    /// @brief Norm in L2 of the error of the velocity
    double velocity;

    /// @brief Norm in L2 of the error of the pressure, less its mean when
    ///        the pressure is pinned
    double pressure;

    /// @brief Largest error of a component of the velocity at a point
    double velocity_at_points;

    /// @brief Largest error of the pressure at a point, against the exact
    ///        pressure less its value at the first corner of the box when
    ///        the pressure is pinned
    double pressure_at_points;

    /// @brief Largest divergence of the velocity at a point
    double divergence_at_points;

    /// @brief Largest derivative of a component of the velocity along its
    ///        own direction at a point: the size of the terms that the
    ///        divergence adds up
    double largest_derivative;

    /// @brief Size of the matrix of the problem less its transpose,
    ///        relative to that of the matrix
    double asymmetry;
};

/// @brief Fills the values of a coefficient with ones: the constants of the
///        forms on faces are those of their terms
void ones(const Eigen::MatrixXd&, Eigen::MatrixXd& values)
{
    values.setOnes();
}

/// @brief Errors of the Stokes problem of a flow with a method, on the
///        divergence-conforming spaces of some pressure knots. The traction
///        is given on one face of the grid and the velocity on the others,
///        or the velocity on every face. In the second case the pressure is
///        defined up to a constant, and its first function is pinned: held
///        at zero. That function is one at the first corner of the box,
///        where every other vanishes, so the pressure found approximates
///        the exact one less its value there, and its errors are taken
///        against that. The matrix has a block for each pair of components
///        of the velocity and for each component with the pressure, both
///        ways, all added by rows, and one of the pressure with itself when
///        it is pinned, for the diagonal of its row. The terms of the faces
///        are added by elements. The forms are integrated with two points
///        more than the largest degree of the pressure, and the errors with
///        four more, on the elements of each rank. The values of each field
///        are read from the local values of the solution after those of the
///        fields before it
template<int d>
Errors errors_of(
    MPI_Comm comm,
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    const std::array<KnotVector, d>& pressure_knots,
    const Flow<d>& flow,
    const Method& method,
    const std::optional<Face>& traction_face)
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
    const bool pinned = !traction_face.has_value();

    std::vector<std::array<int, 2>> pairs;

    // Loop over the components k of the velocity
    for (int k = 0; k < d; ++k) {
        pairs.push_back({k, d});
        pairs.push_back({d, k});

        // Loop over the components l that component k is paired with
        for (int l = 0; l < d; ++l) {
            pairs.push_back({k, l});
        }
    }

    // The pressure with itself has no term: its block is there for the
    // diagonal of the row that is pinned
    if (pinned) {
        pairs.push_back({d, d});
    }

    Matrix matrix(mixed, pairs);
    Vector load(mixed);
    Vector solution = load.duplicate();

    // Loop over the components k of the velocity
    for (int k = 0; k < d; ++k) {
        const FunctionSpace<d>& component = mixed.field(k);

        // (2 mu eps(u), eps(v)) = mu sum_{k,l} (d_l u_k + d_k u_l, d_l v_k):
        // the rows of component k, with the columns of each component l
        for (int l = 0; l < d; ++l) {
            if (l == k) {
                std::vector<BilinearTerm<d>> terms;

                // Loop over the directions m of the derivatives
                for (int m = 0; m < d; ++m) {
                    BilinearTerm<d> term{
                        {}, {}, m == k ? 2.0 * viscosity : viscosity};
                    term.test_orders[m] = 1;
                    term.trial_orders[m] = 1;
                    terms.push_back(term);
                }

                const SeparableBilinearForm<d> own(component, component,
                                                   quadrature, terms);

                assemble(own, component, matrix.block(k, k));
            }
            else {
                // mu (d_k u_l, d_l v_k)
                BilinearTerm<d> term{{}, {}, viscosity};
                term.test_orders[l] = 1;
                term.trial_orders[k] = 1;

                const SeparableBilinearForm<d> cross(component, mixed.field(l),
                                                     quadrature, {term});

                assemble(cross, component, matrix.block(k, l));
            }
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

        // (f, v), with f = -mu Laplacian(u) + grad p, since div u = 0
        const LinearForm<d> force(component, quadrature, {LinearTerm<d>{{}}});

        assemble(
            force, component,
            [&flow, k](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                FlowValues<d> exact;

                // Loop over the points q of the element
                for (Eigen::Index q = 0; q < points.cols(); ++q) {
                    evaluate(flow, points, q, exact);

                    values(q, 0) = -viscosity * exact.laplacian[k]
                                   + exact.pressure_gradient[k];
                }
            },
            load.block(k));
    }

    // Loop over the directions m normal to the faces
    for (int m = 0; m < d; ++m) {
        // Loop over the two sides of direction m
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{m, side};
            const double sign = side == Side::lower ? -1.0 : 1.0;
            const bool has_traction = traction_face.has_value()
                                      && traction_face->direction == m
                                      && traction_face->side == side;

            // Loop over the components k of the velocity
            for (int k = 0; k < d; ++k) {
                const FunctionSpace<d>& component = mixed.field(k);

                if (has_traction) {
                    // <t, v>, with t_k = s (mu (d_m u_k + d_k u_m)
                    // - p delta_km)
                    const LinearForm<d> traction(component, quadrature, face,
                                                 {LinearTerm<d>{{}}});

                    assemble(
                        traction, component,
                        [&flow, k, m, sign](const Eigen::MatrixXd& points,
                                            Eigen::MatrixXd& values) {
                            FlowValues<d> exact;

                            // Loop over the points q of the face
                            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                                evaluate(flow, points, q, exact);

                                values(q, 0) =
                                    sign
                                    * (viscosity
                                           * (exact.gradient[k][m]
                                              + exact.gradient[m][k])
                                       - (k == m ? exact.pressure : 0.0));
                            }
                        },
                        load.block(k));

                    continue;
                }

                // The flux of component k alone, s c d_m u_k, with its
                // adjoint term, its penalty and the values g_k
                const double constant = k == m ? 2.0 * viscosity : viscosity;
                Flux<d> flux;
                FluxTerm<d> normal_derivative{{}, constant};
                normal_derivative.orders[m] = 1;
                flux[m] = {normal_derivative};

                const NitscheCondition<d> condition(component, quadrature, face,
                                                    flux, method.theta,
                                                    chi * constant);

                assemble(condition, component, matrix.block(k, k));
                assemble(
                    condition, component,
                    [&flow, k](const Eigen::MatrixXd& points,
                               Eigen::MatrixXd& values) {
                        FlowValues<d> exact;

                        // Loop over the points q of the face
                        for (Eigen::Index q = 0; q < points.cols(); ++q) {
                            evaluate(flow, points, q, exact);

                            values(q, 0) = exact.velocity[k];
                        }
                    },
                    load.block(k));

                if (k != m) {
                    const FunctionSpace<d>& normal = mixed.field(m);

                    // -s mu <d_k u_m, v_k>: the rest of the traction of
                    // component k, from the normal component
                    BilinearTerm<d> cross_term{{}, {}, -sign * viscosity};
                    cross_term.trial_orders[k] = 1;

                    const BilinearForm<d> cross(component, normal, quadrature,
                                                face, {cross_term});

                    assemble(cross, component, normal, ones,
                             matrix.block(k, m));

                    // Its adjoint term, -theta s mu <u_k - g_k, d_k v_m>,
                    // in the rows of the normal component
                    const double factor = -method.theta * sign * viscosity;
                    BilinearTerm<d> adjoint_term{{}, {}, factor};
                    LinearTerm<d> data_term{{}};
                    adjoint_term.test_orders[k] = 1;
                    data_term.test_orders[k] = 1;

                    const BilinearForm<d> adjoint(normal, component, quadrature,
                                                  face, {adjoint_term});
                    const LinearForm<d> data(normal, quadrature, face,
                                             {data_term});

                    assemble(adjoint, normal, component, ones,
                             matrix.block(m, k));
                    assemble(
                        data, normal,
                        [&flow, k, factor](const Eigen::MatrixXd& points,
                                           Eigen::MatrixXd& values) {
                            FlowValues<d> exact;

                            // Loop over the points q of the face
                            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                                evaluate(flow, points, q, exact);

                                values(q, 0) = factor * exact.velocity[k];
                            }
                        },
                        load.block(m));
                }
                else {
                    // s <p, v_m>: the pressure of the traction
                    const BilinearForm<d> pressure_of_traction(
                        component, pressure_space, quadrature, face,
                        {BilinearTerm<d>{{}, {}, sign}});

                    assemble(pressure_of_traction, component, pressure_space,
                             ones, matrix.block(m, d));

                    if (!method.test_pressure) {
                        continue;
                    }

                    // s <q, u_m - g_m>: the pressure on the test side
                    const BilinearForm<d> tested(
                        pressure_space, component, quadrature, face,
                        {BilinearTerm<d>{{}, {}, sign}});
                    const LinearForm<d> tested_data(pressure_space, quadrature,
                                                    face, {LinearTerm<d>{{}}});

                    assemble(tested, pressure_space, component, ones,
                             matrix.block(d, m));
                    assemble(
                        tested_data, pressure_space,
                        [&flow, m, sign](const Eigen::MatrixXd& points,
                                         Eigen::MatrixXd& values) {
                            FlowValues<d> exact;

                            // Loop over the points q of the face
                            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                                evaluate(flow, points, q, exact);

                                values(q, 0) = sign * exact.velocity[m];
                            }
                        },
                        load.block(d));
                }
            }
        }
    }

    matrix.finalize();
    load.finalize();

    if (pinned) {
        // The first function of the pressure is the first one active on the
        // first element of the grid. The rank that holds that element finds
        // its index among the functions of all the fields, whose local
        // indices follow one field after another, and tells the others
        const typename CartesianPartition<d>::Box box = elements.owned_box();
        bool holds_first = true;

        for (int k = 0; k < d; ++k) {
            holds_first = holds_first && box.begin[k] == 0 && box.end[k] > 0;
        }

        std::int64_t pinned_row = -1;

        if (holds_first) {
            std::size_t local =
                static_cast<std::size_t>(pressure_space.dofs_on(0)[0]);

            for (int f = 0; f < d; ++f) {
                local += static_cast<std::size_t>(
                    mixed.field(f).index_map().num_local());
            }

            pinned_row = mixed.index_map().local_to_global()[local];
        }

        MPI_Allreduce(MPI_IN_PLACE, &pinned_row, 1, MPI_INT64_T, MPI_MAX, comm);

        // The row and the column of that function are zeroed, with a one on
        // the diagonal, by the rank that owns it. The solution holds zeros,
        // so the load there becomes zero
        PetscInt first_row = 0;
        PetscInt last_row = 0;
        check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

        std::vector<PetscInt> rows;

        if (pinned_row >= first_row && pinned_row < last_row) {
            rows.push_back(static_cast<PetscInt>(pinned_row));
        }

        check(MatZeroRowsColumns(matrix.mat(),
                                 static_cast<PetscInt>(rows.size()),
                                 rows.data(), 1.0, solution.vec(), load.vec()));
    }

    // The matrix less its transpose, against the matrix: the terms of the
    // symmetric method are each the transpose of another, or of themselves
    Mat transpose = nullptr;
    PetscReal difference_norm = 0.0;
    PetscReal matrix_norm = 0.0;
    check(MatTranspose(matrix.mat(), MAT_INITIAL_MATRIX, &transpose));
    check(MatAXPY(transpose, -1.0, matrix.mat(), DIFFERENT_NONZERO_PATTERN));
    check(MatNorm(transpose, NORM_FROBENIUS, &difference_norm));
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &matrix_norm));
    check(MatDestroy(&transpose));

    LinearSolver solver(matrix);
    solver.solve(load, solution);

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
    FlowValues<d> exact;

    // The pinned pressure vanishes at the first corner of the box, so it is
    // compared with the exact one less its value there
    double pressure_offset = 0.0;

    if (pinned) {
        Eigen::MatrixXd corner(d, 1);

        for (int k = 0; k < d; ++k) {
            corner(k, 0) = pressure_knots[k].knots().front();
        }

        evaluate(flow, corner, 0, exact);
        pressure_offset = exact.pressure;
    }

    // The integrals of the squares of the errors of the velocity and of the
    // pressure, of the error of the pressure and of one
    std::array<double, 4> integrals{0.0, 0.0, 0.0, 0.0};

    // The largest error of the velocity, error of the pressure, divergence
    // and derivative at the points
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
            evaluate(flow, points, q, exact);

            const double pressure_error = values.col(q).dot(coefficients)
                                          - (exact.pressure - pressure_offset);

            // Loop over the components k of the velocity
            for (int k = 0; k < d; ++k) {
                const double velocity_error =
                    velocity(k, q) - exact.velocity[k];

                integrals[0] += weights(q) * velocity_error * velocity_error;
                largest[0] = std::max(largest[0], std::abs(velocity_error));
            }

            integrals[1] += weights(q) * pressure_error * pressure_error;
            integrals[2] += weights(q) * pressure_error;
            integrals[3] += weights(q);
            largest[1] = std::max(largest[1], std::abs(pressure_error));
            largest[2] =
                std::max(largest[2], std::abs(divergence_of_velocity(q)));
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, integrals.data(), 4, MPI_DOUBLE, MPI_SUM, comm);
    MPI_Allreduce(MPI_IN_PLACE, largest.data(), 4, MPI_DOUBLE, MPI_MAX, comm);

    // The pin fixes the constant of the pressure by its value at one point,
    // whose error is a constant in the error e of the pressure: the norm is
    // taken without the mean of e, int e^2 - (int e)^2 / int 1
    const double pressure_square =
        pinned ? integrals[1] - integrals[2] * integrals[2] / integrals[3]
               : integrals[1];

    return {.velocity = std::sqrt(integrals[0]),
            .pressure = std::sqrt(std::max(pressure_square, 0.0)),
            .velocity_at_points = largest[0],
            .pressure_at_points = largest[1],
            .divergence_at_points = largest[2],
            .largest_derivative = largest[3],
            .asymmetry = difference_norm / matrix_norm};
}

/// @brief Orders of convergence of the velocity and of the pressure in L2
///        at a degree of the pressure, between 4 and 8 elements per
///        direction, for the flow of the tests of convergence with the
///        velocity given on every face. The errors are added over the
///        ranks, so every rank has the same orders
template<int d>
std::array<double, 2> orders_of(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    const Method& method)
{
    const Errors coarse =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks,
                     in_each_direction<d, KnotVector>(uniform(degree, 4)),
                     smooth_flow<d>(), method, std::nullopt);
    const Errors fine =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks,
                     in_each_direction<d, KnotVector>(uniform(degree, 8)),
                     smooth_flow<d>(), method, std::nullopt);

    // Halving the elements divides an error of order r by 2^r
    return {std::log2(coarse.velocity / fine.velocity),
            std::log2(coarse.pressure / fine.pressure)};
}

/// @brief Largest difference, relative to their size, between the errors in
///        L2 of a problem solved by all the ranks and those of the same
///        problem solved by the calling rank alone
template<int d>
double difference_alone(
    const typename CartesianPartition<d>::MultiIndex& grid_of_ranks,
    int degree,
    const Method& method,
    const std::optional<Face>& traction_face)
{
    typename CartesianPartition<d>::MultiIndex one_rank;
    one_rank.fill(1);

    const std::array<KnotVector, d> knots =
        in_each_direction<d, KnotVector>(uniform(degree, 4));

    const Errors together =
        errors_of<d>(MPI_COMM_WORLD, grid_of_ranks, knots, smooth_flow<d>(),
                     method, traction_face);
    const Errors alone = errors_of<d>(MPI_COMM_SELF, one_rank, knots,
                                      smooth_flow<d>(), method, traction_face);

    return std::max(
        std::abs(together.velocity - alone.velocity) / alone.velocity,
        std::abs(together.pressure - alone.pressure) / alone.pressure);
}

} // namespace

TEST_CASE("A velocity and a pressure of the spaces are the solution of their "
          "Stokes problem, the pressure up to a constant",
          "[stokes]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // A polynomial flow of the spaces with its velocity given on every
    // face, on elements of unequal lengths, in the three methods. Both
    // fields are found at the points: a defect in the rows of the velocity
    // can leave the velocity right and the pressure wrong. The velocity is
    // found to 1e-9 and the pressure, which the penalty of the method
    // conditions worse, to 1e-6: the exact pressure less its value at the
    // first corner, where the pinned one vanishes. Only the method with
    // theta = 1 and the pressure on the test side has a symmetric matrix.
    // The adjoint terms multiply u - g, which vanishes for a flow of the
    // spaces, so a patch does not tell their factor theta: the symmetry of
    // the matrix does for theta = 1, and for theta = -1 the terms between
    // two components, which are written here, are checked by nothing
    SECTION("In two directions")
    {
        for (const Method& method : methods) {
            const Errors errors = errors_of<2>(
                MPI_COMM_WORLD, grids_2d.at(size), patch_pressure<2>(),
                polynomial_flow<2>({2, 2}), method, std::nullopt);

            CAPTURE(method.theta, method.test_pressure,
                    errors.velocity_at_points, errors.pressure_at_points,
                    errors.divergence_at_points, errors.largest_derivative,
                    errors.asymmetry);
            REQUIRE(errors.velocity_at_points <= 1e-9);
            REQUIRE(errors.pressure_at_points <= 1e-6);
            REQUIRE(errors.divergence_at_points
                    <= 1e-9 * errors.largest_derivative);
            REQUIRE(errors.largest_derivative > 1.0);

            const bool is_symmetric =
                method.theta == 1.0 && method.test_pressure;

            REQUIRE((errors.asymmetry <= 1e-12) == is_symmetric);
            REQUIRE((errors.asymmetry > 1e-6) == !is_symmetric);
        }
    }

    SECTION("In three directions")
    {
        for (const Method& method : methods) {
            const Errors errors = errors_of<3>(
                MPI_COMM_WORLD, grids_3d.at(size), patch_pressure<3>(),
                polynomial_flow<3>({2, 2, 1}), method, std::nullopt);

            CAPTURE(method.theta, method.test_pressure,
                    errors.velocity_at_points, errors.pressure_at_points,
                    errors.divergence_at_points, errors.largest_derivative,
                    errors.asymmetry);
            REQUIRE(errors.velocity_at_points <= 1e-9);
            REQUIRE(errors.pressure_at_points <= 1e-6);
            REQUIRE(errors.divergence_at_points
                    <= 1e-9 * errors.largest_derivative);
            REQUIRE(errors.largest_derivative > 1.0);

            const bool is_symmetric =
                method.theta == 1.0 && method.test_pressure;

            REQUIRE((errors.asymmetry <= 1e-12) == is_symmetric);
            REQUIRE((errors.asymmetry > 1e-6) == !is_symmetric);
        }
    }
}

TEST_CASE("The traction given on a face fixes the pressure of the Stokes "
          "problem with its constant",
          "[stokes]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // The same polynomial flow with its traction given on one face and its
    // velocity on the others. No pressure is pinned, so the pressure is
    // found with its constant, which the sign of the traction decides. The
    // derivatives of the velocity found are not zero: a solution that is no
    // number has no largest error
    SECTION("In two directions, on the upper face of direction 0")
    {
        for (const Method& method : methods) {
            const Errors errors = errors_of<2>(
                MPI_COMM_WORLD, grids_2d.at(size), patch_pressure<2>(),
                polynomial_flow<2>({2, 2}), method, Face{0, Side::upper});

            CAPTURE(method.theta, method.test_pressure,
                    errors.velocity_at_points, errors.pressure_at_points,
                    errors.largest_derivative);
            REQUIRE(errors.velocity_at_points <= 1e-9);
            REQUIRE(errors.pressure_at_points <= 1e-6);
            REQUIRE(errors.largest_derivative > 1.0);
        }
    }

    SECTION("In three directions, on the lower face of direction 2")
    {
        for (const Method& method : methods) {
            const Errors errors = errors_of<3>(
                MPI_COMM_WORLD, grids_3d.at(size), patch_pressure<3>(),
                polynomial_flow<3>({2, 2, 1}), method, Face{2, Side::lower});

            CAPTURE(method.theta, method.test_pressure,
                    errors.velocity_at_points, errors.pressure_at_points,
                    errors.largest_derivative);
            REQUIRE(errors.velocity_at_points <= 1e-9);
            REQUIRE(errors.pressure_at_points <= 1e-6);
            REQUIRE(errors.largest_derivative > 1.0);
        }
    }
}

TEST_CASE("The divergence of the velocity vanishes at every point when the "
          "pressure is left out of the test side",
          "[stokes]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // A velocity that is no polynomial, with the traction on one face and
    // no pressure pinned, so that every equation of the divergence is kept.
    // The divergence of a velocity of the spaces lies in the pressure
    // space, so it vanishes: to round-off against the derivatives that add
    // up to it, while the velocity has an error. With the pressure on the
    // test side the equations of the divergence hold the values on the
    // faces, and it does not vanish
    SECTION("In two directions")
    {
        // Loop over the methods without the pressure on the test side
        for (const Method& method : {pressure_free, skew_pressure_free}) {
            const Errors errors =
                errors_of<2>(MPI_COMM_WORLD, grids_2d.at(size),
                             in_each_direction<2, KnotVector>(uniform(1, 4)),
                             smooth_flow<2>(), method, Face{1, Side::lower});

            CAPTURE(method.theta, errors.divergence_at_points,
                    errors.largest_derivative, errors.velocity);
            REQUIRE(errors.divergence_at_points
                    <= 1e-9 * errors.largest_derivative);
            REQUIRE(errors.largest_derivative > 1.0);
            REQUIRE(errors.velocity > 1e-4);
        }

        const Errors tested =
            errors_of<2>(MPI_COMM_WORLD, grids_2d.at(size),
                         in_each_direction<2, KnotVector>(uniform(1, 4)),
                         smooth_flow<2>(), symmetric, Face{1, Side::lower});

        CAPTURE(tested.divergence_at_points, tested.largest_derivative);
        REQUIRE(tested.divergence_at_points > 1e-6 * tested.largest_derivative);
    }

    SECTION("In three directions")
    {
        // Loop over the methods without the pressure on the test side
        for (const Method& method : {pressure_free, skew_pressure_free}) {
            const Errors errors =
                errors_of<3>(MPI_COMM_WORLD, grids_3d.at(size),
                             in_each_direction<3, KnotVector>(uniform(1, 4)),
                             smooth_flow<3>(), method, Face{0, Side::upper});

            CAPTURE(method.theta, errors.divergence_at_points,
                    errors.largest_derivative, errors.velocity);
            REQUIRE(errors.divergence_at_points
                    <= 1e-9 * errors.largest_derivative);
            REQUIRE(errors.largest_derivative > 1.0);
            REQUIRE(errors.velocity > 1e-4);
        }
    }
}

TEST_CASE("The Stokes problem converges at the order of the degree of the "
          "pressure plus one",
          "[stokes]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // Between 4 and 8 elements per direction, with the velocity given on
    // every face, the orders of the velocity and of the pressure in L2 are
    // above p + 0.8: in the three methods in two directions, and in the
    // symmetric one in three, where the others add only time
    SECTION("In two directions")
    {
        // Loop over the methods
        for (const Method& method : methods) {
            // Loop over the degrees p of the pressure
            for (int degree = 1; degree <= 2; ++degree) {
                const std::array<double, 2> orders =
                    orders_of<2>(grids_2d.at(size), degree, method);

                CAPTURE(method.theta, method.test_pressure, degree, orders[0],
                        orders[1]);
                REQUIRE(orders[0] > degree + 0.8);
                REQUIRE(orders[1] > degree + 0.8);
            }
        }
    }

    SECTION("In three directions")
    {
        const std::array<double, 2> orders =
            orders_of<3>(grids_3d.at(size), 1, symmetric);

        CAPTURE(orders[0], orders[1]);
        REQUIRE(orders[0] > 1.8);
        REQUIRE(orders[1] > 1.8);
    }
}

TEST_CASE("The errors of the Stokes problem are those of each rank alone",
          "[stokes]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    if (!has_mumps()) {
        SKIP("Written for PETSc with MUMPS");
    }

    // Every rank solves the problem again on its own, and the outcome is
    // reduced over the ranks before it is asserted: with a pinned pressure
    // and the symmetric method, and with a traction and the pressure left
    // out of the test side. The errors agree to 1e-8 of their size:
    // round-off is small against the solution, not against its error
    SECTION("In two directions")
    {
        const double pinned =
            difference_alone<2>(grids_2d.at(size), 2, symmetric, std::nullopt);
        const double with_traction = difference_alone<2>(
            grids_2d.at(size), 2, pressure_free, Face{0, Side::upper});

        INFO("differences " << pinned << " and " << with_traction);
        REQUIRE(on_every_rank(pinned <= 1e-8));
        REQUIRE(on_every_rank(with_traction <= 1e-8));
    }

    SECTION("In three directions")
    {
        const double pinned =
            difference_alone<3>(grids_3d.at(size), 1, symmetric, std::nullopt);
        const double with_traction = difference_alone<3>(
            grids_3d.at(size), 1, pressure_free, Face{2, Side::lower});

        INFO("differences " << pinned << " and " << with_traction);
        REQUIRE(on_every_rank(pinned <= 1e-8));
        REQUIRE(on_every_rank(with_traction <= 1e-8));
    }
}

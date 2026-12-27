/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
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
#include <iguanax/spaces/function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscksp.h>

using iguanax::assemble;
using iguanax::BilinearForm;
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
using iguanax::Vector;

namespace
{

/// @brief Error allowed in a coefficient of a direct solve, which the
///        conditioning of the matrix amplifies
constexpr double tolerance = 1e-11;

/// @brief Number of points of the rule of every direction, which integrates
///        exactly the products that the tests form
constexpr int num_points = 4;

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

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief A grid of ranks on 5 x 3 x 2 elements for each number of ranks
///        the tests run on
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief Knot vectors of degrees 2, 1 and 1 on 5 x 3 x 2 elements of
///        unequal lengths, the first with double knots, of which a space
///        takes the first directions
std::array<KnotVector, 3> knot_vectors()
{
    return {KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 1.5, 3.0, 3.0, 4.0,
                           4.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
}

/// @brief Knot vectors of the space in a number of directions
template<int d> std::array<KnotVector, d> knot_vectors_in()
{
    const std::array<KnotVector, 3> all = knot_vectors();

    if constexpr (d == 1) {
        return {all[0]};
    }
    else if constexpr (d == 2) {
        return {all[0], all[1]};
    }
    else {
        return all;
    }
}

/// @brief Greville abscissa of every function of a knot vector of degree p,
///        the mean of the knots t_{i+1} to t_{i+p}: the coefficients of the
///        function u in the basis
std::vector<double> greville(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> abscissae(knot_vector.num_functions());

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        double sum = 0.0;

        for (int j = 1; j <= degree; ++j) {
            sum += knots[i + j];
        }

        abscissae[i] = sum / degree;
    }

    return abscissae;
}

/// @brief A function of a space: the product over the directions of
///        a_k + b_k u_k, given by the pair (a_k, b_k) of each direction. Its
///        coefficients are the products of its factors at the Greville
///        abscissae
template<int d> using Product = std::array<std::array<double, 2>, d>;

/// @brief A system of a space, set up by every rank: its space, its rule
///        and its matrix, with what the tests do on them
template<int d> struct System
{
    explicit System(const CartesianPartition<d>& elements)
        : knots(knot_vectors_in<d>()),
          quadrature(rules()),
          space(knots, elements),
          matrix(space, space)
    {
    }

    /// @brief The same rule in each direction
    static std::array<GaussLegendre, d> rules()
    {
        const GaussLegendre rule(num_points);

        if constexpr (d == 1) {
            return {rule};
        }
        else if constexpr (d == 2) {
            return {rule, rule};
        }
        else {
            return {rule, rule, rule};
        }
    }

    /// @brief Adds the mass matrix by the rows of the functions of the rank
    void add_mass()
    {
        const SeparableBilinearForm<d> form(space, space, quadrature,
                                            {BilinearTerm<d>{{}, {}, 1.0}});

        assemble(form, space, matrix);
    }

    /// @brief Assembles and finalizes the load vector of a function
    void load(const Product<d>& function, Vector& vector) const
    {
        std::vector<LinearTerm<d>> terms(1);
        terms[0].test_orders.fill(0);

        const LinearForm<d> form(space, quadrature, terms);

        assemble(
            form, space,
            [&function](const Eigen::MatrixXd& points,
                        Eigen::MatrixXd& values) {
                // Loop over the points q of the element
                for (Eigen::Index q = 0; q < points.cols(); ++q) {
                    double value = 1.0;

                    for (int k = 0; k < d; ++k) {
                        value *= function[k][0] + function[k][1] * points(k, q);
                    }

                    values(q, 0) = value;
                }
            },
            vector);
        vector.finalize();
    }

    /// @brief Largest difference, over the functions of every rank, between
    ///        the values of a vector and a multiple of the coefficients of
    ///        a function
    double error(const Vector& vector,
                 const Product<d>& function,
                 double multiple) const
    {
        std::array<std::vector<double>, d> abscissae;

        for (int k = 0; k < d; ++k) {
            abscissae[k] = greville(knots[k]);
        }

        const auto [first, last] = space.owned_functions();

        PetscInt num_owned = 0;
        const PetscScalar* owned = nullptr;
        check(VecGetLocalSize(vector.vec(), &num_owned));
        check(VecGetArrayRead(vector.vec(), &owned));

        double largest = 0.0;

        // Loop over the functions n that the rank owns, in the order of
        // their global indices: their box with direction 0 fastest
        for (PetscInt n = 0; n < num_owned; ++n) {
            double exact = multiple;
            PetscInt rest = n;

            for (int k = 0; k < d; ++k) {
                const int width = last[k] - first[k];
                const double u = abscissae[k][first[k] + rest % width];

                exact *= function[k][0] + function[k][1] * u;
                rest /= width;
            }

            largest = std::max(largest, std::abs(owned[n] - exact));
        }

        check(VecRestoreArrayRead(vector.vec(), &owned));

        MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX,
                      MPI_COMM_WORLD);

        return largest;
    }

    /// @brief Knot vector of each direction
    std::array<KnotVector, d> knots;

    /// @brief Rule of the elements
    Quadrature<d> quadrature;

    /// @brief Space of the functions, on the partition of its elements
    FunctionSpace<d> space;

    /// @brief Matrix of the space with itself
    Matrix matrix;
};

/// @brief Largest error of the coefficients of a function that a new solver
///        of the mass matrix gives from its load vector
template<int d>
double projection_error(const CartesianPartition<d>& elements,
                        const Product<d>& function)
{
    System<d> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    system.load(function, load);

    LinearSolver solver(system.matrix);
    solver.solve(load, solution);

    return system.error(solution, function, 1.0);
}

/// @brief Largest error of the coefficients of a function u, a product of
///        factors linear in each coordinate, that a solver gives for the
///        problem -Laplacian u + u = f with the flux d_n u given on every
///        face of the grid. The matrix is the stiffness plus the mass, by
///        rows. The Laplacian of u vanishes, so the load is that of f = u
///        on the elements plus, on each face, that of the flux, which is
///        minus or plus the derivative along the direction of the face
template<int d>
double neumann_error(const CartesianPartition<d>& elements,
                     const Product<d>& function)
{
    System<d> system(elements);

    // The mass, and one term of the Laplacian per direction
    std::vector<BilinearTerm<d>> terms(1 + d, BilinearTerm<d>{{}, {}, 1.0});

    for (int k = 0; k < d; ++k) {
        terms[1 + k].test_orders[k] = 1;
        terms[1 + k].trial_orders[k] = 1;
    }

    const SeparableBilinearForm<d> form(system.space, system.space,
                                        system.quadrature, terms);

    assemble(form, system.space, system.matrix);
    system.matrix.finalize();

    std::vector<LinearTerm<d>> load_terms(1);
    load_terms[0].test_orders.fill(0);

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    // The load on the elements, and then on the faces, before the values
    // of other ranks are sent
    const LinearForm<d> load_form(system.space, system.quadrature, load_terms);

    assemble(
        load_form, system.space,
        [&function](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                double value = 1.0;

                for (int k = 0; k < d; ++k) {
                    value *= function[k][0] + function[k][1] * points(k, q);
                }

                values(q, 0) = value;
            }
        },
        load);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const LinearForm<d> flux_form(system.space, system.quadrature,
                                          {k, side}, load_terms);
            const double sign = side == Side::lower ? -1.0 : 1.0;

            assemble(
                flux_form, system.space,
                [&function, k, sign](const Eigen::MatrixXd& points,
                                     Eigen::MatrixXd& values) {
                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        // d_n u = +-b_k prod_{l != k} (a_l + b_l u_l)
                        double value = sign * function[k][1];

                        // Loop over the other directions l
                        for (int l = 0; l < d; ++l) {
                            if (l != k) {
                                value *= function[l][0]
                                         + function[l][1] * points(l, q);
                            }
                        }

                        values(q, 0) = value;
                    }
                },
                load);
        }
    }

    load.finalize();

    LinearSolver solver(system.matrix);
    solver.solve(load, solution);

    return system.error(solution, function, 1.0);
}

/// @brief Largest error of the coefficients of a function u, a product of
///        factors linear in each coordinate, that a solver gives for the
///        problem -Laplacian u + u = f with the Robin condition
///        d_n u + kappa u = g on every face of the grid, for the
///        coefficient kappa = 1 + sum_{l} (l + 1) u_l^2 / 10, which varies
///        along every face. The matrix is the stiffness plus the mass, by
///        rows, plus on each face the mass of kappa, by elements. The
///        Laplacian of u vanishes, so the load is that of f = u on the
///        elements plus, on each face, that of g
template<int d>
double robin_error(const CartesianPartition<d>& elements,
                   const Product<d>& function)
{
    System<d> system(elements);

    // The mass, and one term of the Laplacian per direction
    std::vector<BilinearTerm<d>> terms(1 + d, BilinearTerm<d>{{}, {}, 1.0});

    for (int k = 0; k < d; ++k) {
        terms[1 + k].test_orders[k] = 1;
        terms[1 + k].trial_orders[k] = 1;
    }

    const SeparableBilinearForm<d> form(system.space, system.space,
                                        system.quadrature, terms);

    assemble(form, system.space, system.matrix);

    std::vector<LinearTerm<d>> load_terms(1);
    load_terms[0].test_orders.fill(0);

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    // The function u and the coefficient kappa at a point
    const auto u = [&function](const Eigen::MatrixXd& points, Eigen::Index q) {
        double value = 1.0;

        for (int l = 0; l < d; ++l) {
            value *= function[l][0] + function[l][1] * points(l, q);
        }

        return value;
    };
    const auto kappa = [](const Eigen::MatrixXd& points, Eigen::Index q) {
        double value = 1.0;

        for (int l = 0; l < d; ++l) {
            value += 0.1 * (l + 1) * points(l, q) * points(l, q);
        }

        return value;
    };

    const LinearForm<d> load_form(system.space, system.quadrature, load_terms);

    assemble(
        load_form, system.space,
        [&u](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, 0) = u(points, q);
            }
        },
        load);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const BilinearForm<d> robin_form(system.space, system.space,
                                             system.quadrature, {k, side},
                                             {BilinearTerm<d>{{}, {}, 1.0}});
            const LinearForm<d> data_form(system.space, system.quadrature,
                                          {k, side}, load_terms);
            const double sign = side == Side::lower ? -1.0 : 1.0;

            // The mass of kappa on the face, beside the rows of the form
            assemble(
                robin_form, system.space, system.space,
                [&kappa](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& values) {
                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        values(q, 0) = kappa(points, q);
                    }
                },
                system.matrix);

            // g = d_n u + kappa u, with d_n u = +-b_k prod_{l != k}
            // (a_l + b_l u_l)
            assemble(
                data_form, system.space,
                [&function, &u, &kappa, k, sign](const Eigen::MatrixXd& points,
                                                 Eigen::MatrixXd& values) {
                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        double flux = sign * function[k][1];

                        // Loop over the other directions l
                        for (int l = 0; l < d; ++l) {
                            if (l != k) {
                                flux *= function[l][0]
                                        + function[l][1] * points(l, q);
                            }
                        }

                        values(q, 0) = flux + kappa(points, q) * u(points, q);
                    }
                },
                load);
        }
    }

    system.matrix.finalize();
    load.finalize();

    LinearSolver solver(system.matrix);
    solver.solve(load, solution);

    return system.error(solution, function, 1.0);
}

/// @brief Conductivity tensor of a diffusion problem, of which a problem
///        takes the first directions
using Conductivity = std::array<std::array<double, 3>, 3>;

/// @brief The conductivity of the Laplacian
constexpr Conductivity identity{
    {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};

/// @brief A conductivity tensor that is symmetric and positive definite,
///        with every entry different from zero, whose flux through a face
///        has derivatives along the face
constexpr Conductivity full_tensor{
    {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 2.0}}};

/// @brief Largest error of the coefficients of a function u, a product of
///        factors linear in each coordinate, that a solver gives for the
///        problem -div(K grad u) = f with the values of u imposed by
///        Nitsche's method: on every face of the grid, or on the lower ones
///        alone, with the flux n.K grad u given on the upper ones. The
///        matrix is the stiffness of K, by rows, plus the conditions, each
///        with the flux K grad u, the factor theta and the constant chi
///        by the conductivity along its normal. The source is minus the
///        mixed derivatives of u by the entries of K off its diagonal
template<int d>
double nitsche_error(const CartesianPartition<d>& elements,
                     const Product<d>& function,
                     const Conductivity& conductivity,
                     double theta,
                     double chi,
                     bool flux_on_upper_faces)
{
    System<d> system(elements);

    // One term of the stiffness and one of the flux per entry of K, and
    // none for those that vanish
    std::vector<BilinearTerm<d>> terms;
    Flux<d> flux;

    // Loop over the directions k of the derivative of the test function
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the derivative of the trial one
        for (int l = 0; l < d; ++l) {
            if (conductivity[k][l] != 0.0) {
                BilinearTerm<d> term{{}, {}, conductivity[k][l]};
                term.test_orders[k] = 1;
                term.trial_orders[l] = 1;
                terms.push_back(term);

                FluxTerm<d> flux_term{{}, conductivity[k][l]};
                flux_term.orders[l] = 1;
                flux[k].push_back(flux_term);
            }
        }
    }

    const SeparableBilinearForm<d> form(system.space, system.space,
                                        system.quadrature, terms);

    assemble(form, system.space, system.matrix);

    std::vector<LinearTerm<d>> load_terms(1);
    load_terms[0].test_orders.fill(0);

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    // The product of the factors of u in every direction but two, or but
    // one when the two are the same
    const auto others = [&function](const Eigen::MatrixXd& points,
                                    Eigen::Index q, int k, int l) {
        double value = 1.0;

        // Loop over the directions m of the factors
        for (int m = 0; m < d; ++m) {
            if (m != k && m != l) {
                value *= function[m][0] + function[m][1] * points(m, q);
            }
        }

        return value;
    };

    // f = -sum_{k != l} K_kl b_k b_l prod_{m != k, l} (a_m + b_m u_m)
    const LinearForm<d> load_form(system.space, system.quadrature, load_terms);

    assemble(
        load_form, system.space,
        [&function, &conductivity, &others](const Eigen::MatrixXd& points,
                                            Eigen::MatrixXd& values) {
            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                double value = 0.0;

                // Loop over the directions k
                for (int k = 0; k < d; ++k) {
                    // Loop over the other directions l
                    for (int l = 0; l < d; ++l) {
                        if (l != k) {
                            value -= conductivity[k][l] * function[k][1]
                                     * function[l][1] * others(points, q, k, l);
                        }
                    }
                }

                values(q, 0) = value;
            }
        },
        load);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            if (side == Side::upper && flux_on_upper_faces) {
                // n.K grad u = sum_{l} K_kl b_l prod_{m != l} (a_m + b_m u_m)
                const LinearForm<d> flux_form(system.space, system.quadrature,
                                              {k, side}, load_terms);

                assemble(
                    flux_form, system.space,
                    [&function, &conductivity, &others,
                     k](const Eigen::MatrixXd& points,
                        Eigen::MatrixXd& values) {
                        // Loop over the points q of the face
                        for (Eigen::Index q = 0; q < points.cols(); ++q) {
                            double value = 0.0;

                            // Loop over the directions l of the derivative
                            for (int l = 0; l < d; ++l) {
                                value += conductivity[k][l] * function[l][1]
                                         * others(points, q, l, l);
                            }

                            values(q, 0) = value;
                        }
                    },
                    load);
            }
            else {
                // The values of u, with the constant of the penalty scaled
                // by the conductivity along the normal
                const NitscheCondition<d> condition(
                    system.space, system.quadrature, {k, side}, flux, theta,
                    chi * conductivity[k][k]);

                assemble(condition, system.space, system.matrix);
                assemble(
                    condition, system.space,
                    [&function](const Eigen::MatrixXd& points,
                                Eigen::MatrixXd& values) {
                        // Loop over the points q of the face
                        for (Eigen::Index q = 0; q < points.cols(); ++q) {
                            double value = 1.0;

                            // Loop over the directions l of the factors
                            for (int l = 0; l < d; ++l) {
                                value *= function[l][0]
                                         + function[l][1] * points(l, q);
                            }

                            values(q, 0) = value;
                        }
                    },
                    load);
            }
        }
    }

    system.matrix.finalize();
    load.finalize();

    LinearSolver solver(system.matrix);
    solver.solve(load, solution);

    return system.error(solution, function, 1.0);
}

/// @brief Largest of those errors over the methods: symmetric,
///        skew-symmetric with and without a penalty, and incomplete
template<int d>
double largest_nitsche_error(const CartesianPartition<d>& elements,
                             const Product<d>& function,
                             const Conductivity& conductivity,
                             bool flux_on_upper_faces)
{
    const std::array<std::array<double, 2>, 4> methods{
        {{1.0, 2.0}, {-1.0, 2.0}, {-1.0, 0.0}, {0.0, 2.0}}};

    double largest = 0.0;

    // Loop over the methods, each a factor and a constant
    for (const std::array<double, 2>& method : methods) {
        largest =
            std::max(largest, nitsche_error<d>(elements, function, conductivity,
                                               method[0], method[1],
                                               flux_on_upper_faces));
    }

    return largest;
}

/// @brief Whether a solve throws on every rank, with a reason in its
///        message. A solve that threw on some ranks only would leave the
///        others waiting in the next collective call, so the exception is
///        caught on each and the outcomes reduced
bool throws_on_every_rank(LinearSolver& solver,
                          const Vector& right_hand_side,
                          Vector& solution,
                          const std::string& reason)
{
    bool threw = false;

    try {
        solver.solve(right_hand_side, solution);
    } catch (const std::runtime_error& error) {
        threw = std::string(error.what()).find(reason) != std::string::npos;
    }

    return on_every_rank(threw);
}

/// @brief The last rank zeroes its rows, diagonal included, so that a
///        factorization meets a zero pivot there
void zero_rows_of_last_rank(const Matrix& matrix)
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const bool is_last = rank == num_ranks() - 1;

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    std::vector<PetscInt> zeroed;

    for (PetscInt row = first_row; is_last && row < last_row; ++row) {
        zeroed.push_back(row);
    }

    check(MatZeroRows(matrix.mat(), std::ssize(zeroed), zeroed.data(), 0.0,
                      nullptr, nullptr));
}

/// @brief Sets options of PETSc, given as pairs of a name and a value
void set_options(const std::vector<std::array<std::string, 2>>& options)
{
    for (const std::array<std::string, 2>& option : options) {
        check(PetscOptionsSetValue(nullptr, option[0].c_str(),
                                   option[1].c_str()));
    }
}

/// @brief Clears options of PETSc, so that no later test reads them
void clear_options(const std::vector<std::array<std::string, 2>>& options)
{
    for (const std::array<std::string, 2>& option : options) {
        check(PetscOptionsClearValue(nullptr, option[0].c_str()));
    }
}

} // namespace

TEST_CASE("The mass system of a function of the space gives its coefficients",
          "[linear_solver]")
{
    const int size = num_ranks();

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(projection_error<2>(elements, {{{1.0, 2.0}, {3.0, -1.0}}})
                <= tolerance);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(projection_error<3>(elements,
                                    {{{1.0, 2.0}, {3.0, -1.0}, {0.5, 1.0}}})
                <= tolerance);
    }
}

TEST_CASE("A reaction-diffusion problem with the flux given on every face "
          "gives the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(neumann_error<2>(elements, {{{1.0, 2.0}, {3.0, -1.0}}})
                <= tolerance);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(
            neumann_error<3>(elements, {{{1.0, 2.0}, {3.0, -1.0}, {0.5, 1.0}}})
            <= tolerance);
    }
}

TEST_CASE("A reaction-diffusion problem in one direction, with the flux "
          "given at both ends, gives the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (size > 5) {
        SKIP("Written for at most 5 ranks");
    }

    // The faces are the two ends of 5 elements: from 3 ranks on, some rank
    // touches neither
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

    REQUIRE(neumann_error<1>(elements, {{{1.0, 2.0}}}) <= tolerance);
}

TEST_CASE("A reaction-diffusion problem with a Robin condition on every "
          "face gives the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(robin_error<2>(elements, {{{1.0, 2.0}, {3.0, -1.0}}})
                <= tolerance);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(
            robin_error<3>(elements, {{{1.0, 2.0}, {3.0, -1.0}, {0.5, 1.0}}})
            <= tolerance);
    }
}

TEST_CASE("A reaction-diffusion problem in one direction, with a Robin "
          "condition at both ends, gives the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (size > 5) {
        SKIP("Written for at most 5 ranks");
    }

    // The faces are the two ends of 5 elements: from 3 ranks on, some rank
    // touches neither
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

    REQUIRE(robin_error<1>(elements, {{{1.0, 2.0}}}) <= tolerance);
}

TEST_CASE("A diffusion problem with its values imposed by Nitsche's method "
          "on every face gives the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The symmetric, the skew-symmetric, the penalty-free and the incomplete
    // method, for the Laplacian and for a full conductivity tensor, whose
    // flux through a face has derivatives along the face
    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const Product<2> function{{{1.0, 0.5}, {2.0, -1.0}}};

        REQUIRE(largest_nitsche_error<2>(elements, function, identity, false)
                <= tolerance);
        REQUIRE(largest_nitsche_error<2>(elements, function, full_tensor, false)
                <= tolerance);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const Product<3> function{{{1.0, 0.5}, {2.0, -1.0}, {-0.5, 3.0}}};

        REQUIRE(largest_nitsche_error<3>(elements, function, identity, false)
                <= tolerance);
        REQUIRE(largest_nitsche_error<3>(elements, function, full_tensor, false)
                <= tolerance);
    }
}

TEST_CASE("The Laplace problem in one direction, with its values imposed by "
          "Nitsche's method at both ends, gives the coefficients of its "
          "solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (size > 5) {
        SKIP("Written for at most 5 ranks");
    }

    // The ends of 5 elements: from 3 ranks on, some rank touches neither
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

    REQUIRE(largest_nitsche_error<1>(elements, {{{1.0, 0.5}}}, identity, false)
            <= tolerance);
}

TEST_CASE("A diffusion problem with its values imposed by Nitsche's method "
          "on the lower faces, and its flux given on the upper ones, gives "
          "the coefficients of its solution",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const Product<2> function{{{1.0, 0.5}, {2.0, -1.0}}};

        REQUIRE(largest_nitsche_error<2>(elements, function, identity, true)
                <= tolerance);
        REQUIRE(largest_nitsche_error<2>(elements, function, full_tensor, true)
                <= tolerance);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const Product<3> function{{{1.0, 0.5}, {2.0, -1.0}, {-0.5, 3.0}}};

        REQUIRE(largest_nitsche_error<3>(elements, function, identity, true)
                <= tolerance);
        REQUIRE(largest_nitsche_error<3>(elements, function, full_tensor, true)
                <= tolerance);
    }
}

TEST_CASE("With no options, the systems are solved by a direct method",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const Product<3> function{{{1.0, 2.0}, {3.0, -1.0}, {0.5, 1.0}}};

    System<3> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    system.load(function, load);

    LinearSolver solver(system.matrix);
    solver.solve(load, solution);

    // The method, the preconditioner and the package that PETSc used
    KSPType method = nullptr;
    PCType preconditioner = nullptr;
    MatSolverType package = nullptr;
    PC pc = nullptr;
    PetscInt num_iterations = 0;
    PetscBool has_mumps = PETSC_FALSE;
    check(KSPGetType(solver.ksp(), &method));
    check(KSPGetPC(solver.ksp(), &pc));
    check(PCGetType(pc, &preconditioner));
    check(PCFactorGetMatSolverType(pc, &package));
    check(KSPGetIterationNumber(solver.ksp(), &num_iterations));
    check(PetscHasExternalPackage("mumps", &has_mumps));

    // The residual b - A x, computed apart from the solver
    Vec residual = nullptr;
    PetscReal residual_norm = 0.0;
    PetscReal load_norm = 0.0;
    check(VecDuplicate(load.vec(), &residual));
    check(MatMult(system.matrix.mat(), solution.vec(), residual));
    check(VecAYPX(residual, -1.0, load.vec()));
    check(VecNorm(residual, NORM_INFINITY, &residual_norm));
    check(VecNorm(load.vec(), NORM_INFINITY, &load_norm));
    check(VecDestroy(&residual));

    REQUIRE(std::string(method) == KSPPREONLY);
    REQUIRE(std::string(preconditioner) == PCLU);
    REQUIRE(
        (has_mumps == PETSC_FALSE || std::string(package) == MATSOLVERMUMPS));
    REQUIRE(num_iterations == 1);
    REQUIRE(load_norm > 0.0);
    REQUIRE(residual_norm <= 1e-13 * load_norm);
}

TEST_CASE("MUMPS is left three times the workspace that it estimates, unless "
          "its option says how much",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    PetscBool has_mumps = PETSC_FALSE;
    check(PetscHasExternalPackage("mumps", &has_mumps));

    if (has_mumps == PETSC_FALSE) {
        SKIP("PETSc has no MUMPS");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const Product<2> function{{{1.0, 2.0}, {3.0, -1.0}}};

    System<2> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    system.load(function, load);

    // ICNTL(14) of MUMPS: the room that it adds to the workspace that it
    // estimates, in hundredths of it, read once the matrix is factorized
    PC pc = nullptr;
    Mat factor = nullptr;
    PetscInt workspace = 0;

    SECTION("Without options")
    {
        LinearSolver solver(system.matrix);
        solver.solve(load, solution);

        check(KSPGetPC(solver.ksp(), &pc));
        check(PCFactorGetMatrix(pc, &factor));
        check(MatMumpsGetIcntl(factor, 14, &workspace));

        REQUIRE(on_every_rank(workspace == 200));
        REQUIRE(system.error(solution, function, 1.0) <= tolerance);
    }

    SECTION("With the option of MUMPS")
    {
        // MUMPS reads its options when the matrix is factorized, in the
        // first solve
        const std::vector<std::array<std::string, 2>> options{
            {"-mat_mumps_icntl_14", "50"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        solver.solve(load, solution);
        clear_options(options);

        check(KSPGetPC(solver.ksp(), &pc));
        check(PCFactorGetMatrix(pc, &factor));
        check(MatMumpsGetIcntl(factor, 14, &workspace));

        REQUIRE(on_every_rank(workspace == 50));
        REQUIRE(system.error(solution, function, 1.0) <= tolerance);
    }
}

TEST_CASE("A solver serves every right-hand side, and the new values of a "
          "matrix assembled again",
          "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const Product<3> first{{{1.0, 2.0}, {3.0, -1.0}, {0.5, 1.0}}};
    const Product<3> second{{{-2.0, 0.5}, {1.0, 1.0}, {4.0, -3.0}}};

    System<3> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector first_load(system.space.index_map());
    Vector second_load = first_load.duplicate();
    Vector solution = first_load.duplicate();

    system.load(first, first_load);
    system.load(second, second_load);

    LinearSolver solver(system.matrix);

    solver.solve(first_load, solution);

    REQUIRE(system.error(solution, first, 1.0) <= tolerance);

    // The solver leaves the ghosts to the caller: the local values are
    // still those of a new vector, until they are updated
    const std::span<const double> local = solution.local_values();

    REQUIRE(on_every_rank(
        std::ranges::all_of(local, [](double value) { return value == 0.0; })));

    solution.update_ghosts();

    REQUIRE(on_every_rank(std::ranges::none_of(
        local, [](double value) { return value == 0.0; })));

    // The same solver serves the second right-hand side
    solver.solve(second_load, solution);

    REQUIRE(system.error(solution, second, 1.0) <= tolerance);

    // The mass matrix added once more, by rows written straight into the
    // storage of PETSc: the solver must notice it, and halve the solution
    system.add_mass();
    system.matrix.finalize();

    solver.solve(first_load, solution);

    REQUIRE(system.error(solution, first, 0.5) <= tolerance);
}

TEST_CASE("The options of PETSc choose another method", "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const Product<2> function{{{1.0, 2.0}, {3.0, -1.0}}};

    System<2> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    system.load(function, load);

    SECTION("A method and a preconditioner")
    {
        // Conjugate gradients with the diagonal, which does not change with
        // the number of ranks, to a tight tolerance
        const std::vector<std::array<std::string, 2>> options{
            {"-ksp_type", "cg"},
            {"-pc_type", "jacobi"},
            {"-ksp_rtol", "1e-13"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        clear_options(options);

        solver.solve(load, solution);

        KSPType method = nullptr;
        PCType preconditioner = nullptr;
        PC pc = nullptr;
        PetscInt num_iterations = 0;
        check(KSPGetType(solver.ksp(), &method));
        check(KSPGetPC(solver.ksp(), &pc));
        check(PCGetType(pc, &preconditioner));
        check(KSPGetIterationNumber(solver.ksp(), &num_iterations));

        REQUIRE(std::string(method) == KSPCG);
        REQUIRE(std::string(preconditioner) == PCJACOBI);
        REQUIRE(num_iterations > 1);
        REQUIRE(system.error(solution, function, 1.0) <= 1e-9);

        // The values of the solution on entry are ignored: from the
        // converged solution the iteration takes as many steps again
        PetscInt num_iterations_again = 0;

        solver.solve(load, solution);
        check(KSPGetIterationNumber(solver.ksp(), &num_iterations_again));

        REQUIRE(num_iterations_again == num_iterations);
    }

    SECTION("An option of the factorization reaches the direct method")
    {
        // Neither a method nor a preconditioner is named, so the direct
        // solve is set, and it must be set before the options are read
        const std::vector<std::array<std::string, 2>> options{
            {"-pc_factor_zeropivot", "1e-30"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        clear_options(options);

        KSPType method = nullptr;
        PCType preconditioner = nullptr;
        PC pc = nullptr;
        PetscReal pivot = 0.0;
        check(KSPGetType(solver.ksp(), &method));
        check(KSPGetPC(solver.ksp(), &pc));
        check(PCGetType(pc, &preconditioner));
        check(PCFactorGetZeroPivot(pc, &pivot));

        REQUIRE(std::string(method) == KSPPREONLY);
        REQUIRE(std::string(preconditioner) == PCLU);
        REQUIRE(pivot == 1e-30);
    }

    SECTION("A method alone leaves the preconditioner to PETSc")
    {
        const std::vector<std::array<std::string, 2>> options{
            {"-ksp_type", "cg"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        clear_options(options);

        KSPType method = nullptr;
        PCType preconditioner = nullptr;
        PC pc = nullptr;
        check(KSPGetType(solver.ksp(), &method));
        check(KSPGetPC(solver.ksp(), &pc));
        check(PCGetType(pc, &preconditioner));

        REQUIRE(std::string(method) == KSPCG);
        REQUIRE(preconditioner != nullptr);
        REQUIRE(std::string(preconditioner) != PCLU);
    }

    SECTION("A preconditioner alone leaves the method to PETSc")
    {
        const std::vector<std::array<std::string, 2>> options{
            {"-pc_type", "jacobi"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        clear_options(options);

        KSPType method = nullptr;
        check(KSPGetType(solver.ksp(), &method));

        REQUIRE(method != nullptr);
        REQUIRE(std::string(method) != KSPPREONLY);
    }
}

TEST_CASE("A solve that fails throws on every rank", "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const Product<2> function{{{1.0, 2.0}, {3.0, -1.0}}};

    System<2> system(elements);

    system.add_mass();
    system.matrix.finalize();

    Vector load(system.space.index_map());
    Vector solution = load.duplicate();

    system.load(function, load);

    SECTION("An iteration that stops before it converges")
    {
        const std::vector<std::array<std::string, 2>> options{
            {"-ksp_type", "cg"}, {"-pc_type", "jacobi"}, {"-ksp_max_it", "1"}};

        set_options(options);
        LinearSolver solver(system.matrix);
        clear_options(options);

        REQUIRE(throws_on_every_rank(solver, load, solution, "DIVERGED_ITS"));
    }

    SECTION("A factorization that fails on one rank only")
    {
        zero_rows_of_last_rank(system.matrix);

        // Each rank factorizes its own block, at the first solve, when
        // PETSc reads the options of the blocks
        const std::vector<std::array<std::string, 2>> options{
            {"-ksp_type", "preonly"},
            {"-pc_type", "bjacobi"},
            {"-sub_pc_type", "lu"}};

        set_options(options);
        LinearSolver solver(system.matrix);

        const bool threw =
            throws_on_every_rank(solver, load, solution, "DIVERGED_PC_FAILED");

        clear_options(options);

        REQUIRE(threw);
    }

    SECTION("The direct method on a matrix with rows of zeros")
    {
        zero_rows_of_last_rank(system.matrix);

        LinearSolver solver(system.matrix);

        REQUIRE(
            throws_on_every_rank(solver, load, solution, "DIVERGED_PC_FAILED"));
    }
}

TEST_CASE("A matrix that is not square has no solver", "[linear_solver]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degree 3 by degree 2 in direction 0, on the same 5 x 3 elements
    const std::array<KnotVector, 2> column_knots = knot_vectors_in<2>();
    const std::array<KnotVector, 2> row_knots{
        KnotVector(
            3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0}),
        column_knots[1]};

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> rows(row_knots, elements);
    const FunctionSpace<2> columns(column_knots, elements);
    const Matrix matrix(rows, columns);

    // The sizes are the same on every rank, so all of them throw alike
    REQUIRE_THROWS_AS(LinearSolver(matrix), std::invalid_argument);
}

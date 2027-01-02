/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/conditions/flux.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/conditions/skeleton_nitsche_condition.hpp>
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
#include <limits>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>
#include <unsupported/Eigen/KroneckerProduct>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::Face;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::NitscheCondition;
using iguanax::Quadrature;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonLinearForm;
using iguanax::SkeletonLinearTerm;
using iguanax::SkeletonNitscheCondition;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-12;

/// @brief The two sides of a face: the element before it and the one after
constexpr std::array<Side, 2> sides{Side::lower, Side::upper};

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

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

/// @brief Knot vectors of degrees 2, 3 and 1 on 4, 3 and 2 elements of
///        unequal lengths. The first is smooth at a knot, only continuous
///        at another and discontinuous at a third, and the second smooth at
///        a knot and discontinuous at the other
std::array<KnotVector, 3> test_knots()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, {2, 1, 3}).knot_vector(),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, {1, 4}).knot_vector(),
            basis_over(1, {0.0, 0.5, 1.5}, {1}).knot_vector()};
}

/// @brief The first d of three knot vectors
template<int d>
std::array<KnotVector, d> first_of(const std::array<KnotVector, 3>& three)
{
    if constexpr (d == 1) {
        return {three[0]};
    }
    else if constexpr (d == 2) {
        return {three[0], three[1]};
    }
    else {
        return three;
    }
}

/// @brief Rule of the tests, with 3, 4 and 2 points in the three directions
template<int d> Quadrature<d> quadrature_of()
{
    if constexpr (d == 1) {
        return Quadrature<1>({GaussLegendre(3)});
    }
    else if constexpr (d == 2) {
        return Quadrature<2>({GaussLegendre(3), GaussLegendre(4)});
    }
    else {
        return Quadrature<3>(
            {GaussLegendre(3), GaussLegendre(4), GaussLegendre(2)});
    }
}

/// @brief Space of some knot vectors that the calling rank holds whole, for
///        itself alone: a condition is rank-local
template<int d>
FunctionSpace<d> space_of(const std::array<KnotVector, d>& knots)
{
    typename CartesianPartition<d>::MultiIndex num_elements;
    typename CartesianPartition<d>::MultiIndex num_ranks;

    for (int k = 0; k < d; ++k) {
        num_elements[k] = knots[k].num_elements();
        num_ranks[k] = 1;
    }

    return FunctionSpace<d>(
        knots, CartesianPartition<d>(MPI_COMM_SELF, num_elements, num_ranks));
}

/// @brief Flux of the Laplacian: the gradient
template<int d> Flux<d> gradient()
{
    Flux<d> flux;

    for (int k = 0; k < d; ++k) {
        FluxTerm<d> term{{}, 1.0};

        term.orders[k] = 1;
        flux[k] = {term};
    }

    return flux;
}

/// @brief Flux of a full tensor: component k has the derivative along every
///        direction l, each with a constant of its own. The last component
///        has one term more than the others, a second derivative along
///        direction 0, so that the faces normal to the last direction have
///        more terms than those normal to the first
template<int d> Flux<d> tensor_flux()
{
    Flux<d> flux;

    // Loop over the components k of the flux
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the derivatives
        for (int l = 0; l < d; ++l) {
            FluxTerm<d> term{{}, k == l ? 2.0 + k : 0.3 + 0.2 * k - 0.1 * l};

            term.orders[l] = 1;
            flux[k].push_back(term);
        }
    }

    FluxTerm<d> second{{}, 0.15};

    second.orders[0] = 2;
    flux[d - 1].push_back(second);

    return flux;
}

/// @brief Pairs of weights of the element before a face and of the one
///        after it: one and zero both ways, fractions, a weight above one,
///        a small one, and a tiny one against one both ways, whose share is
///        tiny but not zero
constexpr std::array<std::array<double, 2>, 8> weight_pairs{{{1.0, 0.0},
                                                             {0.0, 1.0},
                                                             {0.75, 0.25},
                                                             {0.2, 1.0},
                                                             {2.0, 0.5},
                                                             {1e-3, 0.4},
                                                             {1e-9, 1.0},
                                                             {1.0, 1e-9}}};

/// @brief Values to impose at some points: a smooth function of their
///        coordinates
void imposed_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    values.resize(points.cols(), 1);

    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double sum = 0.0;

        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            sum += static_cast<double>(k + 1) * points(k, q);
        }

        values(q, 0) = 0.5 + std::cos(sum);
    }
}

/// @brief Length of an element of a direction
double length_of(const KnotVector& knots, int element)
{
    const std::size_t span =
        static_cast<std::size_t>(knots.element_span(element));

    return knots.knots()[span + 1] - knots.knots()[span];
}

/// @brief Number of elements of a box
template<int d> int num_in(const typename CartesianPartition<d>::Box& box)
{
    int count = 1;

    for (int l = 0; l < d; ++l) {
        count *= box.end[l] - box.begin[l];
    }

    return count;
}

/// @brief Index in each direction of the n-th element of a box, with
///        direction 0 fastest
template<int d>
std::array<int, d> element_of(const typename CartesianPartition<d>::Box& box,
                              int n)
{
    std::array<int, d> element;
    int rest = n;

    for (int l = 0; l < d; ++l) {
        const int count = box.end[l] - box.begin[l];

        element[l] = box.begin[l] + rest % count;
        rest /= count;
    }

    return element;
}

/// @brief Place of an element in its grid, with direction 0 fastest: the
///        same on whichever rank holds the element
template<int d>
std::size_t natural_index(const std::array<KnotVector, d>& knots,
                          const std::array<int, d>& element)
{
    std::size_t index = 0;
    std::size_t stride = 1;

    for (int l = 0; l < d; ++l) {
        index += stride * static_cast<std::size_t>(element[l]);
        stride *= static_cast<std::size_t>(knots[l].num_elements());
    }

    return index;
}

/// @brief Largest differences, over the faces of the calling rank normal
///        to every direction, between the matrix and the vector of a
///        condition and the terms of its method combined here: each term
///        from a form of its own, by the jump of the weights, the shares of
///        its sides and its constant. Each is relative to the largest entry
///        of its face when that exceeds one. The weights of a face are a
///        pair of the tests, chosen by the place of its element in the
///        grid, from a first pair on. The rule is that of the tests, unless
///        another is given
template<int d>
std::array<double, 2> largest_errors(
    const FunctionSpace<d>& space,
    const std::array<KnotVector, d>& knots,
    const Flux<d>& flux,
    double theta,
    double chi,
    std::size_t first_pair,
    const Quadrature<d>& quadrature = quadrature_of<d>())
{
    const SkeletonNitscheCondition<d> condition(space, quadrature, flux, theta,
                                                chi);

    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    Eigen::MatrixXd matrix;
    Eigen::VectorXd vector;
    std::array<Eigen::MatrixXd, 3> tables;
    std::array<Eigen::VectorXd, 2> vectors;
    Eigen::MatrixXd selected;
    Eigen::MatrixXd piece;
    Eigen::VectorXd vector_piece;

    std::array<double, 2> errors{0.0, 0.0};

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::vector<FluxTerm<d>>& normal_flux = flux[k];
        const typename CartesianPartition<d>::Box box =
            space.elements().owned_box_before(k);

        // One form per kind of term, with constants of one: the flux of the
        // trial function by the test function, the two functions, the flux
        // of the test function, and the test function, each from every side
        std::vector<SkeletonBilinearTerm<d>> flux_terms;
        std::vector<SkeletonBilinearTerm<d>> trace_terms;
        std::vector<SkeletonLinearTerm<d>> flux_tests;
        std::vector<SkeletonLinearTerm<d>> trace_tests;

        for (const FluxTerm<d>& term : normal_flux) {
            for (const Side test_side : sides) {
                flux_tests.push_back({test_side, term.orders});

                for (const Side trial_side : sides) {
                    flux_terms.push_back(
                        {test_side, {}, trial_side, term.orders, 1.0});
                }
            }
        }

        for (const Side test_side : sides) {
            trace_tests.push_back({test_side, {}});

            for (const Side trial_side : sides) {
                trace_terms.push_back({test_side, {}, trial_side, {}, 1.0});
            }
        }

        const SkeletonBilinearForm<d> flux_form(space, space, quadrature, k,
                                                flux_terms);
        const SkeletonBilinearForm<d> trace_form(space, space, quadrature, k,
                                                 trace_terms);
        const SkeletonLinearForm<d> flux_vectors(space, quadrature, k,
                                                 flux_tests);
        const SkeletonLinearForm<d> trace_vectors(space, quadrature, k,
                                                  trace_tests);

        const int num_active = knots[k].num_active();
        const double beta = chi * num_active * num_active;

        // Loop over the faces n of the rank normal to direction k
        for (int n = 0; n < num_in<d>(box); ++n) {
            const std::array<int, d> element = element_of<d>(box, n);
            const std::size_t pair = first_pair
                                     + natural_index<d>(knots, element)
                                     + static_cast<std::size_t>(k);
            const std::array<double, 2>& weights =
                weight_pairs[pair % weight_pairs.size()];

            // The jump, the shares of the two sides, and the inverse of the
            // length of the penalty: the mean of the inverses of the
            // lengths of the two elements
            const double jump = weights[0] - weights[1];
            const double share = weights[0] / (weights[0] + weights[1]);
            const std::array<double, 2> shares{share, 1.0 - share};
            const double inverse_length =
                shares[0] / length_of(knots[k], element[k])
                + shares[1] / length_of(knots[k], element[k] + 1);

            condition.points_on(k, element, points);
            imposed_at(points, values);
            condition.matrix_on(k, element, weights[0], weights[1], workspace,
                                matrix);
            condition.vector_on(k, element, weights[0], weights[1], values,
                                workspace, vector);

            // E, term by term: the terms of a term of the flux follow one
            // another, the pairs of sides with that of the trial function
            // fastest
            Eigen::MatrixXd consistency =
                Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());

            // Loop over the terms t of the form of the fluxes
            for (int t = 0; t < flux_form.num_terms(); ++t) {
                const double constant =
                    normal_flux[static_cast<std::size_t>(t / 4)].constant;

                selected.setZero(points.cols(), flux_form.num_terms());
                selected.col(t).setOnes();
                flux_form.matrix_on(element, selected, tables, piece);

                consistency -= jump * constant
                               * shares[static_cast<std::size_t>(t % 4) / 2]
                               * shares[static_cast<std::size_t>(t % 2)]
                               * piece;
            }

            Eigen::MatrixXd expected =
                consistency + theta * consistency.transpose();

            // J: the pairs of sides of the two functions
            for (int t = 0; t < 4; ++t) {
                selected.setZero(points.cols(), 4);
                selected.col(t).setOnes();
                trace_form.matrix_on(element, selected, tables, piece);

                expected += beta * std::abs(jump) * inverse_length
                            * shares[static_cast<std::size_t>(t) / 2]
                            * shares[static_cast<std::size_t>(t % 2)] * piece;
            }

            // The vector: the two sides of the flux of the test function
            // for each term of the flux, and of the test function
            Eigen::VectorXd expected_vector =
                Eigen::VectorXd::Zero(vector.size());

            // Loop over the terms t of the form of the fluxes
            for (int t = 0; t < flux_vectors.num_terms(); ++t) {
                const double constant =
                    normal_flux[static_cast<std::size_t>(t / 2)].constant;

                selected.setZero(points.cols(), flux_vectors.num_terms());
                selected.col(t) = values.col(0);
                flux_vectors.vector_on(element, selected, vectors,
                                       vector_piece);

                expected_vector -= theta * jump * constant
                                   * shares[static_cast<std::size_t>(t % 2)]
                                   * vector_piece;
            }

            for (int t = 0; t < 2; ++t) {
                selected.setZero(points.cols(), 2);
                selected.col(t) = values.col(0);
                trace_vectors.vector_on(element, selected, vectors,
                                        vector_piece);

                expected_vector += beta * std::abs(jump) * inverse_length
                                   * shares[static_cast<std::size_t>(t)]
                                   * vector_piece;
            }

            const bool sized = matrix.rows() == expected.rows()
                               && matrix.cols() == expected.cols()
                               && vector.size() == expected_vector.size();

            if (!sized) {
                return {std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()};
            }

            errors[0] = std::max(
                errors[0], (matrix - expected).cwiseAbs().maxCoeff()
                               / std::max(1.0, expected.cwiseAbs().maxCoeff()));
            errors[1] = std::max(
                errors[1],
                (vector - expected_vector).cwiseAbs().maxCoeff()
                    / std::max(1.0, expected_vector.cwiseAbs().maxCoeff()));
        }
    }

    return errors;
}

/// @brief Knot vectors of the condition between two elements and of the
///        fitted one on the full element alone: along direction k, degree 2
///        on two elements that a discontinuity separates, of which the
///        functions of the full one are those of that element by itself.
///        Along the other directions, the knot vectors of the tests
template<int d>
std::array<std::array<KnotVector, d>, 2> knots_of_both(int k, Side full_side)
{
    std::array<KnotVector, d> two = first_of<d>(test_knots());
    std::array<KnotVector, d> one = two;

    two[k] = basis_over(2, {0.0, 1.0, 2.5}, {3}).knot_vector();
    one[k] = full_side == Side::lower
                 ? basis_over(2, {0.0, 1.0}, {}).knot_vector()
                 : basis_over(2, {1.0, 2.5}, {}).knot_vector();

    return {two, one};
}

/// @brief Largest differences between the condition on the faces between
///        two elements separated by a discontinuity along direction k, with
///        the weight one on one of them and zero on the other, and the
///        fitted condition on the face of the full element alone: of the
///        matrix and of the vector, relative to the largest entry, and
///        whether every entry of a function of the empty element is exactly
///        zero
template<int d>
std::array<double, 3> differences_to_fitted(
    int k, Side full_side, const Flux<d>& flux, double theta, double chi)
{
    const std::array<std::array<KnotVector, d>, 2> knots =
        knots_of_both<d>(k, full_side);
    const FunctionSpace<d> space = space_of<d>(knots[0]);
    const FunctionSpace<d> full_space = space_of<d>(knots[1]);
    const Quadrature<d> quadrature = quadrature_of<d>();

    // The face of the full element: its upper one when it lies before the
    // face between the two, its lower one when it lies after
    const Face face{k, full_side == Side::lower ? Side::upper : Side::lower};
    const SkeletonNitscheCondition<d> condition(space, quadrature, flux, theta,
                                                chi);
    const NitscheCondition<d> fitted(full_space, quadrature, face, flux, theta,
                                     chi);
    const double weight_before = full_side == Side::lower ? 1.0 : 0.0;
    const double weight_after = 1.0 - weight_before;

    // Functions of an element in each direction, and those of the face
    // between the two elements: along k, the three of each element
    std::array<Eigen::Index, d> num_active;
    std::array<Eigen::Index, d> num_on_face;
    Eigen::Index num_fitted = 1;

    for (int l = 0; l < d; ++l) {
        num_active[l] = knots[1][l].num_active();
        num_on_face[l] = l == k ? 2 * num_active[l] : num_active[l];
        num_fitted *= num_active[l];
    }

    // Place among the functions of the face of each function of the full
    // element, both with direction 0 fastest
    std::vector<Eigen::Index> place(static_cast<std::size_t>(num_fitted));

    // Loop over the functions r of the full element
    for (Eigen::Index r = 0; r < num_fitted; ++r) {
        Eigen::Index rest = r;
        Eigen::Index stride = 1;
        Eigen::Index on_face = 0;

        for (int l = 0; l < d; ++l) {
            Eigen::Index r_l = rest % num_active[l];

            rest /= num_active[l];

            // The functions of the element after follow those of the
            // element before along k
            if (l == k && full_side == Side::upper) {
                r_l += num_active[l];
            }

            on_face += stride * r_l;
            stride *= num_on_face[l];
        }

        place[static_cast<std::size_t>(r)] = on_face;
    }

    typename SkeletonNitscheCondition<d>::Workspace workspace;
    typename NitscheCondition<d>::Workspace fitted_workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd fitted_points;
    Eigen::MatrixXd values;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd fitted_matrix;
    Eigen::VectorXd vector;
    Eigen::VectorXd fitted_vector;

    std::array<double, 3> differences{0.0, 0.0, 1.0};

    const typename CartesianPartition<d>::Box box =
        space.elements().owned_box_before(k);

    // Loop over the faces n between the two elements
    for (int n = 0; n < num_in<d>(box); ++n) {
        const std::array<int, d> element = element_of<d>(box, n);

        condition.points_on(k, element, points);
        fitted.points_on(element, fitted_points);
        imposed_at(points, values);

        condition.matrix_on(k, element, weight_before, weight_after, workspace,
                            matrix);
        condition.vector_on(k, element, weight_before, weight_after, values,
                            workspace, vector);
        fitted.matrix_on(element, fitted_workspace, fitted_matrix);
        fitted.vector_on(element, values, fitted_workspace, fitted_vector);

        // The same points, and the functions of both elements on the face
        if (points != fitted_points || fitted_matrix.rows() != num_fitted
            || matrix.rows() != 2 * num_fitted || vector.size() != matrix.rows()
            || matrix.cols() != matrix.rows()) {
            return {std::numeric_limits<double>::infinity(),
                    std::numeric_limits<double>::infinity(), 0.0};
        }

        // What the functions of the full element have, against the fitted
        // condition, and the largest entry left for those of the empty one
        Eigen::MatrixXd rest = matrix;
        Eigen::VectorXd vector_rest = vector;
        double matrix_difference = 0.0;
        double vector_difference = 0.0;

        // Loop over the functions r of the full element
        for (Eigen::Index r = 0; r < num_fitted; ++r) {
            const Eigen::Index row = place[static_cast<std::size_t>(r)];

            vector_difference = std::max(
                vector_difference, std::abs(vector(row) - fitted_vector(r)));
            vector_rest(row) = 0.0;

            // Loop over the functions c of the full element
            for (Eigen::Index c = 0; c < num_fitted; ++c) {
                const Eigen::Index column = place[static_cast<std::size_t>(c)];

                matrix_difference = std::max(
                    matrix_difference,
                    std::abs(matrix(row, column) - fitted_matrix(r, c)));
                rest(row, column) = 0.0;
            }
        }

        differences[0] =
            std::max(differences[0],
                     matrix_difference
                         / std::max(1.0, fitted_matrix.cwiseAbs().maxCoeff()));
        differences[1] =
            std::max(differences[1],
                     vector_difference
                         / std::max(1.0, fitted_vector.cwiseAbs().maxCoeff()));

        if (rest.cwiseAbs().maxCoeff() != 0.0
            || vector_rest.cwiseAbs().maxCoeff() != 0.0) {
            differences[2] = 0.0;
        }
    }

    return differences;
}

/// @brief Round-off allowed in what a condition leaves on a polynomial of
///        the space shifted beyond its elements, relative to the largest
///        entry: the functions are large there, and cancel in the polynomial
constexpr double cancellation_tolerance = 1e-8;

/// @brief Closest points of the tests to some points: each moved along every
///        direction by a smooth function of its coordinates, to either side
///        and up to a reach
void moved_from(const Eigen::MatrixXd& points,
                double reach,
                Eigen::MatrixXd& closest)
{
    closest.resize(points.rows(), points.cols());

    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double sum = 0.0;

        // Loop over the directions k, for a sum of the coordinates
        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            sum += static_cast<double>(k + 1) * points(k, q);
        }

        // Loop over the directions k, each moved on its own
        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            closest(k, q) =
                points(k, q)
                + reach
                      * std::sin(2.0 * sum + 0.7 * static_cast<double>(k)
                                 + 0.3);
        }
    }
}

/// @brief Every order of the series of a shift: up to the degree in each
///        direction, with direction 0 fastest
template<int d>
std::vector<std::array<int, d>> orders_of_shift(
    const std::array<KnotVector, d>& knots)
{
    std::vector<std::array<int, d>> orders;
    std::array<int, d> beta{};
    bool more = true;

    // Loop over the orders beta, each the one before it with one more along
    // direction 0
    while (more) {
        orders.push_back(beta);

        int l = 0;

        // Loop over the directions l whose order passes the degree: it
        // starts again, and the next direction takes one more
        while (l < d && ++beta[l] > knots[l].degree()) {
            beta[l] = 0;
            ++l;
        }

        more = l < d;
    }

    return orders;
}

/// @brief Table of the means of the functions of a face shifted to some
///        points, by the definition of the shift: the series of each
///        function about the point of the face, from the element of its
///        side, with every derivative of an order up to the degree in each
///        direction. Of size (num_functions,num_points)
template<int d>
Eigen::MatrixXd shifted_by_series(const std::array<KnotVector, d>& knots,
                                  int k,
                                  const std::array<int, d>& element,
                                  const std::array<double, 2>& shares,
                                  const Eigen::MatrixXd& points,
                                  const Eigen::MatrixXd& closest)
{
    const Eigen::Index num_points = points.cols();
    std::array<Eigen::MatrixXd, 3> factors;

    // Loop over the directions l, each with the series of its functions
    for (int l = 0; l < d; ++l) {
        const BSpline basis(knots[l]);
        const int degree = knots[l].degree();
        const Eigen::Index num_active = knots[l].num_active();
        const Eigen::Index num_new =
            l == k ? knots[l].first_active(element[l] + 1)
                         - knots[l].first_active(element[l])
                   : 0;
        const int num_sides = l == k ? 2 : 1;

        std::vector<Eigen::MatrixXd> derivatives(
            static_cast<std::size_t>(degree) + 1);

        factors[l] = Eigen::MatrixXd::Zero(num_active + num_new, num_points);

        // Loop over the sides: along the normal the element before, whose
        // functions come first, and the one after, whose functions come last
        for (int side = 0; side < num_sides; ++side) {
            const double share = l == k ? shares[side] : 1.0;
            const Eigen::Index first = side == 1 ? num_new : 0;

            // Loop over the points q of the face
            for (Eigen::Index q = 0; q < num_points; ++q) {
                const std::array<double, 1> at{points(l, q)};
                const double distance = closest(l, q) - points(l, q);

                basis.derivatives_on(element[l] + side, at, derivatives);

                // distance^b / b!
                double power = 1.0;

                // Loop over the orders b of the series
                for (int b = 0; b <= degree; ++b) {
                    factors[l].col(q).segment(first, num_active) +=
                        share * power
                        * derivatives[static_cast<std::size_t>(b)].col(0);
                    power *= distance / (b + 1);
                }
            }
        }
    }

    Eigen::MatrixXd table;

    // Loop over the points q: the products of the functions of the directions
    for (Eigen::Index q = 0; q < num_points; ++q) {
        Eigen::MatrixXd column = factors[0].col(q);

        // Loop over the directions l after the first, each slower
        for (int l = 1; l < d; ++l) {
            column = Eigen::kroneckerProduct(factors[l].col(q), column).eval();
        }

        if (q == 0) {
            table.resize(column.rows(), num_points);
        }

        table.col(q) = column;
    }

    return table;
}

/// @brief Weights of the points of the face after an element along a
///        direction: the products of those of the rule on the element along
///        the other directions, in the order of the points
template<int d>
Eigen::VectorXd weights_on(const std::array<KnotVector, d>& knots,
                           const Quadrature<d>& quadrature,
                           int k,
                           const std::array<int, d>& element)
{
    Eigen::VectorXd weights = Eigen::VectorXd::Ones(1);

    // Loop over the directions l along the face, direction 0 fastest
    for (int l = 0; l < d; ++l) {
        if (l == k) {
            continue;
        }

        const GaussLegendre& rule = quadrature.rule(l);
        const double h = length_of(knots[l], element[l]);
        Eigen::VectorXd of_direction(rule.num_points());

        // Loop over the points q of the rule of direction l
        for (int q = 0; q < rule.num_points(); ++q) {
            of_direction[q] = h * rule.weights()[static_cast<std::size_t>(q)];
        }

        weights = Eigen::kroneckerProduct(of_direction, weights).eval();
    }

    return weights;
}

/// @brief Largest differences, over the faces of the calling rank normal
///        to every direction, between the matrix and the vector of a
///        condition with its values at the closest points and the terms of
///        its method combined here, with the shift by its definition: the
///        consistency term and the flux of the test function from forms of
///        their own, the adjoint term from a form with a term per derivative
///        of the series of the trial function, and the penalty from the
///        table of the series. The closest points lie up to a reach from the
///        points of a face. Each difference is relative to the largest entry
///        of its face when that exceeds one
template<int d>
std::array<double, 2> largest_shifted_errors(
    const FunctionSpace<d>& space,
    const std::array<KnotVector, d>& knots,
    const Flux<d>& flux,
    double theta,
    double chi,
    std::size_t first_pair,
    double reach)
{
    const Quadrature<d> quadrature = quadrature_of<d>();
    const SkeletonNitscheCondition<d> condition(space, quadrature, flux, theta,
                                                chi);
    const std::vector<std::array<int, d>> orders = orders_of_shift<d>(knots);
    const int num_orders = static_cast<int>(orders.size());

    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd closest;
    Eigen::MatrixXd values;
    Eigen::MatrixXd matrix;
    Eigen::VectorXd vector;
    std::array<Eigen::MatrixXd, 3> tables;
    std::array<Eigen::VectorXd, 2> vectors;
    Eigen::MatrixXd selected;
    Eigen::MatrixXd piece;
    Eigen::VectorXd vector_piece;

    std::array<double, 2> errors{0.0, 0.0};

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::vector<FluxTerm<d>>& normal_flux = flux[k];
        const typename CartesianPartition<d>::Box box =
            space.elements().owned_box_before(k);

        // Forms with constants of one, from every side: the flux of the
        // trial function by the test function, the flux of the test
        // function by each derivative of the series of the trial function,
        // and the flux of the test function
        std::vector<SkeletonBilinearTerm<d>> flux_terms;
        std::vector<SkeletonBilinearTerm<d>> series_terms;
        std::vector<SkeletonLinearTerm<d>> flux_tests;

        // Loop over the terms of the flux along the normal
        for (const FluxTerm<d>& term : normal_flux) {
            // Loop over the sides of the test function
            for (const Side test_side : sides) {
                flux_tests.push_back({test_side, term.orders});

                // Loop over the sides of the trial function
                for (const Side trial_side : sides) {
                    flux_terms.push_back(
                        {test_side, {}, trial_side, term.orders, 1.0});

                    // Loop over the orders of the series
                    for (const std::array<int, d>& order : orders) {
                        series_terms.push_back(
                            {test_side, term.orders, trial_side, order, 1.0});
                    }
                }
            }
        }

        const SkeletonBilinearForm<d> flux_form(space, space, quadrature, k,
                                                flux_terms);
        const SkeletonBilinearForm<d> series_form(space, space, quadrature, k,
                                                  series_terms);
        const SkeletonLinearForm<d> flux_vectors(space, quadrature, k,
                                                 flux_tests);

        const int num_active = knots[k].num_active();
        const double beta = chi * num_active * num_active;

        // Loop over the faces n of the rank normal to direction k
        for (int n = 0; n < num_in<d>(box); ++n) {
            const std::array<int, d> element = element_of<d>(box, n);
            const std::size_t pair = first_pair
                                     + natural_index<d>(knots, element)
                                     + static_cast<std::size_t>(k);
            const std::array<double, 2>& weights =
                weight_pairs[pair % weight_pairs.size()];

            const double jump = weights[0] - weights[1];
            const double share = weights[0] / (weights[0] + weights[1]);
            const std::array<double, 2> shares{share, 1.0 - share};
            const double inverse_length =
                shares[0] / length_of(knots[k], element[k])
                + shares[1] / length_of(knots[k], element[k] + 1);
            const double penalty = beta * std::abs(jump) * inverse_length;

            // The vector comes first: it must not count on the tables that
            // the matrix of its face leaves in the scratch memory
            condition.points_on(k, element, points);
            moved_from(points, reach, closest);
            imposed_at(closest, values);
            condition.vector_on(k, element, weights[0], weights[1], closest,
                                values, workspace, vector);
            condition.matrix_on(k, element, weights[0], weights[1], closest,
                                workspace, matrix);

            // -j <{{N}}, {{F(M)}}>, which has no shift
            Eigen::MatrixXd expected =
                Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());

            // Loop over the terms t of the form of the fluxes
            for (int t = 0; t < flux_form.num_terms(); ++t) {
                const double constant =
                    normal_flux[static_cast<std::size_t>(t / 4)].constant;

                selected.setZero(points.cols(), flux_form.num_terms());
                selected.col(t).setOnes();
                flux_form.matrix_on(element, selected, tables, piece);

                expected -= jump * constant
                            * shares[static_cast<std::size_t>(t % 4) / 2]
                            * shares[static_cast<std::size_t>(t % 2)] * piece;
            }

            // -theta j <{{F(N)}}, {{S M}}>: the coefficient of the term of
            // an order of the series is the distances to its powers over
            // their factorials, by the shares of the two sides and the
            // constant of the term of the flux
            selected.resize(points.cols(), series_form.num_terms());

            // Loop over the terms t of the form of the series
            for (int t = 0; t < series_form.num_terms(); ++t) {
                const std::array<int, d>& order =
                    orders[static_cast<std::size_t>(t % num_orders)];
                const int sides_of = (t / num_orders) % 4;
                const double constant =
                    normal_flux[static_cast<std::size_t>(t / (4 * num_orders))]
                        .constant;
                const double factor =
                    -theta * jump * constant
                    * shares[static_cast<std::size_t>(sides_of) / 2]
                    * shares[static_cast<std::size_t>(sides_of % 2)];

                // Loop over the points q of the face
                for (Eigen::Index q = 0; q < points.cols(); ++q) {
                    double coefficient = factor;

                    // Loop over the directions l
                    for (int l = 0; l < d; ++l) {
                        const double distance = closest(l, q) - points(l, q);

                        // Loop over the factors b of the factorial of the
                        // order along direction l
                        for (int b = 1; b <= order[l]; ++b) {
                            coefficient *= distance / b;
                        }
                    }

                    selected(q, t) = coefficient;
                }
            }

            series_form.matrix_on(element, selected, tables, piece);
            expected += piece;

            // beta |j| / h <{{S N}}, {{S M}}>
            const Eigen::MatrixXd shifted = shifted_by_series<d>(
                knots, k, element, shares, points, closest);
            const Eigen::VectorXd face_weights =
                weights_on<d>(knots, quadrature, k, element);

            expected += penalty * shifted * face_weights.asDiagonal()
                        * shifted.transpose();

            // The vector: the two sides of the flux of the test function
            // for each term of the flux, and the shifted test function
            Eigen::VectorXd expected_vector =
                penalty * shifted * face_weights.cwiseProduct(values.col(0));

            // Loop over the terms t of the form of the fluxes
            for (int t = 0; t < flux_vectors.num_terms(); ++t) {
                const double constant =
                    normal_flux[static_cast<std::size_t>(t / 2)].constant;

                selected.setZero(points.cols(), flux_vectors.num_terms());
                selected.col(t) = values.col(0);
                flux_vectors.vector_on(element, selected, vectors,
                                       vector_piece);

                expected_vector -= theta * jump * constant
                                   * shares[static_cast<std::size_t>(t % 2)]
                                   * vector_piece;
            }

            const bool sized = matrix.rows() == expected.rows()
                               && matrix.cols() == expected.cols()
                               && vector.size() == expected_vector.size();

            if (!sized) {
                return {std::numeric_limits<double>::infinity(),
                        std::numeric_limits<double>::infinity()};
            }

            errors[0] = std::max(
                errors[0], (matrix - expected).cwiseAbs().maxCoeff()
                               / std::max(1.0, expected.cwiseAbs().maxCoeff()));
            errors[1] = std::max(
                errors[1],
                (vector - expected_vector).cwiseAbs().maxCoeff()
                    / std::max(1.0, expected_vector.cwiseAbs().maxCoeff()));
        }
    }

    return errors;
}

/// @brief Greville abscissa of a function of a degree of at least one: the
///        mean of its interior knots, and its coefficient in the coordinate
double greville(const KnotVector& knots, int function)
{
    const int degree = knots.degree();
    double sum = 0.0;

    for (int j = 1; j <= degree; ++j) {
        sum += knots.knots()[static_cast<std::size_t>(function + j)];
    }

    return sum / degree;
}

} // namespace

TEST_CASE("The matrix and the vector of a face between two elements of other "
          "weights are the terms of the method, each by the jump of the "
          "weights and the shares of its sides",
          "[skeleton_nitsche_condition]")
{
    // The symmetric, the skew-symmetric with and without a penalty, the
    // incomplete and one between them. Each starts the pairs of weights at
    // another one, so that every pair is taken
    const std::array<std::array<double, 2>, 5> methods{
        {{1.0, 3.0}, {-1.0, 0.0}, {-1.0, 2.5}, {0.0, 1.5}, {0.5, 2.0}}};

    SECTION("In one direction")
    {
        const std::array<KnotVector, 1> knots = first_of<1>(test_knots());
        const FunctionSpace<1> space = space_of<1>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors =
                largest_errors<1>(space, knots, tensor_flux<1>(), methods[m][0],
                                  methods[m][1], 3 * m);

            CAPTURE(m, errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("In two directions")
    {
        const std::array<KnotVector, 2> knots = first_of<2>(test_knots());
        const FunctionSpace<2> space = space_of<2>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_errors<2>(
                space, knots, gradient<2>(), methods[m][0], methods[m][1], m);
            const std::array<double, 2> tensor_errors =
                largest_errors<2>(space, knots, tensor_flux<2>(), methods[m][0],
                                  methods[m][1], m + 3);

            CAPTURE(m, errors[0], errors[1], tensor_errors[0],
                    tensor_errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[0] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
        }
    }

    SECTION("In three directions")
    {
        const std::array<KnotVector, 3> knots = test_knots();
        const FunctionSpace<3> space = space_of<3>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_errors<3>(
                space, knots, gradient<3>(), methods[m][0], methods[m][1], m);
            const std::array<double, 2> tensor_errors =
                largest_errors<3>(space, knots, tensor_flux<3>(), methods[m][0],
                                  methods[m][1], m + 3);

            CAPTURE(m, errors[0], errors[1], tensor_errors[0],
                    tensor_errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[0] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
        }
    }

    SECTION("On the faces of each rank of a space cut among the ranks")
    {
        // Elements of three lengths along direction 0, two per rank and one
        // more, with single and double knots of degree 2. A rank other than
        // the first holds elements that do not start the grid, and every
        // rank but the last reads the length of an element of the next one
        int size = 0;
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        const int num_elements = 2 * size + 1;
        std::vector<double> breakpoints{0.0};
        std::vector<int> multiplicities;

        for (int e = 0; e < num_elements; ++e) {
            breakpoints.push_back(breakpoints.back() + 0.5 + 0.25 * (e % 3));
        }

        for (int b = 1; b < num_elements; ++b) {
            multiplicities.push_back(1 + b % 2);
        }

        const std::array<KnotVector, 2> knots{
            basis_over(2, breakpoints, multiplicities).knot_vector(),
            test_knots()[1]};
        const FunctionSpace<2> space(
            knots, CartesianPartition<2>(MPI_COMM_WORLD, {num_elements, 3},
                                         {size, 1}));

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors =
                largest_errors<2>(space, knots, tensor_flux<2>(), methods[m][0],
                                  methods[m][1], m);

            CAPTURE(m, errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }
}

TEST_CASE("The matrix and the vector of a face between two elements with more "
          "points than one product of its tables takes are the terms of the "
          "method",
          "[skeleton_nitsche_condition]")
{
    // Degree 3 in three directions, on two elements along the normal that a
    // discontinuity separates, with 12 points per direction: 128 functions
    // and 144 points on a face. A product of the tables takes fewer points
    // than that at once, so that it needs no allocation, and the face takes
    // two of them
    const int k = GENERATE(0, 1, 2);
    CAPTURE(k);

    std::array<std::vector<double>, 3> breakpoints{
        std::vector<double>{0.0, 1.3}, std::vector<double>{-0.5, 0.25},
        std::vector<double>{2.0, 2.5}};
    breakpoints[k].push_back(breakpoints[k].back() + 0.75);

    std::array<std::vector<int>, 3> multiplicities;
    multiplicities[k] = {4};

    const std::array<KnotVector, 3> knots{
        basis_over(3, breakpoints[0], multiplicities[0]).knot_vector(),
        basis_over(3, breakpoints[1], multiplicities[1]).knot_vector(),
        basis_over(3, breakpoints[2], multiplicities[2]).knot_vector()};
    const FunctionSpace<3> space = space_of<3>(knots);
    const GaussLegendre rule(12);
    const Quadrature<3> quadrature({rule, rule, rule});

    // The premise: one product takes fewer points than a face has
    REQUIRE(
        static_cast<Eigen::Index>(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double))
            / 128
        < 144);

    // The symmetric method, whose three terms each take the two products,
    // with fractions for weights
    const std::array<double, 2> errors =
        largest_errors<3>(space, knots, gradient<3>(), 1.0, 3.0, 2, quadrature);

    CAPTURE(errors[0], errors[1]);
    REQUIRE(on_every_rank(errors[0] <= tolerance));
    REQUIRE(on_every_rank(errors[1] <= tolerance));
}

TEST_CASE("With weights one and zero, the condition between two elements is "
          "the fitted one on the face of the element of weight one",
          "[skeleton_nitsche_condition]")
{
    // The full element before the face, and after it
    const Side full_side = GENERATE(Side::lower, Side::upper);

    CAPTURE(full_side == Side::upper);

    SECTION("In one direction")
    {
        const std::array<double, 3> symmetric =
            differences_to_fitted<1>(0, full_side, gradient<1>(), 1.0, 3.0);
        const std::array<double, 3> penalty_free =
            differences_to_fitted<1>(0, full_side, gradient<1>(), -1.0, 0.0);

        REQUIRE(on_every_rank(symmetric[0] <= tolerance));
        REQUIRE(on_every_rank(symmetric[1] <= tolerance));
        REQUIRE(on_every_rank(symmetric[2] == 1.0));
        REQUIRE(on_every_rank(penalty_free[0] <= tolerance));
        REQUIRE(on_every_rank(penalty_free[1] <= tolerance));
        REQUIRE(on_every_rank(penalty_free[2] == 1.0));
    }

    SECTION("In two directions")
    {
        // Loop over the directions k normal to the faces
        for (int k = 0; k < 2; ++k) {
            const std::array<double, 3> symmetric = differences_to_fitted<2>(
                k, full_side, tensor_flux<2>(), 1.0, 3.0);
            const std::array<double, 3> incomplete =
                differences_to_fitted<2>(k, full_side, gradient<2>(), 0.0, 1.5);

            CAPTURE(k);
            REQUIRE(on_every_rank(symmetric[0] <= tolerance));
            REQUIRE(on_every_rank(symmetric[1] <= tolerance));
            REQUIRE(on_every_rank(symmetric[2] == 1.0));
            REQUIRE(on_every_rank(incomplete[0] <= tolerance));
            REQUIRE(on_every_rank(incomplete[1] <= tolerance));
            REQUIRE(on_every_rank(incomplete[2] == 1.0));
        }
    }

    SECTION("In three directions")
    {
        // Loop over the directions k normal to the faces
        for (int k = 0; k < 3; ++k) {
            const std::array<double, 3> skew = differences_to_fitted<3>(
                k, full_side, tensor_flux<3>(), -1.0, 2.5);

            CAPTURE(k);
            REQUIRE(on_every_rank(skew[0] <= tolerance));
            REQUIRE(on_every_rank(skew[1] <= tolerance));
            REQUIRE(on_every_rank(skew[2] == 1.0));
        }
    }
}

TEST_CASE("The symmetric condition between two elements is symmetric, the "
          "skew-symmetric one adds to the symmetric part of a matrix its "
          "penalty alone, and both leave nothing on the function one that "
          "takes the value one",
          "[skeleton_nitsche_condition]")
{
    const std::array<KnotVector, 2> knots = first_of<2>(test_knots());
    const FunctionSpace<2> space = space_of<2>(knots);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const Flux<2> flux = tensor_flux<2>();

    const SkeletonNitscheCondition<2> symmetric(space, quadrature, flux, 1.0,
                                                2.0);
    const SkeletonNitscheCondition<2> skew(space, quadrature, flux, -1.0, 2.0);
    const SkeletonNitscheCondition<2> penalty_free(space, quadrature, flux,
                                                   -1.0, 0.0);
    const SkeletonNitscheCondition<2> incomplete(space, quadrature, flux, 0.0,
                                                 2.0);

    SkeletonNitscheCondition<2>::Workspace workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd without_penalty;
    Eigen::VectorXd vector;

    double asymmetry = 0.0;
    double symmetric_part = 0.0;
    double penalty_difference = 0.0;
    double left_on_one = 0.0;
    double largest = 0.0;
    std::size_t pair = 0;

    const std::array<const SkeletonNitscheCondition<2>*, 4> conditions{
        &symmetric, &skew, &penalty_free, &incomplete};

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 2; ++k) {
        const CartesianPartition<2>::Box box =
            space.elements().owned_box_before(k);

        // Loop over the faces n normal to direction k
        for (int n = 0; n < num_in<2>(box); ++n) {
            const std::array<int, 2> element = element_of<2>(box, n);
            const std::array<double, 2>& weights =
                weight_pairs[pair++ % weight_pairs.size()];

            symmetric.matrix_on(k, element, weights[0], weights[1], workspace,
                                matrix);
            asymmetry = std::max(
                asymmetry, (matrix - matrix.transpose()).cwiseAbs().maxCoeff());
            largest = std::max(largest, matrix.cwiseAbs().maxCoeff());

            // Without a penalty the skew-symmetric matrix has no symmetric
            // part, and with one that part is the penalty
            penalty_free.matrix_on(k, element, weights[0], weights[1],
                                   workspace, without_penalty);
            skew.matrix_on(k, element, weights[0], weights[1], workspace,
                           matrix);
            symmetric_part = std::max(
                symmetric_part, (without_penalty + without_penalty.transpose())
                                    .cwiseAbs()
                                    .maxCoeff());
            penalty_difference = std::max(penalty_difference,
                                          (0.5 * (matrix + matrix.transpose())
                                           - (matrix - without_penalty))
                                              .cwiseAbs()
                                              .maxCoeff());

            // The functions of a face add up to one from either side, and
            // the flux of a constant is zero: the matrix by ones is the
            // vector of the value one
            for (const SkeletonNitscheCondition<2>* condition : conditions) {
                condition->points_on(k, element, points);

                const Eigen::MatrixXd ones =
                    Eigen::MatrixXd::Ones(points.cols(), 1);

                condition->matrix_on(k, element, weights[0], weights[1],
                                     workspace, matrix);
                condition->vector_on(k, element, weights[0], weights[1], ones,
                                     workspace, vector);
                left_on_one = std::max(
                    left_on_one,
                    (matrix * Eigen::VectorXd::Ones(matrix.cols()) - vector)
                        .cwiseAbs()
                        .maxCoeff());
            }
        }
    }

    CAPTURE(asymmetry, symmetric_part, penalty_difference, left_on_one,
            largest);
    REQUIRE(on_every_rank(largest > 1.0));
    REQUIRE(on_every_rank(asymmetry <= tolerance * largest));
    REQUIRE(on_every_rank(symmetric_part <= tolerance * largest));
    REQUIRE(on_every_rank(penalty_difference <= tolerance * largest));
    REQUIRE(on_every_rank(left_on_one <= tolerance * largest));
}

TEST_CASE("With its values at the closest points, the matrix and the vector "
          "of a face take the series of the functions about the points of "
          "the face, with every derivative up to the degree in each direction",
          "[skeleton_nitsche_condition]")
{
    // The skew-symmetric method without a penalty, the symmetric one, the
    // incomplete one and one between them. Each starts the pairs of weights
    // at another one, and takes closest points near a face and beyond its
    // two elements
    const std::array<std::array<double, 2>, 4> methods{
        {{-1.0, 0.0}, {1.0, 3.0}, {0.0, 1.5}, {0.5, 2.0}}};
    const std::array<double, 2> reaches{0.1, 0.6};

    SECTION("In one direction")
    {
        const std::array<KnotVector, 1> knots = first_of<1>(test_knots());
        const FunctionSpace<1> space = space_of<1>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_shifted_errors<1>(
                space, knots, tensor_flux<1>(), methods[m][0], methods[m][1],
                3 * m, reaches[m % 2]);

            CAPTURE(m, errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("In two directions")
    {
        const std::array<KnotVector, 2> knots = first_of<2>(test_knots());
        const FunctionSpace<2> space = space_of<2>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_shifted_errors<2>(
                space, knots, gradient<2>(), methods[m][0], methods[m][1], m,
                reaches[m % 2]);
            const std::array<double, 2> tensor_errors =
                largest_shifted_errors<2>(space, knots, tensor_flux<2>(),
                                          methods[m][0], methods[m][1], m + 3,
                                          reaches[(m + 1) % 2]);

            CAPTURE(m, errors[0], errors[1], tensor_errors[0],
                    tensor_errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[0] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
        }
    }

    SECTION("In three directions")
    {
        const std::array<KnotVector, 3> knots = test_knots();
        const FunctionSpace<3> space = space_of<3>(knots);

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_shifted_errors<3>(
                space, knots, m == 1 ? tensor_flux<3>() : gradient<3>(),
                methods[m][0], methods[m][1], m, reaches[m % 2]);

            CAPTURE(m, errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("On the faces of each rank of a space cut among the ranks")
    {
        // Elements of three lengths along direction 0, two per rank and one
        // more, with single and double knots of degree 2: the closest points
        // of the faces of a rank lie on elements of the next one too
        int size = 0;
        MPI_Comm_size(MPI_COMM_WORLD, &size);

        const int num_elements = 2 * size + 1;
        std::vector<double> breakpoints{0.0};
        std::vector<int> multiplicities;

        for (int e = 0; e < num_elements; ++e) {
            breakpoints.push_back(breakpoints.back() + 0.5 + 0.25 * (e % 3));
        }

        for (int b = 1; b < num_elements; ++b) {
            multiplicities.push_back(1 + b % 2);
        }

        const std::array<KnotVector, 2> knots{
            basis_over(2, breakpoints, multiplicities).knot_vector(),
            test_knots()[1]};
        const FunctionSpace<2> space(
            knots, CartesianPartition<2>(MPI_COMM_WORLD, {num_elements, 3},
                                         {size, 1}));

        // Loop over the methods m
        for (std::size_t m = 0; m < methods.size(); ++m) {
            const std::array<double, 2> errors = largest_shifted_errors<2>(
                space, knots, tensor_flux<2>(), methods[m][0], methods[m][1], m,
                reaches[m % 2]);

            CAPTURE(m, errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }
}

TEST_CASE("With the closest points at the points of a face, the condition is "
          "that of the values imposed at those points, and it leaves on a "
          "coordinate that takes its values at any closest points what that "
          "one leaves",
          "[skeleton_nitsche_condition]")
{
    const std::array<KnotVector, 3> knots = test_knots();
    const FunctionSpace<3> space = space_of<3>(knots);
    const Quadrature<3> quadrature = quadrature_of<3>();
    const Flux<3> flux = tensor_flux<3>();

    const SkeletonNitscheCondition<3> penalty_free(space, quadrature, flux,
                                                   -1.0, 0.0);
    const SkeletonNitscheCondition<3> symmetric(space, quadrature, flux, 1.0,
                                                2.0);
    const SkeletonNitscheCondition<3> incomplete(space, quadrature, flux, 0.0,
                                                 1.5);
    const std::array<const SkeletonNitscheCondition<3>*, 3> conditions{
        &penalty_free, &symmetric, &incomplete};

    SkeletonNitscheCondition<3>::Workspace workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd closest;
    Eigen::MatrixXd values;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd shifted_matrix;
    Eigen::VectorXd vector;
    Eigen::VectorXd shifted_vector;

    double matrix_difference = 0.0;
    double vector_difference = 0.0;
    double left_on_one = 0.0;
    double left_on_coordinate = 0.0;
    double largest = 0.0;
    std::size_t pair = 0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        const CartesianPartition<3>::Box box =
            space.elements().owned_box_before(k);

        // Loop over the faces n normal to direction k
        for (int n = 0; n < num_in<3>(box); ++n) {
            const std::array<int, 3> element = element_of<3>(box, n);
            const std::array<double, 2>& weights =
                weight_pairs[pair++ % weight_pairs.size()];

            // Functions of the face in each direction: along the normal,
            // those of its two elements
            std::array<Eigen::Index, 3> num_on_face;

            // Loop over the directions l
            for (int l = 0; l < 3; ++l) {
                num_on_face[l] = knots[l].num_active();

                if (l == k) {
                    num_on_face[l] += knots[l].first_active(element[l] + 1)
                                      - knots[l].first_active(element[l]);
                }
            }

            // Loop over the methods, each a condition
            for (const SkeletonNitscheCondition<3>* condition : conditions) {
                condition->points_on(k, element, points);
                imposed_at(points, values);

                // The closest points at the points of the face
                condition->matrix_on(k, element, weights[0], weights[1],
                                     workspace, matrix);
                condition->vector_on(k, element, weights[0], weights[1], values,
                                     workspace, vector);
                condition->matrix_on(k, element, weights[0], weights[1], points,
                                     workspace, shifted_matrix);
                condition->vector_on(k, element, weights[0], weights[1], points,
                                     values, workspace, shifted_vector);

                largest = std::max(largest, matrix.cwiseAbs().maxCoeff());
                matrix_difference =
                    std::max(matrix_difference,
                             (shifted_matrix - matrix).cwiseAbs().maxCoeff());
                vector_difference =
                    std::max(vector_difference,
                             (shifted_vector - vector).cwiseAbs().maxCoeff());

                // Closest points beyond the two elements. A constant and a
                // coordinate are polynomials of the space, so the shift
                // gives their values at the closest points, and what the
                // condition leaves on them is its consistency term alone,
                // as with the values at the points of the face
                moved_from(points, 0.6, closest);
                condition->matrix_on(k, element, weights[0], weights[1],
                                     closest, workspace, shifted_matrix);

                const Eigen::MatrixXd ones =
                    Eigen::MatrixXd::Ones(points.cols(), 1);

                condition->vector_on(k, element, weights[0], weights[1],
                                     closest, ones, workspace, shifted_vector);
                left_on_one = std::max(
                    left_on_one,
                    (shifted_matrix * Eigen::VectorXd::Ones(matrix.cols())
                     - shifted_vector)
                        .cwiseAbs()
                        .maxCoeff());

                // Loop over the directions c of the coordinates
                for (int c = 0; c < 3; ++c) {
                    Eigen::VectorXd coordinate(matrix.cols());

                    // Loop over the functions r of the face: the
                    // coefficient of each is the Greville abscissa of its
                    // function along c
                    for (Eigen::Index r = 0; r < matrix.cols(); ++r) {
                        Eigen::Index rest = r;

                        // Loop over the directions l before c, whose
                        // functions vary faster
                        for (int l = 0; l < c; ++l) {
                            rest /= num_on_face[l];
                        }

                        const int r_c = static_cast<int>(rest % num_on_face[c]);

                        coordinate(r) = greville(
                            knots[c], knots[c].first_active(element[c]) + r_c);
                    }

                    const Eigen::MatrixXd at_points = points.row(c).transpose();
                    const Eigen::MatrixXd at_closest =
                        closest.row(c).transpose();

                    condition->vector_on(k, element, weights[0], weights[1],
                                         at_points, workspace, vector);
                    condition->vector_on(k, element, weights[0], weights[1],
                                         closest, at_closest, workspace,
                                         shifted_vector);
                    left_on_coordinate =
                        std::max(left_on_coordinate,
                                 ((shifted_matrix * coordinate - shifted_vector)
                                  - (matrix * coordinate - vector))
                                     .cwiseAbs()
                                     .maxCoeff());
                }
            }
        }
    }

    CAPTURE(matrix_difference, vector_difference, left_on_one,
            left_on_coordinate, largest);
    REQUIRE(on_every_rank(largest > 1.0));
    REQUIRE(on_every_rank(matrix_difference <= tolerance * largest));
    REQUIRE(on_every_rank(vector_difference <= tolerance * largest));
    REQUIRE(on_every_rank(left_on_one <= cancellation_tolerance * largest));
    REQUIRE(
        on_every_rank(left_on_coordinate <= cancellation_tolerance * largest));
}

TEST_CASE("A condition between two elements refuses a method that is not "
          "one, and a flux without a term along a direction",
          "[skeleton_nitsche_condition]")
{
    using Condition = SkeletonNitscheCondition<2>;

    const FunctionSpace<2> space = space_of<2>(first_of<2>(test_knots()));
    const Quadrature<2> quadrature = quadrature_of<2>();
    const Flux<2> flux = gradient<2>();
    const double infinity = std::numeric_limits<double>::infinity();
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();

    // A factor or a constant that is not finite
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, not_a_number, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 1.0, not_a_number),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, -infinity, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 1.0, infinity),
                      std::invalid_argument);

    // A factor beyond those of the symmetric and skew-symmetric methods,
    // as when the constant is given in its place
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 3.0, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, -1.5, 1.0),
                      std::invalid_argument);

    // A negative constant, and no penalty with another method than the
    // skew-symmetric one
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 1.0, -1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 1.0, 0.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, flux, 0.0, 0.0),
                      std::invalid_argument);

    // A flux without a term along one of the two directions
    Flux<2> along_first = flux;
    Flux<2> along_second = flux;

    along_first[1].clear();
    along_second[0].clear();

    REQUIRE_THROWS_AS(Condition(space, quadrature, along_first, 1.0, 1.0),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Condition(space, quadrature, along_second, 1.0, 1.0),
                      std::invalid_argument);

    // The methods that are
    REQUIRE_NOTHROW(Condition(space, quadrature, flux, 1.0, 1.0));
    REQUIRE_NOTHROW(Condition(space, quadrature, flux, -1.0, 0.0));
    REQUIRE_NOTHROW(Condition(space, quadrature, flux, 0.0, 0.5));
}

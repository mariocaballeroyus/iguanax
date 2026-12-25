/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/forms/bilinear_form.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/tensor/kronecker_product.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::Face;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::kronecker_product;
using iguanax::NitscheCondition;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief The methods of the tests, each the factor theta of its adjoint
///        term and the constant chi of its penalty: symmetric,
///        skew-symmetric with and without a penalty, incomplete, and one
///        with a factor that is none of the three
constexpr std::array<std::array<double, 2>, 5> methods{
    {{1.0, 2.0}, {-1.0, 0.5}, {-1.0, 0.0}, {0.0, 1.5}, {0.3, 1.0}}};

/// @brief Conductivity tensor of the tests, symmetric and positive
///        definite, with every entry different from zero
constexpr std::array<std::array<double, 3>, 3> conductivity{
    {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 2.0}}};

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Knot vector of a degree over given breakpoints, each interior one
///        repeated a number of times
KnotVector knots_over(int degree,
                      const std::vector<double>& breakpoints,
                      int multiplicity)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicity, breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return KnotVector(degree, knots);
}

/// @brief Knot vectors of degrees 2, 3 and 1 on 4, 3 and 2 elements, the
///        first with double knots. Their six end elements have the lengths
///        0.5 and 1, 0.8 and 1.75, 0.4 and 1.25, so that no degree with the
///        length of another end gives the penalty of a face
std::array<KnotVector, 3> knot_vectors()
{
    return {knots_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, 2),
            knots_over(3, {-1.0, -0.2, 0.25, 2.0}, 1),
            knots_over(1, {0.0, 0.4, 1.65}, 1)};
}

/// @brief Knot vectors of degrees 2, 3 and 1 on one element each, of
///        lengths 0.5, 1.25 and 1.5
std::array<KnotVector, 3> one_element()
{
    return {knots_over(2, {0.0, 0.5}, 1), knots_over(3, {-1.0, 0.25}, 1),
            knots_over(1, {0.0, 1.5}, 1)};
}

/// @brief Rules of 3, 4 and 2 points, which integrate exactly the products
///        of the functions of the knot vectors above
std::array<GaussLegendre, 3> rules()
{
    return {GaussLegendre(3), GaussLegendre(4), GaussLegendre(2)};
}

/// @brief Some entries of an array of three, one per direction
template<int d, typename T>
std::array<T, d> select(const std::array<T, 3>& all,
                        const std::array<int, d>& which)
{
    if constexpr (d == 1) {
        return {all[which[0]]};
    }
    else if constexpr (d == 2) {
        return {all[which[0]], all[which[1]]};
    }
    else {
        return {all[which[0]], all[which[1]], all[which[2]]};
    }
}

/// @brief Partition of the elements of some knot vectors for the calling
///        rank alone: the kernel of a condition is rank-local
template<int d>
CartesianPartition<d> alone(const std::array<KnotVector, d>& knots)
{
    typename CartesianPartition<d>::MultiIndex num_elements;
    typename CartesianPartition<d>::MultiIndex num_ranks;

    for (int k = 0; k < d; ++k) {
        num_elements[k] = knots[k].num_elements();
        num_ranks[k] = 1;
    }

    return CartesianPartition<d>(MPI_COMM_SELF, num_elements, num_ranks);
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

/// @brief Flux of the conductivity tensor of the tests in some directions:
///        every component has a derivative along every direction, each
///        with a constant of its own
template<int d> Flux<d> tensor_flux(const std::array<int, d>& which)
{
    Flux<d> flux;

    // Loop over the components k of the flux
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the derivatives
        for (int l = 0; l < d; ++l) {
            FluxTerm<d> term{{}, conductivity[which[k]][which[l]]};
            term.orders[l] = 1;
            flux[k].push_back(term);
        }
    }

    return flux;
}

/// @brief Values to impose at points, no product of functions of one
///        coordinate
void values_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double phase = 0.3;

        // Loop over the coordinates k of the point
        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            phase += static_cast<double>(k + 1) * points(k, q);
        }

        values(q, 0) = 1.5 + std::cos(phase);
    }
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

/// @brief Penalty of a face of the grid for a constant of one, from the
///        knots: (p + 1)^2 / h_n with the degree and the length, along the
///        normal, of the first or the last element of that direction
double unit_penalty(const KnotVector& knot_vector, Side side)
{
    const std::span<const double> knots = knot_vector.knots();
    const int element =
        side == Side::lower ? 0 : knot_vector.num_elements() - 1;
    const int span = knot_vector.element_span(element);
    const double length = knots[span + 1] - knots[span];
    const double num_active = knot_vector.degree() + 1.0;

    return num_active * num_active / length;
}

/// @brief Kronecker product of the univariate derivatives of some orders
template<int d>
Eigen::MatrixXd table_of(
    const typename TensorBSpline<d>::DerivativeFactors& factors,
    const std::array<int, d>& orders)
{
    Eigen::MatrixXd table;

    if constexpr (d == 1) {
        kronecker_product<1>({factors[0][orders[0]]}, table);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({factors[0][orders[0]], factors[1][orders[1]]},
                             table);
    }
    else {
        kronecker_product<3>({factors[0][orders[0]], factors[1][orders[1]],
                              factors[2][orders[2]]},
                             table);
    }

    return table;
}

/// @brief What the rule and the basis give on a face of an element
struct FaceTables
{
    /// @brief Points of the face, of size (d,num_points): those of the rule
    ///        along the face, and across it the end of the element, the
    ///        knot itself
    Eigen::MatrixXd points;

    /// @brief Weights of the points, with the weight one across the face
    Eigen::VectorXd weights;

    /// @brief Values T of the functions at the points, of size
    ///        (num_active,num_points)
    Eigen::MatrixXd values;

    /// @brief Fluxes F of the functions along the outward normal at the
    ///        points, of size (num_active,num_points)
    Eigen::MatrixXd fluxes;
};

/// @brief Tables of a face of an element, from the derivatives of the
///        basis at its points and the component of a flux along its normal
template<int d>
FaceTables tables_on(const TensorBSpline<d>& basis,
                     const Quadrature<d>& quadrature,
                     const Face& face,
                     const Flux<d>& flux,
                     const std::array<int, d>& element)
{
    // Points and weights of each direction
    std::array<Eigen::MatrixXd, d> points_of;
    std::array<Eigen::MatrixXd, d> weights_of;
    std::array<int, d> num_points_of;
    typename TensorBSpline<d>::PointGrid grid;
    int num_points = 1;

    for (int k = 0; k < d; ++k) {
        const KnotVector& knot_vector = basis.bspline(k).knot_vector();
        const int span = knot_vector.element_span(element[k]);
        const double lower = knot_vector.knots()[span];
        const double upper = knot_vector.knots()[span + 1];

        if (k == face.direction) {
            points_of[k] = Eigen::MatrixXd::Constant(
                1, 1, face.side == Side::lower ? lower : upper);
            weights_of[k] = Eigen::MatrixXd::Ones(1, 1);
        }
        else {
            const Quadrature<1> rule({quadrature.rule(k)});
            Eigen::VectorXd weights;

            rule.map_to({lower}, {upper}, points_of[k], weights);
            weights_of[k] = weights;
        }

        grid[k] = {points_of[k].data(),
                   static_cast<std::size_t>(points_of[k].cols())};
        num_points_of[k] = static_cast<int>(points_of[k].cols());
        num_points *= num_points_of[k];
    }

    FaceTables tables;

    // Points of the face, with direction 0 fastest
    tables.points.resize(d, num_points);

    // Loop over the points q of the face
    for (int q = 0; q < num_points; ++q) {
        const std::array<int, d> point = multi_index<d>(q, num_points_of);

        // Loop over the coordinates k of the point
        for (int k = 0; k < d; ++k) {
            tables.points(k, q) = points_of[k](0, point[k]);
        }
    }

    // The weight of a point is the product of those of its directions
    Eigen::MatrixXd weights;

    if constexpr (d == 1) {
        kronecker_product<1>({weights_of[0]}, weights);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({weights_of[0], weights_of[1]}, weights);
    }
    else {
        kronecker_product<3>({weights_of[0], weights_of[1], weights_of[2]},
                             weights);
    }

    tables.weights = weights.col(0);

    // Derivatives of orders 0 to 2 of the functions of each direction
    typename TensorBSpline<d>::DerivativeFactors factors;
    typename TensorBSpline<d>::Hessians hessians;
    basis.hessians_on(element, grid, factors, hessians);

    tables.values = table_of<d>(factors, {});

    // F = sign sum_{j} c_j D^{gamma_j} N, with the terms of the component of
    // the flux along the normal
    const double sign = face.side == Side::lower ? -1.0 : 1.0;

    tables.fluxes.setZero(tables.values.rows(), tables.values.cols());

    // Loop over the terms of the flux along the normal
    for (const FluxTerm<d>& term : flux[face.direction]) {
        tables.fluxes +=
            sign * term.constant * table_of<d>(factors, term.orders);
    }

    return tables;
}

/// @brief Number of faces of the elements of a face of the grid
template<int d>
int num_faces_on(const std::array<KnotVector, d>& knots, const Face& face)
{
    int num_faces = 1;

    for (int l = 0; l < d; ++l) {
        if (l != face.direction) {
            num_faces *= knots[l].num_elements();
        }
    }

    return num_faces;
}

/// @brief Element of a face of the grid, from its index among those of the
///        face with direction 0 fastest
template<int d>
std::array<int, d> element_on(const std::array<KnotVector, d>& knots,
                              const Face& face,
                              int index)
{
    std::array<int, d> sizes;

    for (int l = 0; l < d; ++l) {
        sizes[l] = l == face.direction ? 1 : knots[l].num_elements();
    }

    std::array<int, d> element = multi_index<d>(index, sizes);

    element[face.direction] =
        face.side == Side::lower ? 0 : knots[face.direction].num_elements() - 1;

    return element;
}

/// @brief Largest differences, over the faces of the elements of a face of
///        the grid, between a condition and the terms of its method formed
///        from the rule and the basis: in the points, and in the matrix and
///        the vector relative to their largest entries
template<int d>
std::array<double, 3> condition_errors(const std::array<KnotVector, d>& knots,
                                       const std::array<GaussLegendre, d>& rule,
                                       const Face& face,
                                       const Flux<d>& flux,
                                       double theta,
                                       double chi)
{
    const FunctionSpace<d> space(knots, alone<d>(knots));
    const Quadrature<d> quadrature(rule);
    const NitscheCondition<d> condition(space, quadrature, face, flux, theta,
                                        chi);
    const double beta = chi * unit_penalty(knots[face.direction], face.side);

    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    typename NitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd matrix;
    Eigen::VectorXd vector;

    std::array<double, 3> errors{0.0, 0.0, 0.0};
    double largest_matrix = 0.0;
    double largest_vector = 0.0;

    // Loop over the faces n of the elements on the face of the grid
    for (int n = 0; n < num_faces_on<d>(knots, face); ++n) {
        const std::array<int, d> element = element_on<d>(knots, face, n);

        condition.points_on(element, points);
        values.resize(points.cols(), 1);
        values_at(points, values);
        condition.matrix_on(element, workspace, matrix);
        condition.vector_on(element, values, workspace, vector);

        const FaceTables tables =
            tables_on<d>(space.basis(), quadrature, face, flux, element);

        if (points.rows() != tables.points.rows()
            || points.cols() != tables.points.cols()
            || matrix.rows() != tables.values.rows()
            || matrix.cols() != tables.values.rows()
            || vector.size() != tables.values.rows() || !matrix.allFinite()
            || !vector.allFinite()) {
            return {1.0, 1.0, 1.0};
        }

        // -<F(M), N> - theta <M, F(N)> + beta <M, N>, with the values T and
        // the fluxes F of the functions and the weights W of the points
        const Eigen::MatrixXd weighted_values =
            tables.values * tables.weights.asDiagonal();
        const Eigen::MatrixXd weighted_fluxes =
            tables.fluxes * tables.weights.asDiagonal();
        const Eigen::MatrixXd expected_matrix =
            -weighted_values * tables.fluxes.transpose()
            - theta * weighted_fluxes * tables.values.transpose()
            + beta * weighted_values * tables.values.transpose();

        // -theta <g, F(N)> + beta <g, N>, with g at the points of the
        // tables
        Eigen::MatrixXd expected_values(tables.points.cols(), 1);
        values_at(tables.points, expected_values);

        const Eigen::VectorXd expected_vector =
            (-theta * weighted_fluxes + beta * weighted_values)
            * expected_values.col(0);

        errors[0] =
            std::max(errors[0], (points - tables.points).cwiseAbs().maxCoeff());
        errors[1] = std::max(errors[1],
                             (matrix - expected_matrix).cwiseAbs().maxCoeff());
        errors[2] = std::max(errors[2],
                             (vector - expected_vector).cwiseAbs().maxCoeff());
        largest_matrix =
            std::max(largest_matrix, expected_matrix.cwiseAbs().maxCoeff());
        largest_vector =
            std::max(largest_vector, expected_vector.cwiseAbs().maxCoeff());
    }

    return {errors[0], errors[1] / largest_matrix, errors[2] / largest_vector};
}

/// @brief Largest errors of the conditions of every method on every face
///        of the grid of some knot vectors, for a flux
template<int d>
std::array<double, 3> largest_errors(const std::array<int, d>& which,
                                     const Flux<d>& flux)
{
    const std::array<KnotVector, d> knots = select<d>(knot_vectors(), which);
    const std::array<GaussLegendre, d> rule = select<d>(rules(), which);

    std::array<double, 3> largest{0.0, 0.0, 0.0};

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            // Loop over the methods, each a factor and a constant
            for (const std::array<double, 2>& method : methods) {
                const std::array<double, 3> errors = condition_errors<d>(
                    knots, rule, {k, side}, flux, method[0], method[1]);

                largest[0] = std::max(largest[0], errors[0]);
                largest[1] = std::max(largest[1], errors[1]);
                largest[2] = std::max(largest[2], errors[2]);
            }
        }
    }

    return largest;
}

/// @brief Largest defects, relative to the largest entry of the matrix,
///        of the symmetries of a condition on the faces of the elements of
///        a face of the grid: its matrix plus its transpose against twice
///        the penalty by the mass of the face, and its matrix against its
///        transpose
template<int d>
std::array<double, 2> symmetry_defects(const std::array<KnotVector, d>& knots,
                                       const std::array<GaussLegendre, d>& rule,
                                       const Face& face,
                                       const Flux<d>& flux,
                                       double theta,
                                       double chi)
{
    const FunctionSpace<d> space(knots, alone<d>(knots));
    const Quadrature<d> quadrature(rule);
    const NitscheCondition<d> condition(space, quadrature, face, flux, theta,
                                        chi);

    // The mass of the face, from a form of its own
    const BilinearForm<d> mass_form(space, space, quadrature, face,
                                    {BilinearTerm<d>{{}, {}, 1.0}});
    const double beta = chi * unit_penalty(knots[face.direction], face.side);

    Eigen::MatrixXd points;
    typename NitscheCondition<d>::Workspace workspace;
    std::array<Eigen::MatrixXd, 3> mass_workspace;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd mass;

    std::array<double, 2> defects{0.0, 0.0};
    double largest = 0.0;

    // Loop over the faces n of the elements on the face of the grid
    for (int n = 0; n < num_faces_on<d>(knots, face); ++n) {
        const std::array<int, d> element = element_on<d>(knots, face, n);

        condition.matrix_on(element, workspace, matrix);

        // A maximum drops what is not a number
        if (!matrix.allFinite()) {
            return {1.0, 1.0};
        }

        mass_form.points_on(element, points);
        mass_form.matrix_on(element, Eigen::MatrixXd::Ones(points.cols(), 1),
                            mass_workspace, mass);

        defects[0] = std::max(defects[0],
                              (matrix + matrix.transpose() - 2.0 * beta * mass)
                                  .cwiseAbs()
                                  .maxCoeff());
        defects[1] = std::max(
            defects[1], (matrix - matrix.transpose()).cwiseAbs().maxCoeff());
        largest = std::max(largest, matrix.cwiseAbs().maxCoeff());
    }

    return {defects[0] / largest, defects[1] / largest};
}

/// @brief Largest difference, over the methods and the faces of the
///        elements of a face of the grid, between the matrix of a condition
///        by the coefficients of a function, minus its vector for the
///        values of that function, and minus the flux of the function by
///        the test functions: relative to the largest of the terms that
///        cancel
template<int d>
double consistency_error(const std::array<KnotVector, d>& knots,
                         const std::array<GaussLegendre, d>& rule,
                         const Face& face,
                         const Flux<d>& flux)
{
    const FunctionSpace<d> space(knots, alone<d>(knots));
    const Quadrature<d> quadrature(rule);

    Eigen::MatrixXd values;
    typename NitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd matrix;
    Eigen::VectorXd vector;

    double error = 0.0;

    // Loop over the methods, each a factor and a constant
    for (const std::array<double, 2>& method : methods) {
        const NitscheCondition<d> condition(space, quadrature, face, flux,
                                            method[0], method[1]);

        // Loop over the faces n of the elements on the face of the grid
        for (int n = 0; n < num_faces_on<d>(knots, face); ++n) {
            const std::array<int, d> element = element_on<d>(knots, face, n);
            const FaceTables tables =
                tables_on<d>(space.basis(), quadrature, face, flux, element);

            // Coefficients of a function on the element, and its values
            // at the points of the face
            Eigen::VectorXd coefficients(tables.values.rows());

            // Loop over the functions r active on the element
            for (Eigen::Index r = 0; r < coefficients.size(); ++r) {
                coefficients(r) = 0.5 + std::sin(1.3 * static_cast<double>(r));
            }

            values = tables.values.transpose() * coefficients;

            condition.matrix_on(element, workspace, matrix);
            condition.vector_on(element, values, workspace, vector);

            // A maximum drops what is not a number
            if (!matrix.allFinite() || !vector.allFinite()) {
                return 1.0;
            }

            // -<F(u), N>, which no method changes
            const Eigen::VectorXd expected =
                -tables.values
                * (tables.weights.asDiagonal()
                   * (tables.fluxes.transpose() * coefficients));
            const double scale =
                std::max(matrix.cwiseAbs().maxCoeff()
                             * coefficients.cwiseAbs().maxCoeff(),
                         vector.cwiseAbs().maxCoeff());

            error = std::max(error, (matrix * coefficients - vector - expected)
                                            .cwiseAbs()
                                            .maxCoeff()
                                        / scale);
        }
    }

    return error;
}

/// @brief Matrix of the one element of some knot vectors: its stiffness
///        plus the conditions of a method on the two faces normal to a
///        direction, for the Laplacian
template<int d>
Eigen::MatrixXd one_element_matrix(const std::array<KnotVector, d>& knots,
                                   const std::array<GaussLegendre, d>& rule,
                                   int direction,
                                   double theta,
                                   double chi)
{
    const FunctionSpace<d> space(knots, alone<d>(knots));
    const Quadrature<d> quadrature(rule);

    // One term of the Laplacian per direction
    std::vector<BilinearTerm<d>> terms(d, BilinearTerm<d>{{}, {}, 1.0});

    for (int l = 0; l < d; ++l) {
        terms[l].test_orders[l] = 1;
        terms[l].trial_orders[l] = 1;
    }

    const SeparableBilinearForm<d> stiffness(space, space, quadrature, terms);
    const std::array<int, d> element{};

    Eigen::MatrixXd stiffness_workspace;
    Eigen::MatrixXd matrix;
    stiffness.matrix_on(element, stiffness_workspace, matrix);

    typename NitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd face_matrix;

    for (const Side side : {Side::lower, Side::upper}) {
        const NitscheCondition<d> condition(
            space, quadrature, {direction, side}, gradient<d>(), theta, chi);

        condition.matrix_on(element, workspace, face_matrix);
        matrix += face_matrix;
    }

    return matrix;
}

/// @brief Whether the matrix of one element with the symmetric method on
///        the two faces normal to a direction is symmetric, and positive
///        definite just above the constant p / (p + 1) of the degree of
///        that direction, and not just below
template<int d>
bool threshold_holds(const std::array<int, d>& which, int direction)
{
    const std::array<KnotVector, d> knots = select<d>(one_element(), which);
    const std::array<GaussLegendre, d> rule = select<d>(rules(), which);
    const double degree = knots[direction].degree();
    const double threshold = degree / (degree + 1.0);

    bool holds = true;

    // Just above the threshold, and then just below
    for (const double factor : {1.01, 0.99}) {
        const Eigen::MatrixXd matrix = one_element_matrix<d>(
            knots, rule, direction, 1.0, factor * threshold);
        const double largest = matrix.cwiseAbs().maxCoeff();

        holds = holds
                && (matrix - matrix.transpose()).cwiseAbs().maxCoeff()
                       <= tolerance * largest;

        // A Cholesky factorization finds every pivot positive when the
        // matrix is positive definite, and no other. At one hundredth from
        // the threshold the smallest eigenvalue is far from round-off
        const Eigen::LLT<Eigen::MatrixXd> factorization(matrix);
        const bool positive = factorization.info() == Eigen::Success;

        holds = holds && (factor > 1.0 ? positive : !positive);
    }

    return holds;
}

} // namespace

TEST_CASE("The penalties of the faces of the test spaces tell the degree and "
          "the length along the normal from every other",
          "[nitsche_condition]")
{
    // The square of the number of functions of each degree over the length
    // of each end element: the penalty of a face is one of them, and a
    // penalty with the degree or the length of another direction or of the
    // other end is another
    const std::array<KnotVector, 3> knots = knot_vectors();
    std::vector<double> candidates;

    // Loop over the directions k of the degree
    for (int k = 0; k < 3; ++k) {
        const double num_active_k = knots[k].degree() + 1.0;

        // Loop over the directions l of the length
        for (int l = 0; l < 3; ++l) {
            const double num_active_l = knots[l].degree() + 1.0;

            // Loop over the two ends of direction l
            for (const Side side : {Side::lower, Side::upper}) {
                candidates.push_back(num_active_k * num_active_k
                                     * unit_penalty(knots[l], side)
                                     / (num_active_l * num_active_l));
            }
        }
    }

    std::ranges::sort(candidates);

    bool distinct = true;

    // Loop over the candidates n, each against the one before it
    for (std::size_t n = 1; n < candidates.size(); ++n) {
        distinct = distinct
                   && candidates[n] - candidates[n - 1] > 1e-3 * candidates[n];
    }

    REQUIRE(candidates.size() == 18);
    REQUIRE(distinct);
}

TEST_CASE("The matrix and the vector of a condition on a face are the terms "
          "of its method at the points of the face",
          "[nitsche_condition]")
{
    // Every rank builds the spaces for itself alone, with a different
    // degree and a different number of points in every direction, and end
    // elements of different lengths. The flux of the tensor has derivatives
    // along the face too, each with its own constant
    SECTION("In one direction")
    {
        // Loop over the knot vectors, of degrees 2, 3 and 1
        for (int k = 0; k < 3; ++k) {
            const std::array<double, 3> errors =
                largest_errors<1>({k}, gradient<1>());
            const std::array<double, 3> tensor_errors =
                largest_errors<1>({k}, tensor_flux<1>({k}));

            INFO("errors " << errors[0] << ", " << errors[1] << ", "
                           << errors[2] << " and, for the tensor, "
                           << tensor_errors[0] << ", " << tensor_errors[1]
                           << ", " << tensor_errors[2]);

            // The point of a face in one direction is the knot itself,
            // without round-off
            REQUIRE(on_every_rank(errors[0] == 0.0));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
            REQUIRE(on_every_rank(errors[2] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[0] == 0.0));
            REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[2] <= tolerance));
        }
    }

    SECTION("In two directions")
    {
        // The three pairs of knot vectors, one with the later one first
        const std::array<std::array<int, 2>, 3> pairs{{{0, 1}, {2, 0}, {1, 2}}};

        for (const std::array<int, 2>& which : pairs) {
            const std::array<double, 3> errors =
                largest_errors<2>(which, gradient<2>());
            const std::array<double, 3> tensor_errors =
                largest_errors<2>(which, tensor_flux<2>(which));

            INFO("errors " << errors[0] << ", " << errors[1] << ", "
                           << errors[2] << " and, for the tensor, "
                           << tensor_errors[0] << ", " << tensor_errors[1]
                           << ", " << tensor_errors[2]);

            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
            REQUIRE(on_every_rank(errors[2] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[0] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
            REQUIRE(on_every_rank(tensor_errors[2] <= tolerance));
        }
    }

    SECTION("In three directions")
    {
        const std::array<double, 3> errors =
            largest_errors<3>({0, 1, 2}, gradient<3>());
        const std::array<double, 3> tensor_errors =
            largest_errors<3>({0, 1, 2}, tensor_flux<3>({0, 1, 2}));

        INFO("errors " << errors[0] << ", " << errors[1] << ", " << errors[2]
                       << " and, for the tensor, " << tensor_errors[0] << ", "
                       << tensor_errors[1] << ", " << tensor_errors[2]);

        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
        REQUIRE(on_every_rank(errors[2] <= tolerance));
        REQUIRE(on_every_rank(tensor_errors[0] <= tolerance));
        REQUIRE(on_every_rank(tensor_errors[1] <= tolerance));
        REQUIRE(on_every_rank(tensor_errors[2] <= tolerance));
    }
}

TEST_CASE("The skew-symmetric condition adds to the symmetric part of a "
          "matrix its penalty alone, and the symmetric one is symmetric",
          "[nitsche_condition]")
{
    const std::array<KnotVector, 3> knots = knot_vectors();
    const std::array<GaussLegendre, 3> rule = rules();
    const Flux<3> flux = tensor_flux<3>({0, 1, 2});

    double with_penalty = 0.0;
    double without_penalty = 0.0;
    double symmetric = 0.0;
    double not_symmetric = 1.0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{k, side};

            // The matrix plus its transpose is twice the penalty by the
            // mass of the face for theta = -1, and zero without a penalty,
            // and the matrix is symmetric for theta = 1, up to round-off
            const std::array<double, 2> skew =
                symmetry_defects<3>(knots, rule, face, flux, -1.0, 0.5);

            with_penalty = std::max(with_penalty, skew[0]);
            without_penalty = std::max(
                without_penalty,
                symmetry_defects<3>(knots, rule, face, flux, -1.0, 0.0)[0]);
            symmetric =
                std::max(symmetric, symmetry_defects<3>(knots, rule, face, flux,
                                                        1.0, 2.0)[1]);

            // The skew-symmetric one is far from symmetric
            not_symmetric = std::min(not_symmetric, skew[1]);
        }
    }

    INFO("defects " << with_penalty << ", " << without_penalty << ", "
                    << symmetric << " and " << not_symmetric);

    REQUIRE(on_every_rank(with_penalty <= tolerance));
    REQUIRE(on_every_rank(without_penalty <= tolerance));
    REQUIRE(on_every_rank(symmetric <= tolerance));
    REQUIRE(on_every_rank(not_symmetric > 1e-3));
}

TEST_CASE("The terms of a condition that impose its values vanish on a "
          "function that takes them",
          "[nitsche_condition]")
{
    // With the values of a function of the space as data, the matrix by its
    // coefficients minus the vector leaves minus its flux by the test
    // functions, whatever the method
    const std::array<KnotVector, 3> knots = knot_vectors();
    const std::array<GaussLegendre, 3> rule = rules();

    double error = 0.0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            error = std::max(error, consistency_error<3>(knots, rule, {k, side},
                                                         gradient<3>()));
            error = std::max(error,
                             consistency_error<3>(knots, rule, {k, side},
                                                  tensor_flux<3>({0, 1, 2})));
        }
    }

    INFO("error " << error);
    REQUIRE(on_every_rank(error <= tolerance));
}

TEST_CASE("One element between two faces with the symmetric condition is "
          "positive definite from the constant p / (p + 1) of the degree "
          "along their normal",
          "[nitsche_condition]")
{
    // One element per direction, of degrees 2, 3 and 1 and unequal lengths,
    // with the condition on the two faces normal to one direction and
    // nothing on the others
    SECTION("In one direction")
    {
        // Loop over the knot vectors, of degrees 2, 3 and 1
        for (int k = 0; k < 3; ++k) {
            REQUIRE(on_every_rank(threshold_holds<1>({k}, 0)));
        }
    }

    SECTION("In two directions")
    {
        REQUIRE(on_every_rank(threshold_holds<2>({0, 1}, 0)));
        REQUIRE(on_every_rank(threshold_holds<2>({0, 1}, 1)));
        REQUIRE(on_every_rank(threshold_holds<2>({2, 0}, 0)));
        REQUIRE(on_every_rank(threshold_holds<2>({2, 0}, 1)));
    }

    SECTION("In three directions")
    {
        // Loop over the directions k normal to the two faces
        for (int k = 0; k < 3; ++k) {
            REQUIRE(on_every_rank(threshold_holds<3>({0, 1, 2}, k)));
        }
    }

    SECTION("Without a penalty, one element of degree one between two "
            "faces leaves the constants free")
    {
        // The case in which the penalty-free method is singular: the
        // matrix by the constants is zero
        const std::array<KnotVector, 3> knots = one_element();
        const std::array<GaussLegendre, 3> rule = rules();

        const Eigen::MatrixXd alone_matrix = one_element_matrix<1>(
            select<1>(knots, {2}), select<1>(rule, {2}), 0, -1.0, 0.0);
        const Eigen::MatrixXd matrix =
            one_element_matrix<3>(knots, rule, 2, -1.0, 0.0);

        const double alone_defect =
            (alone_matrix * Eigen::VectorXd::Ones(alone_matrix.cols()))
                .cwiseAbs()
                .maxCoeff()
            / alone_matrix.cwiseAbs().maxCoeff();
        const double defect = (matrix * Eigen::VectorXd::Ones(matrix.cols()))
                                  .cwiseAbs()
                                  .maxCoeff()
                              / matrix.cwiseAbs().maxCoeff();

        REQUIRE(on_every_rank(alone_defect <= tolerance));
        REQUIRE(on_every_rank(defect <= tolerance));

        // With a penalty it holds them
        const Eigen::MatrixXd penalized =
            one_element_matrix<3>(knots, rule, 2, -1.0, 0.5);
        const double held =
            (penalized * Eigen::VectorXd::Ones(penalized.cols()))
                .cwiseAbs()
                .maxCoeff()
            / penalized.cwiseAbs().maxCoeff();

        REQUIRE(on_every_rank(held > 1e-3));
    }
}

TEST_CASE("A condition refuses a method that is not one, and a flux "
          "without a term along its face",
          "[nitsche_condition]")
{
    const std::array<KnotVector, 2> knots = select<2>(knot_vectors(), {0, 1});
    const FunctionSpace<2> space(knots, alone<2>(knots));
    const Quadrature<2> quadrature(select<2>(rules(), {0, 1}));
    const Flux<2> flux = gradient<2>();
    const Face face{1, Side::upper};

    const double infinity = std::numeric_limits<double>::infinity();
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();

    // The arguments are the same on every rank, so all the ranks throw
    // alike, before anything is tabulated
    REQUIRE_NOTHROW(
        NitscheCondition<2>(space, quadrature, face, flux, 1.0, 2.0));
    REQUIRE_NOTHROW(
        NitscheCondition<2>(space, quadrature, face, flux, -1.0, 0.0));
    REQUIRE_NOTHROW(
        NitscheCondition<2>(space, quadrature, face, flux, 0.0, 1.0));

    SECTION("A factor or a constant that is not finite")
    {
        REQUIRE_THROWS_AS(NitscheCondition<2>(space, quadrature, face, flux,
                                              not_a_number, 2.0),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, infinity, 2.0),
            std::invalid_argument);
        REQUIRE_THROWS_AS(NitscheCondition<2>(space, quadrature, face, flux,
                                              1.0, not_a_number),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, -1.0, infinity),
            std::invalid_argument);
    }

    SECTION("A factor beyond those of the symmetric and the skew-symmetric "
            "method")
    {
        // Among them the factor and the constant of the symmetric method
        // above, given in each other's place
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, 2.0, 1.0),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, -1.5, 2.0),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, 1.001, 2.0),
            std::invalid_argument);
    }

    SECTION("A negative constant")
    {
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, 1.0, -2.0),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, flux, -1.0, -1e-3),
            std::invalid_argument);
    }

    SECTION("No penalty, unless the method is the skew-symmetric one")
    {
        // Loop over the factors theta other than -1
        for (const double theta : {1.0, 0.0, 0.5, -0.999}) {
            REQUIRE_THROWS_AS(
                NitscheCondition<2>(space, quadrature, face, flux, theta, 0.0),
                std::invalid_argument);
        }
    }

    SECTION("A flux without a term along the direction of the face")
    {
        // The component of the other direction may be empty, not that of
        // the direction of the face
        Flux<2> across = flux;
        across[0].clear();

        Flux<2> along = flux;
        along[1].clear();

        REQUIRE_NOTHROW(
            NitscheCondition<2>(space, quadrature, face, across, 1.0, 2.0));
        REQUIRE_THROWS_AS(
            NitscheCondition<2>(space, quadrature, face, along, 1.0, 2.0),
            std::invalid_argument);
    }
}

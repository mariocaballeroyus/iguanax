/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/conditions/mixed_nitsche_condition.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/forms/bilinear_form.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>

using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::CartesianPartition;
using iguanax::divergence_conforming;
using iguanax::Face;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::ImposedField;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::MixedFluxTerm;
using iguanax::MixedFunctionSpace;
using iguanax::MixedNitscheCondition;
using iguanax::NitscheCondition;
using iguanax::Quadrature;
using iguanax::Side;

// The fields of the tests are the components of the velocity and the
// pressure of a fluid of viscosity mu, on the divergence-conforming spaces
// of a pressure space. On the face normal to direction m, with s = -1 on the
// lower side and +1 on the upper one, the flux of component k of the
// velocity is component k of the traction,
//
//     s (mu (d_m u_k + d_k u_m) - p delta_km)
//
// so a condition on the velocity has terms of each component alone, of two
// components and of a component with the pressure. The same components are
// also the displacement of an elastic solid, whose flux has the terms
// lambda delta_km sum_{l} d_l u_l besides: there two components have terms
// of each other, and a block of the condition is the sum of two of them.
// Each rank builds the spaces alone, on all the elements: a condition is
// rank-local

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Viscosity mu of the fluid, and second modulus of the solid
constexpr double viscosity = 1.5;

/// @brief First modulus lambda of the solid
constexpr double first_modulus = 2.0;

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Knot vectors of a pressure of degrees 2, 1 and 1 on 4, 2 and 3
///        elements of unequal lengths, the first with a double knot, or the
///        first ones of them. No two end elements have the same length
template<int d> std::array<KnotVector, d> pressure_knots()
{
    const KnotVector knots_0(
        2, {0.0, 0.0, 0.0, 0.2, 0.45, 0.45, 0.6, 1.0, 1.0, 1.0});
    const KnotVector knots_1(1, {0.0, 0.0, 0.3, 1.0, 1.0});
    const KnotVector knots_2(1, {0.0, 0.0, 0.5, 0.75, 1.0, 1.0});

    if constexpr (d == 1) {
        return {knots_0};
    }
    else if constexpr (d == 2) {
        return {knots_0, knots_1};
    }
    else {
        return {knots_0, knots_1, knots_2};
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

/// @brief All the elements of some knot vectors, held by the calling rank
///        alone
template<int d>
CartesianPartition<d> alone(const std::array<KnotVector, d>& knots)
{
    typename CartesianPartition<d>::MultiIndex num_elements;
    typename CartesianPartition<d>::MultiIndex one_rank;

    for (std::size_t k = 0; k < d; ++k) {
        num_elements[k] = knots[k].num_elements();
        one_rank[k] = 1;
    }

    return CartesianPartition<d>(MPI_COMM_SELF, num_elements, one_rank);
}

/// @brief A rule of 4 points per direction, which integrates exactly the
///        products of the functions of the spaces of the tests
template<int d> Quadrature<d> rule()
{
    return Quadrature<d>(in_each_direction<d, GaussLegendre>(GaussLegendre(4)));
}

/// @brief The components of the velocity, each with its flux: component m
///        of the flux of component k is mu (d_m u_k + d_k u_m)
///        - p delta_km, two terms of the velocity, which are the same one
///        when k = m, and then one of the pressure, the field after the
///        components
template<int d> std::vector<ImposedField<d>> velocity()
{
    std::vector<ImposedField<d>> components(static_cast<std::size_t>(d));

    // Loop over the components k of the velocity
    for (int k = 0; k < d; ++k) {
        ImposedField<d>& component = components[static_cast<std::size_t>(k)];
        component.field = k;

        // Loop over the directions m of the flux
        for (int m = 0; m < d; ++m) {
            MixedFluxTerm<d> own{k, {}, viscosity};
            MixedFluxTerm<d> transposed{m, {}, viscosity};
            own.orders[m] = 1;
            transposed.orders[k] = 1;

            std::vector<MixedFluxTerm<d>>& terms =
                component.flux[static_cast<std::size_t>(m)];
            terms = {own, transposed};

            if (k == m) {
                terms.push_back(MixedFluxTerm<d>{d, {}, -1.0});
            }
        }
    }

    return components;
}

/// @brief The components of the displacement of an elastic solid, each with
///        its flux: component m of the flux of component k is
///        mu (d_m u_k + d_k u_m) + lambda delta_km sum_{l} d_l u_l. The flux
///        of a component along its own direction has a term of every other
///        component, and that of another component a term of it
template<int d> std::vector<ImposedField<d>> displacement()
{
    std::vector<ImposedField<d>> components(static_cast<std::size_t>(d));

    // Loop over the components k of the displacement
    for (int k = 0; k < d; ++k) {
        ImposedField<d>& component = components[static_cast<std::size_t>(k)];
        component.field = k;

        // Loop over the directions m of the flux
        for (int m = 0; m < d; ++m) {
            MixedFluxTerm<d> own{k, {}, viscosity};
            MixedFluxTerm<d> transposed{m, {}, viscosity};
            own.orders[m] = 1;
            transposed.orders[k] = 1;

            std::vector<MixedFluxTerm<d>>& terms =
                component.flux[static_cast<std::size_t>(m)];
            terms = {own, transposed};

            // Loop over the components l of the divergence
            for (int l = 0; k == m && l < d; ++l) {
                MixedFluxTerm<d> divergence{l, {}, first_modulus};
                divergence.orders[l] = 1;
                terms.push_back(divergence);
            }
        }
    }

    return components;
}

/// @brief Value to impose on component k at a point of a list, of which
///        each column holds the coordinates of one: no two components alike
double value_at(const Eigen::MatrixXd& points, Eigen::Index q, int k)
{
    double phase = 0.7 * k;

    for (Eigen::Index l = 0; l < points.rows(); ++l) {
        phase += (1.3 + 0.4 * static_cast<double>(l)) * points(l, q);
    }

    return 1.5 + k + std::cos(phase);
}

/// @brief Index in each direction of the elements of a grid that touch a
///        face, with direction 0 fastest
template<int d>
std::vector<std::array<int, d>> elements_on(
    const CartesianPartition<d>& elements, const Face& face)
{
    const auto [begin, end] = elements.owned_box_on(face);
    std::vector<std::array<int, d>> list;
    std::array<int, d> element = begin;
    bool done = false;

    for (std::size_t k = 0; k < d; ++k) {
        done = done || begin[k] >= end[k];
    }

    while (!done) {
        list.push_back(element);

        // The next element: the first direction that has one more
        std::size_t k = 0;

        while (k < d && ++element[k] == end[k]) {
            element[k] = begin[k];
            ++k;
        }

        done = k == d;
    }

    return list;
}

/// @brief First function of each field among those of all the fields
///        active on an element, with the fields one after another, and
///        their number last
template<int d>
std::vector<Eigen::Index> offsets_of(const MixedFunctionSpace<d>& space)
{
    std::vector<Eigen::Index> offsets{0};

    for (int f = 0; f < space.num_fields(); ++f) {
        offsets.push_back(offsets.back() + space.field(f).basis().num_active());
    }

    return offsets;
}

/// @brief Matrix and vector of a condition on the face of each element,
///        with the functions of all the fields: the blocks and the vectors
///        of the condition at the places of their fields. The values to
///        impose on the n-th imposed field are those of its component
template<int d>
void of_condition(const MixedFunctionSpace<d>& space,
                  const MixedNitscheCondition<d>& condition,
                  const std::vector<ImposedField<d>>& imposed,
                  std::vector<Eigen::MatrixXd>& matrices,
                  std::vector<Eigen::VectorXd>& vectors)
{
    const std::vector<Eigen::Index> offsets = offsets_of(space);
    const std::vector<std::array<int, d>> elements =
        elements_on<d>(space.field(0).elements(), condition.face());

    typename MixedNitscheCondition<d>::Workspace workspace;
    std::vector<Eigen::MatrixXd> blocks;
    std::vector<Eigen::VectorXd> parts;
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;

    matrices.assign(elements.size(),
                    Eigen::MatrixXd::Zero(offsets.back(), offsets.back()));
    vectors.assign(elements.size(), Eigen::VectorXd::Zero(offsets.back()));

    // Loop over the elements e on the face
    for (std::size_t e = 0; e < elements.size(); ++e) {
        condition.matrices_on(elements[e], workspace, blocks);
        condition.points_on(elements[e], points);
        values.resize(points.cols(), condition.num_imposed());

        // Loop over the imposed fields, the n-th of the list
        for (std::size_t n = 0; n < imposed.size(); ++n) {
            // Loop over the points q of the face
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, static_cast<Eigen::Index>(n)) =
                    value_at(points, q, imposed[n].field);
            }
        }

        condition.vectors_on(elements[e], values, workspace, parts);

        // Loop over the blocks b of the condition
        for (int b = 0; b < condition.num_blocks(); ++b) {
            const std::array<int, 2> fields = condition.fields_of(b);
            const Eigen::MatrixXd& block = blocks[static_cast<std::size_t>(b)];

            matrices[e].block(offsets[static_cast<std::size_t>(fields[0])],
                              offsets[static_cast<std::size_t>(fields[1])],
                              block.rows(), block.cols()) += block;
        }

        // Loop over the vectors v of the condition
        for (int v = 0; v < condition.num_vectors(); ++v) {
            const Eigen::VectorXd& part = parts[static_cast<std::size_t>(v)];

            vectors[e].segment(
                offsets[static_cast<std::size_t>(condition.field_of(v))],
                part.size()) += part;
        }
    }
}

/// @brief Constant of the penalty of each imposed field on a face: chi by
///        the constant of the normal derivative of the field in its own
///        flux, the sum of those of its terms
template<int d>
std::vector<double> constants_on(const Face& face,
                                 const std::vector<ImposedField<d>>& imposed,
                                 double chi)
{
    const std::size_t m = static_cast<std::size_t>(face.direction);
    std::vector<double> constants;

    // Loop over the imposed fields
    for (const ImposedField<d>& field : imposed) {
        double constant = 0.0;

        // Loop over the terms j of its flux along the normal
        for (const MixedFluxTerm<d>& term : field.flux[m]) {
            std::array<int, d> normal_derivative{};
            normal_derivative[m] = 1;

            if (term.field == field.field && term.orders == normal_derivative) {
                constant += term.constant;
            }
        }

        constants.push_back(chi * constant);
    }

    return constants;
}

/// @brief The same matrix and vector with every term by itself, each a form
///        of its two fields. For the term c D^gamma M_f of the flux of the
///        imposed field k, with s the sign of the side and g_k the values:
///        - the form -s c <D^gamma M_f, N_k>, in the rows of field k and the
///          columns of field f
///        - its adjoint -theta_f s c <M_k, D^gamma N_f>, in the rows of
///          field f and the columns of field k, and the load
///          -theta_f s c <g_k, D^gamma N_f> of field f
///        and for the penalty beta_k = chi_k (p + 1)^2 / h_n, formed here
///        from the knots of field k along the normal, the form
///        beta_k <M_k, N_k> and the load beta_k <g_k, N_k>
template<int d>
void term_by_term(const MixedFunctionSpace<d>& space,
                  const Quadrature<d>& quadrature,
                  const Face& face,
                  const std::vector<ImposedField<d>>& imposed,
                  const std::vector<double>& theta,
                  const std::vector<double>& chi,
                  std::vector<Eigen::MatrixXd>& matrices,
                  std::vector<Eigen::VectorXd>& vectors)
{
    const std::vector<Eigen::Index> offsets = offsets_of(space);
    const std::vector<std::array<int, d>> elements =
        elements_on<d>(space.field(0).elements(), face);
    const std::size_t m = static_cast<std::size_t>(face.direction);
    const double sign = face.side == Side::lower ? -1.0 : 1.0;

    std::array<Eigen::MatrixXd, 3> tables;
    std::array<Eigen::VectorXd, 2> scratch;
    Eigen::MatrixXd block;
    Eigen::VectorXd part;
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    Eigen::MatrixXd ones;

    matrices.assign(elements.size(),
                    Eigen::MatrixXd::Zero(offsets.back(), offsets.back()));
    vectors.assign(elements.size(), Eigen::VectorXd::Zero(offsets.back()));

    // Loop over the imposed fields k, the n-th of the list
    for (std::size_t n = 0; n < imposed.size(); ++n) {
        const int k = imposed[n].field;
        const std::size_t field_k = static_cast<std::size_t>(k);
        const FunctionSpace<d>& imposed_space = space.field(k);

        // The terms of the flux along the normal, and then the penalty as
        // one more term: beta_k M_k, whose form has no adjoint, with the
        // degree and the length of the end element of field k along the
        // normal
        const KnotVector& knot_vector =
            imposed_space.basis().bspline(face.direction).knot_vector();
        const std::size_t end =
            face.side == Side::lower
                ? static_cast<std::size_t>(knot_vector.degree())
                : knot_vector.knots().size()
                      - static_cast<std::size_t>(knot_vector.degree()) - 2;
        const double length =
            knot_vector.knots()[end + 1] - knot_vector.knots()[end];
        const double penalty = chi[n] * (knot_vector.degree() + 1)
                               * (knot_vector.degree() + 1) / length;
        const std::size_t num_terms = imposed[n].flux[m].size();

        // Loop over the terms j of the flux, and the penalty after them
        for (std::size_t j = 0; j <= num_terms; ++j) {
            const bool is_penalty = j == num_terms;

            if (is_penalty && penalty == 0.0) {
                continue;
            }

            const MixedFluxTerm<d> term = is_penalty
                                              ? MixedFluxTerm<d>{k, {}, 0.0}
                                              : imposed[n].flux[m][j];
            const std::size_t field_f = static_cast<std::size_t>(term.field);
            const FunctionSpace<d>& flux_space = space.field(term.field);

            // The penalty has the test function itself in its load, by
            // beta_k, and its form is added once
            const double factor = is_penalty ? penalty : -sign * term.constant;
            const double load_factor =
                is_penalty ? penalty : theta[field_f] * factor;

            const BilinearForm<d> form(
                imposed_space, flux_space, quadrature, face,
                {BilinearTerm<d>{{}, term.orders, factor}});
            const BilinearForm<d> adjoint(
                flux_space, imposed_space, quadrature, face,
                {BilinearTerm<d>{term.orders, {}, load_factor}});
            const LinearForm<d> load(flux_space, quadrature, face,
                                     {LinearTerm<d>{term.orders}});

            // Loop over the elements e on the face
            for (std::size_t e = 0; e < elements.size(); ++e) {
                form.points_on(elements[e], points);
                values.resize(points.cols(), 1);
                ones.setOnes(points.cols(), 1);

                // Loop over the points q of the face
                for (Eigen::Index q = 0; q < points.cols(); ++q) {
                    values(q, 0) = load_factor * value_at(points, q, k);
                }

                form.matrix_on(elements[e], ones, tables, block);
                matrices[e].block(offsets[field_k], offsets[field_f],
                                  block.rows(), block.cols()) += block;

                if (load_factor == 0.0) {
                    continue;
                }

                load.vector_on(elements[e], values, scratch, part);
                vectors[e].segment(offsets[field_f], part.size()) += part;

                if (is_penalty) {
                    continue;
                }

                adjoint.matrix_on(elements[e], ones, tables, block);
                matrices[e].block(offsets[field_f], offsets[field_k],
                                  block.rows(), block.cols()) += block;
            }
        }
    }
}

/// @brief Largest differences between the matrices and between the vectors
///        of a condition on some fields and its terms, each by itself,
///        relative to the largest entries, over the elements of every face
///        of the grid
template<int d>
std::array<double, 2> differences(const std::vector<ImposedField<d>>& imposed,
                                  const std::vector<double>& theta,
                                  double chi)
{
    const std::array<KnotVector, d> knots = pressure_knots<d>();
    const MixedFunctionSpace<d> space(divergence_conforming<d>(knots),
                                      alone<d>(knots));
    const Quadrature<d> quadrature = rule<d>();

    std::vector<Eigen::MatrixXd> matrices;
    std::vector<Eigen::MatrixXd> expected_matrices;
    std::vector<Eigen::VectorXd> vectors;
    std::vector<Eigen::VectorXd> expected_vectors;
    std::array<double, 2> errors{0.0, 0.0};
    std::array<double, 2> scales{0.0, 0.0};
    bool finite = true;

    // Loop over the directions m normal to the faces
    for (int m = 0; m < d; ++m) {
        // Loop over the two sides of direction m
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{m, side};
            const std::vector<double> constants =
                constants_on<d>(face, imposed, chi);
            const MixedNitscheCondition<d> condition(space, quadrature, face,
                                                     imposed, theta, constants);

            of_condition<d>(space, condition, imposed, matrices, vectors);
            term_by_term<d>(space, quadrature, face, imposed, theta, constants,
                            expected_matrices, expected_vectors);

            // Loop over the elements e on the face
            for (std::size_t e = 0; e < matrices.size(); ++e) {
                errors[0] = std::max(
                    errors[0],
                    (matrices[e] - expected_matrices[e]).cwiseAbs().maxCoeff());
                errors[1] = std::max(
                    errors[1],
                    (vectors[e] - expected_vectors[e]).cwiseAbs().maxCoeff());
                scales[0] = std::max(
                    scales[0], expected_matrices[e].cwiseAbs().maxCoeff());
                scales[1] = std::max(scales[1],
                                     expected_vectors[e].cwiseAbs().maxCoeff());
                finite =
                    finite && matrices[e].allFinite() && vectors[e].allFinite();
            }
        }
    }

    // A largest entry skips what is not a number, and terms of no size
    // would hide a difference: a failing value for both
    if (!finite || !(scales[0] > 0.0) || !(scales[1] > 0.0)) {
        return {1.0, 1.0};
    }

    return {errors[0] / scales[0], errors[1] / scales[1]};
}

/// @brief Factors of the fields of a fluid: one for the components of the
///        velocity and one for the pressure
template<int d> std::vector<double> factors(double velocity, double pressure)
{
    std::vector<double> theta(static_cast<std::size_t>(d) + 1, velocity);
    theta.back() = pressure;

    return theta;
}

/// @brief A different factor for each field: 1, 0.4, -0.2 and -0.8
template<int d> std::vector<double> different_factors()
{
    std::vector<double> theta;

    for (int f = 0; f <= d; ++f) {
        theta.push_back(1.0 - 0.6 * f);
    }

    return theta;
}

/// @brief The factors of the tests: the symmetric method with the pressure
///        on the test side and left out of it, the skew-symmetric one,
///        likewise, a different factor for each field, which tells the
///        factor of a field from that of another, and the same with the
///        first field left out of the test side
template<int d> std::vector<std::vector<double>> factor_sets()
{
    std::vector<double> without_first = different_factors<d>();
    without_first.front() = 0.0;

    return {factors<d>(1.0, 1.0),   factors<d>(1.0, 0.0),
            factors<d>(-1.0, 0.0),  factors<d>(-1.0, 1.0),
            different_factors<d>(), without_first};
}

/// @brief Largest entries of M - M^T and of M + M^T, relative to the
///        largest entry of M, over the matrices M of a condition on some
///        fields on the elements of every face of the grid
template<int d>
std::array<double, 2> symmetry_defects(
    const std::vector<ImposedField<d>>& imposed,
    const std::vector<double>& theta,
    double chi)
{
    const std::array<KnotVector, d> knots = pressure_knots<d>();
    const MixedFunctionSpace<d> space(divergence_conforming<d>(knots),
                                      alone<d>(knots));
    const Quadrature<d> quadrature = rule<d>();

    std::vector<Eigen::MatrixXd> matrices;
    std::vector<Eigen::VectorXd> vectors;
    std::array<double, 2> defects{0.0, 0.0};
    double scale = 0.0;
    bool finite = true;

    // Loop over the directions m normal to the faces
    for (int m = 0; m < d; ++m) {
        // Loop over the two sides of direction m
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{m, side};
            const std::vector<double> constants =
                constants_on<d>(face, imposed, chi);
            const MixedNitscheCondition<d> condition(space, quadrature, face,
                                                     imposed, theta, constants);

            of_condition<d>(space, condition, imposed, matrices, vectors);

            // Loop over the elements e on the face
            for (const Eigen::MatrixXd& matrix : matrices) {
                defects[0] = std::max(
                    defects[0],
                    (matrix - matrix.transpose()).cwiseAbs().maxCoeff());
                defects[1] = std::max(
                    defects[1],
                    (matrix + matrix.transpose()).cwiseAbs().maxCoeff());
                scale = std::max(scale, matrix.cwiseAbs().maxCoeff());
                finite = finite && matrix.allFinite();
            }
        }
    }

    // What is not a number, or has no size, fails both
    if (!finite || !(scale > 0.0)) {
        return {1.0, 1.0};
    }

    return {defects[0] / scale, defects[1] / scale};
}

/// @brief Largest entry of B_01 - theta_0 B_10^T, relative to the largest
///        one of B_10, over the elements of the faces normal to direction
///        0, for a condition on component 1 of the velocity alone. On those
///        faces its flux has the term mu d_1 u_0 of component 0: the block
///        B_10 is its consistency term and B_01 its adjoint term, which has
///        the factor of component 0, the field of the term, and not that
///        of component 1. Only the blocks of the condition are read
template<int d> double adjoint_defect(const std::vector<double>& theta)
{
    const std::array<KnotVector, d> knots = pressure_knots<d>();
    const MixedFunctionSpace<d> space(divergence_conforming<d>(knots),
                                      alone<d>(knots));
    const Quadrature<d> quadrature = rule<d>();
    const std::vector<ImposedField<d>> imposed{velocity<d>()[1]};
    const std::vector<double> constants{1.5 * viscosity};

    typename MixedNitscheCondition<d>::Workspace workspace;
    std::vector<Eigen::MatrixXd> blocks;
    double defect = 0.0;
    double scale = 0.0;
    bool finite = true;

    // Loop over the two sides of direction 0
    for (const Side side : {Side::lower, Side::upper}) {
        const Face face{0, side};
        const MixedNitscheCondition<d> condition(space, quadrature, face,
                                                 imposed, theta, constants);
        const std::vector<std::array<int, d>> elements =
            elements_on<d>(space.field(0).elements(), face);

        // The blocks (0, 1) and (1, 0) among those of the condition
        std::size_t adjoint = 0;
        std::size_t consistency = 0;

        for (int b = 0; b < condition.num_blocks(); ++b) {
            if (condition.fields_of(b) == std::array<int, 2>{0, 1}) {
                adjoint = static_cast<std::size_t>(b);
            }

            if (condition.fields_of(b) == std::array<int, 2>{1, 0}) {
                consistency = static_cast<std::size_t>(b);
            }
        }

        // Loop over the elements on the face
        for (const std::array<int, d>& element : elements) {
            condition.matrices_on(element, workspace, blocks);

            defect =
                std::max(defect, (blocks[adjoint]
                                  - theta[0] * blocks[consistency].transpose())
                                     .cwiseAbs()
                                     .maxCoeff());
            scale = std::max(scale, blocks[consistency].cwiseAbs().maxCoeff());
            finite = finite && blocks[adjoint].allFinite()
                     && blocks[consistency].allFinite();
        }
    }

    return finite && scale > 0.0 ? defect / scale : 1.0;
}

/// @brief A field imposed through another one alone: the first field, with
///        a flux that is minus the last field along every direction, as a
///        normal velocity whose conjugate is the pressure
template<int d> std::vector<ImposedField<d>> through_last_field()
{
    ImposedField<d> field{0, {}};

    for (std::size_t m = 0; m < d; ++m) {
        field.flux[m] = {MixedFluxTerm<d>{d, {}, -1.0}};
    }

    return {field};
}

/// @brief Largest differences between the matrix and between the vector of
///        a condition on a space of one field and those of the condition
///        of that field alone, relative to the largest entries, over the
///        elements of every face of the grid. The flux has the normal
///        derivative and, in more than one direction, a derivative along
///        the face
template<int d>
std::array<double, 2> differences_of_one_field(double theta, double chi)
{
    const std::array<KnotVector, d> knots = pressure_knots<d>();
    const MixedFunctionSpace<d> space({knots}, alone<d>(knots));
    const FunctionSpace<d>& field = space.field(0);
    const Quadrature<d> quadrature = rule<d>();

    Flux<d> flux;
    ImposedField<d> imposed{0, {}};

    // Loop over the directions m of the flux
    for (std::size_t m = 0; m < d; ++m) {
        const std::size_t along = (m + 1) % d;
        FluxTerm<d> normal{{}, 1.0 + 0.5 * static_cast<double>(m)};
        FluxTerm<d> tangent{{}, -0.3};
        normal.orders[m] = 1;
        tangent.orders[along] = 1;

        flux[m] = {normal};

        if (d > 1) {
            flux[m].push_back(tangent);
        }

        for (const FluxTerm<d>& term : flux[m]) {
            imposed.flux[m].push_back(
                MixedFluxTerm<d>{0, term.orders, term.constant});
        }
    }

    typename MixedNitscheCondition<d>::Workspace workspace;
    typename NitscheCondition<d>::Workspace expected_workspace;
    std::vector<Eigen::MatrixXd> matrices;
    std::vector<Eigen::VectorXd> vectors;
    Eigen::MatrixXd expected_matrix;
    Eigen::VectorXd expected_vector;
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<double, 2> errors{0.0, 0.0};
    std::array<double, 2> scales{0.0, 0.0};
    bool finite = true;

    // Loop over the directions m normal to the faces
    for (int m = 0; m < d; ++m) {
        // Loop over the two sides of direction m
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{m, side};
            const MixedNitscheCondition<d> condition(
                space, quadrature, face, std::vector<ImposedField<d>>{imposed},
                std::vector<double>{theta}, std::vector<double>{chi});
            const NitscheCondition<d> expected(field, quadrature, face, flux,
                                               theta, chi);

            const std::vector<std::array<int, d>> elements =
                elements_on<d>(field.elements(), face);

            // Loop over the elements on the face
            for (const std::array<int, d>& element : elements) {
                condition.points_on(element, points);
                values.resize(points.cols(), 1);

                // Loop over the points q of the face
                for (Eigen::Index q = 0; q < points.cols(); ++q) {
                    values(q, 0) = value_at(points, q, 0);
                }

                condition.matrices_on(element, workspace, matrices);
                condition.vectors_on(element, values, workspace, vectors);
                expected.matrix_on(element, expected_workspace,
                                   expected_matrix);
                expected.vector_on(element, values, expected_workspace,
                                   expected_vector);

                errors[0] = std::max(
                    errors[0],
                    (matrices[0] - expected_matrix).cwiseAbs().maxCoeff());
                errors[1] = std::max(
                    errors[1],
                    (vectors[0] - expected_vector).cwiseAbs().maxCoeff());
                scales[0] =
                    std::max(scales[0], expected_matrix.cwiseAbs().maxCoeff());
                scales[1] =
                    std::max(scales[1], expected_vector.cwiseAbs().maxCoeff());
                finite =
                    finite && matrices[0].allFinite() && vectors[0].allFinite();
            }
        }
    }

    // What is not a number, or has no size, fails both
    if (!finite || !(scales[0] > 0.0) || !(scales[1] > 0.0)) {
        return {1.0, 1.0};
    }

    return {errors[0] / scales[0], errors[1] / scales[1]};
}

/// @brief Pairs of fields of the blocks of a condition, in its order
template<int d>
std::vector<std::array<int, 2>> blocks_of(
    const MixedNitscheCondition<d>& condition)
{
    std::vector<std::array<int, 2>> blocks;

    for (int b = 0; b < condition.num_blocks(); ++b) {
        blocks.push_back(condition.fields_of(b));
    }

    return blocks;
}

/// @brief Fields of the vectors of a condition, in its order
template<int d>
std::vector<int> vector_fields_of(const MixedNitscheCondition<d>& condition)
{
    std::vector<int> fields;

    for (int v = 0; v < condition.num_vectors(); ++v) {
        fields.push_back(condition.field_of(v));
    }

    return fields;
}

} // namespace

TEST_CASE("The matrices and the vectors of a condition on the velocity of a "
          "fluid are its terms, each by itself",
          "[mixed_nitsche_condition]")
{
    // On every face of the grid, with each set of factors of the tests
    SECTION("In one direction")
    {
        for (const std::vector<double>& theta : factor_sets<1>()) {
            const std::array<double, 2> errors =
                differences<1>(velocity<1>(), theta, 2.0);

            CAPTURE(theta.front(), theta.back(), errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("In two directions")
    {
        for (const std::vector<double>& theta : factor_sets<2>()) {
            const std::array<double, 2> errors =
                differences<2>(velocity<2>(), theta, 2.0);

            CAPTURE(theta.front(), theta.back(), errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("In three directions")
    {
        for (const std::vector<double>& theta : factor_sets<3>()) {
            const std::array<double, 2> errors =
                differences<3>(velocity<3>(), theta, 2.0);

            CAPTURE(theta.front(), theta.back(), errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("Without a penalty, in the skew-symmetric method")
    {
        const std::array<double, 2> errors_2d =
            differences<2>(velocity<2>(), factors<2>(-1.0, 0.0), 0.0);
        const std::array<double, 2> errors_3d =
            differences<3>(velocity<3>(), factors<3>(-1.0, 1.0), 0.0);

        CAPTURE(errors_2d[0], errors_2d[1], errors_3d[0], errors_3d[1]);
        REQUIRE(on_every_rank(errors_2d[0] <= tolerance));
        REQUIRE(on_every_rank(errors_2d[1] <= tolerance));
        REQUIRE(on_every_rank(errors_3d[0] <= tolerance));
        REQUIRE(on_every_rank(errors_3d[1] <= tolerance));
    }
}

TEST_CASE("A block that takes terms of two fluxes is their sum",
          "[mixed_nitsche_condition]")
{
    // The displacement of an elastic solid: on a face, the flux of the
    // normal component has terms of the others, and theirs a term of it, so
    // the block of two components takes the consistency term of one and
    // the adjoint term of the other. A different factor for each field
    // tells them apart
    SECTION("In two directions")
    {
        for (const std::vector<double>& theta : factor_sets<2>()) {
            const std::array<double, 2> errors =
                differences<2>(displacement<2>(), theta, 2.0);

            CAPTURE(theta.front(), theta.back(), errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("In three directions")
    {
        for (const std::vector<double>& theta : factor_sets<3>()) {
            const std::array<double, 2> errors =
                differences<3>(displacement<3>(), theta, 2.0);

            CAPTURE(theta.front(), theta.back(), errors[0], errors[1]);
            REQUIRE(on_every_rank(errors[0] <= tolerance));
            REQUIRE(on_every_rank(errors[1] <= tolerance));
        }
    }

    SECTION("Symmetric with every factor one, antisymmetric with minus one")
    {
        const std::array<double, 2> symmetric =
            symmetry_defects<3>(displacement<3>(), factors<3>(1.0, 1.0), 2.0);
        const std::array<double, 2> skew =
            symmetry_defects<3>(displacement<3>(), factors<3>(-1.0, -1.0), 0.0);

        CAPTURE(symmetric[0], skew[1]);
        REQUIRE(on_every_rank(symmetric[0] <= tolerance));
        REQUIRE(on_every_rank(skew[1] <= tolerance));
        REQUIRE(on_every_rank(symmetric[1] > 1e-3));
        REQUIRE(on_every_rank(skew[0] > 1e-3));
    }
}

TEST_CASE("A condition on some components of the velocity has the terms of "
          "those components alone, with the values of each in its column",
          "[mixed_nitsche_condition]")
{
    SECTION("The second component in two directions")
    {
        const std::array<double, 2> errors =
            differences<2>({velocity<2>()[1]}, different_factors<2>(), 1.5);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
    }

    SECTION("The last and the first components in three directions")
    {
        const std::array<double, 2> errors = differences<3>(
            {velocity<3>()[2], velocity<3>()[0]}, different_factors<3>(), 1.5);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
    }
}

TEST_CASE("The matrix of a condition is symmetric with every factor one, and "
          "antisymmetric with every factor minus one and no penalty",
          "[mixed_nitsche_condition]")
{
    // The adjoint term of every pair of fields is the transpose of its
    // consistency term by the factor of the field, also between two
    // components and with the pressure. With a penalty, or with the
    // pressure left out, the matrix is neither
    SECTION("In two directions")
    {
        const std::array<double, 2> symmetric =
            symmetry_defects<2>(velocity<2>(), factors<2>(1.0, 1.0), 2.0);
        const std::array<double, 2> skew =
            symmetry_defects<2>(velocity<2>(), factors<2>(-1.0, -1.0), 0.0);
        const std::array<double, 2> penalized =
            symmetry_defects<2>(velocity<2>(), factors<2>(-1.0, -1.0), 2.0);
        const std::array<double, 2> pressure_free =
            symmetry_defects<2>(velocity<2>(), factors<2>(1.0, 0.0), 2.0);

        CAPTURE(symmetric[0], skew[1], penalized[1], pressure_free[0]);
        REQUIRE(on_every_rank(symmetric[0] <= tolerance));
        REQUIRE(on_every_rank(skew[1] <= tolerance));
        REQUIRE(on_every_rank(symmetric[1] > 1e-3));
        REQUIRE(on_every_rank(skew[0] > 1e-3));
        REQUIRE(on_every_rank(penalized[1] > 1e-3));
        REQUIRE(on_every_rank(pressure_free[0] > 1e-3));
    }

    SECTION("In three directions")
    {
        const std::array<double, 2> symmetric =
            symmetry_defects<3>(velocity<3>(), factors<3>(1.0, 1.0), 2.0);
        const std::array<double, 2> skew =
            symmetry_defects<3>(velocity<3>(), factors<3>(-1.0, -1.0), 0.0);
        const std::array<double, 2> penalized =
            symmetry_defects<3>(velocity<3>(), factors<3>(-1.0, -1.0), 2.0);
        const std::array<double, 2> pressure_free =
            symmetry_defects<3>(velocity<3>(), factors<3>(1.0, 0.0), 2.0);

        CAPTURE(symmetric[0], skew[1], penalized[1], pressure_free[0]);
        REQUIRE(on_every_rank(symmetric[0] <= tolerance));
        REQUIRE(on_every_rank(skew[1] <= tolerance));
        REQUIRE(on_every_rank(symmetric[1] > 1e-3));
        REQUIRE(on_every_rank(skew[0] > 1e-3));
        REQUIRE(on_every_rank(penalized[1] > 1e-3));
        REQUIRE(on_every_rank(pressure_free[0] > 1e-3));
    }
}

TEST_CASE("The adjoint term of a term of a flux has the factor of the field "
          "of the term",
          "[mixed_nitsche_condition]")
{
    // Component 1 alone, on the faces where its flux has a term of
    // component 0, with different factors for the two: the block of the
    // adjoint term is the transpose of that of the consistency term by the
    // factor of component 0, whichever of the two is -1. Nothing but the
    // blocks of the condition is read
    SECTION("In two directions")
    {
        const double skew_term = adjoint_defect<2>({-1.0, 0.4, 1.0});
        const double skew_field = adjoint_defect<2>({0.4, -1.0, 1.0});

        CAPTURE(skew_term, skew_field);
        REQUIRE(on_every_rank(skew_term <= tolerance));
        REQUIRE(on_every_rank(skew_field <= tolerance));
    }

    SECTION("In three directions")
    {
        const double skew_term = adjoint_defect<3>({-1.0, 0.4, 0.3, 1.0});
        const double skew_field = adjoint_defect<3>({0.4, -1.0, 0.3, 1.0});

        CAPTURE(skew_term, skew_field);
        REQUIRE(on_every_rank(skew_term <= tolerance));
        REQUIRE(on_every_rank(skew_field <= tolerance));
    }
}

TEST_CASE("A field imposed through another field alone needs no penalty, "
          "whatever its own factor",
          "[mixed_nitsche_condition]")
{
    // The flux of the first field has a term of the last one and none of
    // its own, so its own factor multiplies nothing: without a penalty it
    // need not be -1
    SECTION("Its blocks and its vector are those of the two fields")
    {
        const std::array<KnotVector, 2> knots = pressure_knots<2>();
        const MixedFunctionSpace<2> space(divergence_conforming<2>(knots),
                                          alone<2>(knots));
        const MixedNitscheCondition<2> condition(
            space, rule<2>(), Face{0, Side::upper}, through_last_field<2>(),
            std::vector<double>{0.5, 1.0, 0.7}, std::vector<double>{0.0});

        REQUIRE(
            on_every_rank(blocks_of<2>(condition)
                          == std::vector<std::array<int, 2>>{{0, 2}, {2, 0}}));
        REQUIRE(on_every_rank(vector_fields_of<2>(condition)
                              == std::vector<int>{2}));
    }

    SECTION("Its matrices and vectors are its terms, each by itself")
    {
        const std::array<double, 2> errors_2d =
            differences<2>(through_last_field<2>(), {0.5, 1.0, 0.7}, 0.0);
        const std::array<double, 2> errors_3d =
            differences<3>(through_last_field<3>(), {0.5, 1.0, 1.0, -0.7}, 0.0);

        CAPTURE(errors_2d[0], errors_2d[1], errors_3d[0], errors_3d[1]);
        REQUIRE(on_every_rank(errors_2d[0] <= tolerance));
        REQUIRE(on_every_rank(errors_2d[1] <= tolerance));
        REQUIRE(on_every_rank(errors_3d[0] <= tolerance));
        REQUIRE(on_every_rank(errors_3d[1] <= tolerance));
    }
}

TEST_CASE("On a space of one field, a condition is that of the field alone",
          "[mixed_nitsche_condition]")
{
    SECTION("In one direction")
    {
        const std::array<double, 2> errors =
            differences_of_one_field<1>(0.3, 1.2);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
    }

    SECTION("In two directions")
    {
        const std::array<double, 2> errors =
            differences_of_one_field<2>(1.0, 2.0);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
    }

    SECTION("In three directions, without a penalty")
    {
        const std::array<double, 2> errors =
            differences_of_one_field<3>(-1.0, 0.0);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(on_every_rank(errors[0] <= tolerance));
        REQUIRE(on_every_rank(errors[1] <= tolerance));
    }
}

TEST_CASE("The blocks of a condition are the pairs of fields that its terms "
          "couple, each once, and its vectors those of the test side",
          "[mixed_nitsche_condition]")
{
    const std::array<KnotVector, 2> knots = pressure_knots<2>();
    const MixedFunctionSpace<2> space(divergence_conforming<2>(knots),
                                      alone<2>(knots));
    const Quadrature<2> quadrature = rule<2>();
    const std::vector<ImposedField<2>> imposed = velocity<2>();
    const std::vector<double> constants{3.0, 1.5};
    const Face face{0, Side::upper};

    // On a face normal to direction 0, component 0 has terms of its own and
    // of the pressure, field 2, and component 1 terms of its own and of
    // component 0. With the pressure left out of the test side, the block
    // of its rows is not one of the condition, nor has it a vector
    SECTION("With the pressure on the test side")
    {
        const MixedNitscheCondition<2> condition(
            space, quadrature, face, imposed, factors<2>(1.0, 1.0), constants);

        REQUIRE(
            on_every_rank(blocks_of<2>(condition)
                          == std::vector<std::array<int, 2>>{
                              {0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}, {2, 0}}));
        REQUIRE(on_every_rank(vector_fields_of<2>(condition)
                              == std::vector<int>{0, 1, 2}));
        REQUIRE(on_every_rank(condition.num_imposed() == 2));
        REQUIRE(on_every_rank(condition.face().direction == 0));
        REQUIRE(on_every_rank(condition.face().side == Side::upper));
    }

    SECTION("With the pressure left out")
    {
        const MixedNitscheCondition<2> condition(
            space, quadrature, face, imposed, factors<2>(1.0, 0.0), constants);

        REQUIRE(on_every_rank(blocks_of<2>(condition)
                              == std::vector<std::array<int, 2>>{
                                  {0, 0}, {0, 1}, {0, 2}, {1, 0}, {1, 1}}));
        REQUIRE(on_every_rank(vector_fields_of<2>(condition)
                              == std::vector<int>{0, 1}));
    }

    SECTION("With one component imposed, the other left out of the test side")
    {
        // Component 1 alone, with the factor zero for component 0: the
        // block of the rows of component 0 is not one of the condition
        const MixedNitscheCondition<2> condition(
            space, quadrature, face, std::vector<ImposedField<2>>{imposed[1]},
            std::vector<double>{0.0, 1.0, 1.0}, std::vector<double>{1.5});

        REQUIRE(
            on_every_rank(blocks_of<2>(condition)
                          == std::vector<std::array<int, 2>>{{1, 0}, {1, 1}}));
        REQUIRE(on_every_rank(vector_fields_of<2>(condition)
                              == std::vector<int>{1}));
        REQUIRE(on_every_rank(condition.num_imposed() == 1));
    }
}

TEST_CASE("A condition refuses factors, constants, fields and fluxes that "
          "define none",
          "[mixed_nitsche_condition]")
{
    const std::array<KnotVector, 2> knots = pressure_knots<2>();
    const MixedFunctionSpace<2> space(divergence_conforming<2>(knots),
                                      alone<2>(knots));
    const Quadrature<2> quadrature = rule<2>();
    const std::vector<ImposedField<2>> imposed = velocity<2>();
    const std::vector<double> theta = factors<2>(1.0, 1.0);
    const std::vector<double> constants{3.0, 1.5};
    const Face face{0, Side::lower};

    // Every check is on replicated data, so every rank throws alike
    SECTION("No field imposed")
    {
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face,
                                     std::vector<ImposedField<2>>{}, theta,
                                     std::vector<double>{}),
            std::invalid_argument);
    }

    SECTION("Factors that are not one per field, or not in [-1, 1]")
    {
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed,
                                     std::vector<double>{1.0, 1.0}, constants),
            std::invalid_argument);
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(
                              space, quadrature, face, imposed,
                              std::vector<double>{1.0, 1.0, 1.5}, constants),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(
                              space, quadrature, face, imposed,
                              std::vector<double>{1.0, std::nan(""), 1.0},
                              constants),
                          std::invalid_argument);
    }

    SECTION("Constants that are not one per imposed field, or negative")
    {
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   imposed, theta,
                                                   std::vector<double>{3.0}),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed, theta,
                                     std::vector<double>{3.0, 1.5, 1.0}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed, theta,
                                     std::vector<double>{3.0, -1.5}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed, theta,
                                     std::vector<double>{3.0, std::nan("")}),
            std::invalid_argument);
    }

    SECTION("No penalty for a field whose factor is not -1")
    {
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed, theta,
                                     std::vector<double>{3.0, 0.0}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            MixedNitscheCondition<2>(space, quadrature, face, imposed,
                                     std::vector<double>{-1.0, 0.5, 1.0},
                                     std::vector<double>{0.0, 0.0}),
            std::invalid_argument);
        REQUIRE_NOTHROW(
            MixedNitscheCondition<2>(space, quadrature, face, imposed,
                                     std::vector<double>{-1.0, -1.0, 1.0},
                                     std::vector<double>{0.0, 0.0}));
    }

    SECTION("A field that the space lacks, or a field imposed twice")
    {
        std::vector<ImposedField<2>> beyond = imposed;
        std::vector<ImposedField<2>> negative = imposed;
        std::vector<ImposedField<2>> twice = imposed;
        beyond[1].field = 3;
        negative[0].field = -1;
        twice[1].field = 0;

        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   beyond, theta, constants),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   negative, theta, constants),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   twice, theta, constants),
                          std::invalid_argument);
    }

    SECTION("A flux without a term along the face, or with one of a field "
            "that the space lacks")
    {
        std::vector<ImposedField<2>> empty = imposed;
        std::vector<ImposedField<2>> beyond = imposed;
        std::vector<ImposedField<2>> elsewhere = imposed;
        empty[1].flux[0].clear();
        beyond[0].flux[0].back().field = 3;
        elsewhere[0].flux[1].back().field = 3;

        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   empty, theta, constants),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(MixedNitscheCondition<2>(space, quadrature, face,
                                                   beyond, theta, constants),
                          std::invalid_argument);

        // Only the component of a flux along the face is taken
        REQUIRE_NOTHROW(MixedNitscheCondition<2>(space, quadrature, face,
                                                 elsewhere, theta, constants));
    }
}

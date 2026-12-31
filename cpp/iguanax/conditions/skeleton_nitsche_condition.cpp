/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/skeleton_nitsche_condition.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "iguanax/grid/face.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

namespace
{

// The two sides of a face, in the order in which the terms of a mean take
// them: the element before the face, and then the one after it
constexpr std::array<Side, 2> sides{Side::lower, Side::upper};

// The factor theta, after the checks of the arguments of a condition. They
// depend on replicated data alone, so every rank throws alike, and they come
// before any form is tabulated
template<int d>
double checked_theta(const Flux<d>& flux, double theta, double chi)
{
    if (!std::isfinite(theta) || !std::isfinite(chi)) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "theta and chi must be finite");
    }

    // No method has a factor beyond those of the symmetric and the
    // skew-symmetric ones. It also refuses most calls that give the constant
    // in the place of the factor
    if (std::abs(theta) > 1.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "theta must lie in [-1, 1]");
    }

    if (chi < 0.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "chi must not be negative");
    }

    // Without a penalty only the skew-symmetric method is stable
    if (chi == 0.0 && theta != -1.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "chi must be positive unless theta is -1");
    }

    for (const std::vector<FluxTerm<d>>& component : flux) {
        if (component.empty()) {
            throw std::invalid_argument(
                "SkeletonNitscheCondition: "
                "the flux must have a term along every direction");
        }
    }

    return theta;
}

// Terms of the consistency matrix E on the faces normal to a direction: for
// each term of the flux along it, minus its constant by the test function
// and by the derivative of the trial function, each from a side, for the
// four pairs of sides
template<int d>
std::vector<SkeletonBilinearTerm<d>> consistency_terms(
    const std::vector<FluxTerm<d>>& normal_flux)
{
    std::vector<SkeletonBilinearTerm<d>> terms;
    terms.reserve(4 * normal_flux.size());

    // Loop over the terms of the flux
    for (const FluxTerm<d>& term : normal_flux) {
        // Loop over the sides of the test function
        for (const Side test_side : sides) {
            // Loop over the sides of the trial function
            for (const Side trial_side : sides) {
                terms.push_back(SkeletonBilinearTerm<d>{
                    test_side, {}, trial_side, term.orders, -term.constant});
            }
        }
    }

    return terms;
}

// Terms of the penalty matrix J: the constant of the penalty by the two
// functions, each from a side, for the four pairs of sides
template<int d>
std::vector<SkeletonBilinearTerm<d>> penalty_terms(double penalty)
{
    std::vector<SkeletonBilinearTerm<d>> terms;
    terms.reserve(4);

    // Loop over the sides of the test function
    for (const Side test_side : sides) {
        // Loop over the sides of the trial function
        for (const Side trial_side : sides) {
            terms.push_back(SkeletonBilinearTerm<d>{
                test_side, {}, trial_side, {}, penalty});
        }
    }

    return terms;
}

// Terms of the vector: the derivatives of the test function in its flux
// along the normal, from each side, for the adjoint term, unless theta is
// zero, and then the test function itself from each side, for the penalty,
// if there is one
template<int d>
std::vector<SkeletonLinearTerm<d>> vector_terms(
    const std::vector<FluxTerm<d>>& normal_flux, double theta, double penalty)
{
    std::vector<SkeletonLinearTerm<d>> terms;
    terms.reserve(2 * normal_flux.size() + 2);

    if (theta != 0.0) {
        // Loop over the terms of the flux
        for (const FluxTerm<d>& term : normal_flux) {
            // Loop over the sides of the test function
            for (const Side side : sides) {
                terms.push_back(SkeletonLinearTerm<d>{side, term.orders});
            }
        }
    }

    if (penalty > 0.0) {
        for (const Side side : sides) {
            terms.push_back(SkeletonLinearTerm<d>{side, {}});
        }
    }

    return terms;
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
SkeletonNitscheCondition<d>::SkeletonNitscheCondition(
    const FunctionSpace<d>& space,
    const Quadrature<d>& quadrature,
    const Flux<d>& flux,
    double theta,
    double chi)
    : theta_(checked_theta<d>(flux, theta, chi))
{
    const auto [begin, end] = space.elements().owned_box();

    first_element_ = begin;
    consistency_forms_.reserve(d);
    vector_forms_.reserve(d);

    if (chi > 0.0) {
        penalty_forms_.reserve(d);
    }

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::size_t direction = static_cast<std::size_t>(k);
        const std::vector<FluxTerm<d>>& normal_flux = flux[direction];
        const KnotVector& knot_vector = space.basis().bspline(k).knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const int num_active = knot_vector.num_active();

        penalties_[direction] = chi * num_active * num_active;

        // Points of a face: those of the rule in every direction but the
        // normal
        Eigen::Index num_points = 1;

        // Loop over the directions l along the face
        for (int l = 0; l < d; ++l) {
            if (l != k) {
                num_points *= quadrature.rule(l).num_points();
            }
        }

        num_points_[direction] = num_points;

        // Loop over the terms of the flux along the normal
        for (const FluxTerm<d>& term : normal_flux) {
            flux_constants_[direction].push_back(term.constant);
        }

        // Lengths along the direction of the elements of the rank and,
        // where the grid goes on, of the one after the last of them
        const int last = std::min(end[k], knot_vector.num_elements() - 1);

        // Loop over the elements e_k of the direction that the rank reads
        for (int e_k = begin[k]; e_k <= last; ++e_k) {
            const std::size_t span =
                static_cast<std::size_t>(knot_vector.element_span(e_k));

            lengths_[direction].push_back(knots[span + 1] - knots[span]);
        }

        consistency_forms_.emplace_back(space, space, quadrature, k,
                                        consistency_terms<d>(normal_flux));

        if (chi > 0.0) {
            penalty_forms_.emplace_back(
                space, space, quadrature, k,
                penalty_terms<d>(penalties_[direction]));
        }

        vector_forms_.emplace_back(
            space, quadrature, k,
            vector_terms<d>(normal_flux, theta, penalties_[direction]));
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::points_on(int direction,
                                            const MultiIndex& element,
                                            Eigen::MatrixXd& points) const
{
    assert(0 <= direction && direction < d);

    // The forms of a direction have the same points, to the last bit
    vector_forms_[static_cast<std::size_t>(direction)].points_on(element,
                                                                 points);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::matrix_on(int direction,
                                            const MultiIndex& element,
                                            double weight_before,
                                            double weight_after,
                                            Workspace& workspace,
                                            Eigen::MatrixXd& matrix) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);
    const SkeletonBilinearForm<d>& consistency_form = consistency_forms_[k];

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};

    // Coefficient of each term of the consistency form, constant on the
    // face: j by the shares of the sides of its two functions. The terms of
    // a term of the flux follow one another: the pairs of sides, with that
    // of the trial function fastest
    const Eigen::Index num_terms = consistency_form.num_terms();

    workspace.consistency_coefficients.resize(num_points_[k], num_terms);

    // Loop over the terms t of the form
    for (Eigen::Index t = 0; t < num_terms; ++t) {
        const std::size_t test_side = static_cast<std::size_t>(t % 4) / 2;
        const std::size_t trial_side = static_cast<std::size_t>(t % 2);

        workspace.consistency_coefficients.col(t).setConstant(
            jump * shares[test_side] * shares[trial_side]);
    }

    // E + theta E^T: the adjoint term has the functions of the consistency
    // term exchanged, and both are of one space
    consistency_form.matrix_on(element, workspace.consistency_coefficients,
                               workspace.tables, workspace.block);
    matrix = workspace.block + theta_ * workspace.block.transpose();

    if (penalties_[k] > 0.0) {
        // 1 / h: the mean of the inverses of the lengths of the two elements
        // along the normal, with the shares of the mean of a quantity
        const std::size_t e_k =
            static_cast<std::size_t>(element[k] - first_element_[k]);
        const double inverse_length =
            shares[0] / lengths_[k][e_k] + shares[1] / lengths_[k][e_k + 1];
        const double scale = std::abs(jump) * inverse_length;

        workspace.penalty_coefficients.resize(num_points_[k], 4);

        // Loop over the terms t of the form: the pairs of sides
        for (Eigen::Index t = 0; t < 4; ++t) {
            const std::size_t test_side = static_cast<std::size_t>(t) / 2;
            const std::size_t trial_side = static_cast<std::size_t>(t % 2);

            workspace.penalty_coefficients.col(t).setConstant(
                scale * shares[test_side] * shares[trial_side]);
        }

        penalty_forms_[k].matrix_on(element, workspace.penalty_coefficients,
                                    workspace.tables, workspace.block);
        matrix += workspace.block;
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::vector_on(int direction,
                                            const MultiIndex& element,
                                            double weight_before,
                                            double weight_after,
                                            const Eigen::MatrixXd& values,
                                            Workspace& workspace,
                                            Eigen::VectorXd& vector) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);
    const SkeletonLinearForm<d>& form = vector_forms_[k];

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};

    // The source of each term is its factor by the values
    workspace.sources.resize(values.rows(), form.num_terms());

    Eigen::Index t = 0;

    // -theta j <{{F(N)}}, v>: the two sides of each term of the flux
    if (theta_ != 0.0) {
        // Loop over the terms of the flux, by their constants
        for (const double constant : flux_constants_[k]) {
            // Loop over the sides of the test function
            for (const double share : shares) {
                workspace.sources.col(t) =
                    (-theta_ * jump * constant * share) * values.col(0);
                ++t;
            }
        }
    }

    // beta |j| / h <{{N}}, v>: the two sides of the test function
    if (penalties_[k] > 0.0) {
        // 1 / h: the mean of the inverses of the lengths of the two elements
        // along the normal, with the shares of the mean of a quantity
        const std::size_t e_k =
            static_cast<std::size_t>(element[k] - first_element_[k]);
        const double inverse_length =
            shares[0] / lengths_[k][e_k] + shares[1] / lengths_[k][e_k + 1];
        const double scale = penalties_[k] * std::abs(jump) * inverse_length;

        for (const double share : shares) {
            workspace.sources.col(t) = (scale * share) * values.col(0);
            ++t;
        }
    }

    form.vector_on(element, workspace.sources, workspace.vectors, vector);
}

template class SkeletonNitscheCondition<1>;
template class SkeletonNitscheCondition<2>;
template class SkeletonNitscheCondition<3>;

} // namespace iguanax

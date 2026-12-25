/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/nitsche_condition.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/forms/bilinear_term.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

namespace
{

// Penalty beta = chi (p + 1)^2 / h_n of a face of the grid, after the checks
// of the arguments of a condition. They depend on replicated data alone, so
// every rank throws alike, and they come before any form is tabulated
template<int d>
double penalty_on(const TensorBSpline<d>& basis,
                  const Face& face,
                  const Flux<d>& flux,
                  double theta,
                  double chi)
{
    assert(0 <= face.direction && face.direction < d);

    if (!std::isfinite(theta) || !std::isfinite(chi)) {
        throw std::invalid_argument("NitscheCondition: "
                                    "theta and chi must be finite");
    }

    // No method has a factor beyond those of the symmetric and the
    // skew-symmetric ones. It also refuses most calls that give the constant
    // in the place of the factor
    if (std::abs(theta) > 1.0) {
        throw std::invalid_argument("NitscheCondition: "
                                    "theta must lie in [-1, 1]");
    }

    if (chi < 0.0) {
        throw std::invalid_argument("NitscheCondition: "
                                    "chi must not be negative");
    }

    // Without a penalty only the skew-symmetric method is stable
    if (chi == 0.0 && theta != -1.0) {
        throw std::invalid_argument("NitscheCondition: "
                                    "chi must be positive unless theta is -1");
    }

    if (flux[static_cast<std::size_t>(face.direction)].empty()) {
        throw std::invalid_argument(
            "NitscheCondition: "
            "the flux must have a term along the direction of the face");
    }

    // Degree and length along the normal of the elements of the face: the
    // first ones of the direction on the lower side, the last ones on the
    // upper side
    const KnotVector& knot_vector = basis.bspline(face.direction).knot_vector();
    const std::span<const double> knots = knot_vector.knots();
    const int element =
        face.side == Side::lower ? 0 : knot_vector.num_elements() - 1;
    const std::size_t span =
        static_cast<std::size_t>(knot_vector.element_span(element));
    const double length = knots[span + 1] - knots[span];
    const int num_active = knot_vector.degree() + 1;

    return chi * num_active * num_active / length;
}

// Terms of the consistency matrix E: minus the flux of the trial function
// along the outward normal of a face, by the test function
template<int d>
std::vector<BilinearTerm<d>> consistency_terms(const Face& face,
                                               const Flux<d>& flux)
{
    const double sign = face.side == Side::lower ? -1.0 : 1.0;
    const std::vector<FluxTerm<d>>& normal_flux =
        flux[static_cast<std::size_t>(face.direction)];

    std::vector<BilinearTerm<d>> terms;
    terms.reserve(normal_flux.size());

    for (const FluxTerm<d>& term : normal_flux) {
        terms.push_back(
            BilinearTerm<d>{{}, term.orders, -sign * term.constant});
    }

    return terms;
}

// Terms of the vector: the derivatives of the test function in its flux
// along the normal of a face, for the adjoint term, unless theta is zero,
// and then the test function itself, for the penalty, if there is one
template<int d>
std::vector<LinearTerm<d>> vector_terms(const Face& face,
                                        const Flux<d>& flux,
                                        double theta,
                                        double penalty)
{
    const std::vector<FluxTerm<d>>& normal_flux =
        flux[static_cast<std::size_t>(face.direction)];

    std::vector<LinearTerm<d>> terms;
    terms.reserve(normal_flux.size() + 1);

    if (theta != 0.0) {
        for (const FluxTerm<d>& term : normal_flux) {
            terms.push_back(LinearTerm<d>{term.orders});
        }
    }

    if (penalty > 0.0) {
        terms.push_back(LinearTerm<d>{{}});
    }

    return terms;
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
NitscheCondition<d>::NitscheCondition(const FunctionSpace<d>& space,
                                      const Quadrature<d>& quadrature,
                                      const Face& face,
                                      const Flux<d>& flux,
                                      double theta,
                                      double chi)
    : penalty_(penalty_on<d>(space.basis(), face, flux, theta, chi)),
      theta_(theta),
      consistency_form_(
          space, space, quadrature, face, consistency_terms<d>(face, flux)),
      penalty_form_(penalty_ > 0.0 ? std::optional<BilinearForm<d>>(
                                         std::in_place,
                                         space,
                                         space,
                                         quadrature,
                                         face,
                                         std::vector<BilinearTerm<d>>{
                                             BilinearTerm<d>{{}, {}, penalty_}})
                                   : std::nullopt),
      vector_form_(
          space, quadrature, face, vector_terms<d>(face, flux, theta, penalty_))
{
    // Number of points of a face: those of the rule in every direction but
    // the normal
    Eigen::Index num_points = 1;

    for (int l = 0; l < d; ++l) {
        if (l != face.direction) {
            num_points *= quadrature.rule(l).num_points();
        }
    }

    consistency_ones_.setOnes(num_points, consistency_form_.num_terms());

    if (penalty_form_) {
        penalty_ones_.setOnes(num_points, 1);
    }

    // Factors of the values in the sources, in the order of the terms of
    // the vector: -theta <g, F(N)> for each term of the flux, and then
    // beta <g, N>
    const double sign = face.side == Side::lower ? -1.0 : 1.0;
    const std::vector<FluxTerm<d>>& normal_flux =
        flux[static_cast<std::size_t>(face.direction)];

    factors_.reserve(normal_flux.size() + 1);

    if (theta != 0.0) {
        for (const FluxTerm<d>& term : normal_flux) {
            factors_.push_back(-theta * sign * term.constant);
        }
    }

    if (penalty_ > 0.0) {
        factors_.push_back(penalty_);
    }
}

template<int d> requires(d >= 1 && d <= 3)
void NitscheCondition<d>::points_on(const MultiIndex& element,
                                    Eigen::MatrixXd& points) const
{
    // The forms of the condition have the same points, to the last bit
    vector_form_.points_on(element, points);
}

template<int d> requires(d >= 1 && d <= 3)
void NitscheCondition<d>::matrix_on(const MultiIndex& element,
                                    Workspace& workspace,
                                    Eigen::MatrixXd& matrix) const
{
    // E + theta E^T: the adjoint term has the functions of the consistency
    // term exchanged, and both are of one space
    consistency_form_.matrix_on(element, consistency_ones_, workspace.tables,
                                workspace.block);
    matrix = workspace.block + theta_ * workspace.block.transpose();

    if (penalty_form_) {
        penalty_form_->matrix_on(element, penalty_ones_, workspace.tables,
                                 workspace.block);
        matrix += workspace.block;
    }
}

template<int d> requires(d >= 1 && d <= 3)
void NitscheCondition<d>::vector_on(const MultiIndex& element,
                                    const Eigen::MatrixXd& values,
                                    Workspace& workspace,
                                    Eigen::VectorXd& vector) const
{
    const Eigen::Index num_terms = vector_form_.num_terms();

    // The source of each term is its factor by the values
    workspace.sources.resize(values.rows(), num_terms);

    for (Eigen::Index t = 0; t < num_terms; ++t) {
        workspace.sources.col(t) =
            factors_[static_cast<std::size_t>(t)] * values.col(0);
    }

    vector_form_.vector_on(element, workspace.sources, workspace.vectors,
                           vector);
}

template class NitscheCondition<1>;
template class NitscheCondition<2>;
template class NitscheCondition<3>;

} // namespace iguanax

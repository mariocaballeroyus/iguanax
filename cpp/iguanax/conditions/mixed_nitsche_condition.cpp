/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/mixed_nitsche_condition.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "iguanax/forms/bilinear_term.hpp"
#include "iguanax/grid/knot_vector.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
MixedNitscheCondition<d>::MixedNitscheCondition(
    const MixedFunctionSpace<d>& space,
    const Quadrature<d>& quadrature,
    const Face& face,
    std::span<const ImposedField<d>> imposed,
    std::span<const double> theta,
    std::span<const double> chi)
    : face_(face), num_imposed_(static_cast<int>(imposed.size()))
{
    assert(0 <= face.direction && face.direction < d);

    const int num_fields = space.num_fields();
    const std::size_t m = static_cast<std::size_t>(face.direction);

    // The checks depend on replicated data alone, so every rank throws
    // alike, and they come before any form is tabulated
    if (imposed.empty()) {
        throw std::invalid_argument("MixedNitscheCondition: "
                                    "a field must be imposed");
    }

    if (std::ssize(theta) != num_fields) {
        throw std::invalid_argument(
            "MixedNitscheCondition: "
            "theta must have a factor per field of the space");
    }

    // No method has a factor beyond those of the symmetric and the
    // skew-symmetric ones
    for (const double factor : theta) {
        if (!std::isfinite(factor) || std::abs(factor) > 1.0) {
            throw std::invalid_argument(
                "MixedNitscheCondition: "
                "the factors of theta must lie in [-1, 1]");
        }
    }

    if (chi.size() != imposed.size()) {
        throw std::invalid_argument(
            "MixedNitscheCondition: "
            "chi must have a constant per imposed field");
    }

    // Loop over the imposed fields k, the n-th of the list
    for (std::size_t n = 0; n < imposed.size(); ++n) {
        const int k = imposed[n].field;

        if (k < 0 || k >= num_fields) {
            throw std::invalid_argument(
                "MixedNitscheCondition: "
                "an imposed field must be one of the space");
        }

        // Loop over the fields imposed before it
        for (std::size_t before = 0; before < n; ++before) {
            if (imposed[before].field == k) {
                throw std::invalid_argument("MixedNitscheCondition: "
                                            "a field must be imposed once");
            }
        }

        if (!std::isfinite(chi[n]) || chi[n] < 0.0) {
            throw std::invalid_argument(
                "MixedNitscheCondition: "
                "the constants of chi must be finite and not negative");
        }

        if (imposed[n].flux[m].empty()) {
            throw std::invalid_argument(
                "MixedNitscheCondition: "
                "every flux must have a term along the direction of the face");
        }

        bool has_own_term = false;

        // Loop over the terms j of the flux along the normal
        for (const MixedFluxTerm<d>& term : imposed[n].flux[m]) {
            if (term.field < 0 || term.field >= num_fields) {
                throw std::invalid_argument(
                    "MixedNitscheCondition: "
                    "the field of a term of a flux must be one of the space");
            }

            has_own_term = has_own_term || term.field == k;
        }

        // Without a penalty only the skew-symmetric method is stable. The
        // factor of the field multiplies the terms of the field itself in
        // its flux, so a flux without them asks nothing of it
        if (chi[n] == 0.0 && has_own_term
            && theta[static_cast<std::size_t>(k)] != -1.0) {
            throw std::invalid_argument(
                "MixedNitscheCondition: "
                "chi must be positive unless the factor of its field is -1");
        }
    }

    // The pairs of fields that take a matrix and the fields that take a
    // vector, each once and in increasing order. Loop over the imposed
    // fields k, the n-th of the list
    for (std::size_t n = 0; n < imposed.size(); ++n) {
        const int k = imposed[n].field;

        // Loop over the terms j of the flux along the normal
        for (const MixedFluxTerm<d>& term : imposed[n].flux[m]) {
            blocks_.push_back({k, term.field});

            if (theta[static_cast<std::size_t>(term.field)] != 0.0) {
                blocks_.push_back({term.field, k});
                vector_fields_.push_back(term.field);
            }
        }

        if (chi[n] > 0.0) {
            blocks_.push_back({k, k});
            vector_fields_.push_back(k);
        }
    }

    std::ranges::sort(blocks_);
    blocks_.erase(std::ranges::unique(blocks_).begin(), blocks_.end());
    std::ranges::sort(vector_fields_);
    vector_fields_.erase(std::ranges::unique(vector_fields_).begin(),
                         vector_fields_.end());

    for (const std::array<int, 2>& block : blocks_) {
        block_sizes_.push_back({space.field(block[0]).basis().num_active(),
                                space.field(block[1]).basis().num_active()});
    }

    for (const int field : vector_fields_) {
        vector_sizes_.push_back(space.field(field).basis().num_active());
    }

    // Number of points of a face: those of the rule in every direction but
    // the normal
    Eigen::Index num_points = 1;

    for (int l = 0; l < d; ++l) {
        if (l != face.direction) {
            num_points *= quadrature.rule(l).num_points();
        }
    }

    const double sign = face.side == Side::lower ? -1.0 : 1.0;

    // Loop over the imposed fields k, the n-th of the list
    for (std::size_t n = 0; n < imposed.size(); ++n) {
        const int k = imposed[n].field;
        const FunctionSpace<d>& imposed_space = space.field(k);
        const std::vector<MixedFluxTerm<d>>& normal_flux = imposed[n].flux[m];

        // Loop over the fields f of the space, of which those with a term
        // in the flux give a form each
        for (int f = 0; f < num_fields; ++f) {
            // Terms of E_kf: minus the terms of field f in the flux of the
            // trial function along the outward normal, by the test function
            // of field k. The adjoint term has the derivatives of the test
            // function of field f, and the factor -theta_f sign c_j of the
            // values
            const double theta_f = theta[static_cast<std::size_t>(f)];
            std::vector<BilinearTerm<d>> consistency_terms;
            std::vector<LinearTerm<d>> adjoint_terms;
            std::vector<double> factors;

            // Loop over the terms j of the flux along the normal
            for (const MixedFluxTerm<d>& term : normal_flux) {
                if (term.field == f) {
                    consistency_terms.push_back(BilinearTerm<d>{
                        {}, term.orders, -sign * term.constant});
                    adjoint_terms.push_back(LinearTerm<d>{term.orders});
                    factors.push_back(-theta_f * sign * term.constant);
                }
            }

            if (consistency_terms.empty()) {
                continue;
            }

            const std::array<int, 2> pair{k, f};
            const std::array<int, 2> adjoint_pair{f, k};
            const std::size_t block = static_cast<std::size_t>(
                std::ranges::lower_bound(blocks_, pair) - blocks_.begin());

            // Without the adjoint term its block is not used, and may not
            // be one of the condition
            const std::size_t adjoint_block =
                theta_f != 0.0
                    ? static_cast<std::size_t>(
                          std::ranges::lower_bound(blocks_, adjoint_pair)
                          - blocks_.begin())
                    : block;
            const Eigen::Index num_terms = std::ssize(consistency_terms);

            assert(blocks_[block] == pair);
            assert(theta_f == 0.0 || blocks_[adjoint_block] == adjoint_pair);

            consistency_.push_back(Consistency{
                BilinearForm<d>(imposed_space, space.field(f), quadrature, face,
                                std::move(consistency_terms)),
                block, adjoint_block, theta_f,
                Eigen::MatrixXd::Ones(num_points, num_terms)});

            if (theta_f != 0.0) {
                const std::size_t vector = static_cast<std::size_t>(
                    std::ranges::lower_bound(vector_fields_, f)
                    - vector_fields_.begin());

                assert(vector_fields_[vector] == f);

                loads_.push_back(Load{
                    LinearForm<d>(space.field(f), quadrature, face,
                                  std::move(adjoint_terms)),
                    vector, static_cast<Eigen::Index>(n), std::move(factors)});
            }
        }

        if (chi[n] == 0.0) {
            continue;
        }

        // beta_k = chi_k (p + 1)^2 / h_n, with the degree of field k and
        // the length of the elements of the face along the normal: the
        // first ones of the direction on the lower side, the last ones on
        // the upper side
        const KnotVector& knot_vector =
            imposed_space.basis().bspline(face.direction).knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const int element =
            face.side == Side::lower ? 0 : knot_vector.num_elements() - 1;
        const std::size_t span =
            static_cast<std::size_t>(knot_vector.element_span(element));
        const double length = knots[span + 1] - knots[span];
        const int num_active = knot_vector.degree() + 1;
        const double penalty = chi[n] * num_active * num_active / length;

        const std::array<int, 2> pair{k, k};
        const std::size_t block = static_cast<std::size_t>(
            std::ranges::lower_bound(blocks_, pair) - blocks_.begin());
        const std::size_t vector =
            static_cast<std::size_t>(std::ranges::lower_bound(vector_fields_, k)
                                     - vector_fields_.begin());

        assert(blocks_[block] == pair);
        assert(vector_fields_[vector] == k);

        penalties_.push_back(
            Penalty{BilinearForm<d>(imposed_space, imposed_space, quadrature,
                                    face, {BilinearTerm<d>{{}, {}, penalty}}),
                    block, Eigen::MatrixXd::Ones(num_points, 1)});
        loads_.push_back(Load{
            LinearForm<d>(imposed_space, quadrature, face, {LinearTerm<d>{{}}}),
            vector,
            static_cast<Eigen::Index>(n),
            {penalty}});
    }
}

template<int d> requires(d >= 1 && d <= 3)
void MixedNitscheCondition<d>::points_on(const MultiIndex& element,
                                         Eigen::MatrixXd& points) const
{
    // The forms of the condition have the same points, to the last bit
    consistency_.front().form.points_on(element, points);
}

template<int d> requires(d >= 1 && d <= 3)
void MixedNitscheCondition<d>::matrices_on(
    const MultiIndex& element,
    Workspace& workspace,
    std::vector<Eigen::MatrixXd>& matrices) const
{
    matrices.resize(blocks_.size());

    for (std::size_t b = 0; b < blocks_.size(); ++b) {
        matrices[b].setZero(block_sizes_[b][0], block_sizes_[b][1]);
    }

    // Each form has scratch memory of its own, which then keeps its size
    // from one face to the next: the forms are of fields of different sizes
    const std::size_t num_consistency = consistency_.size();

    workspace.tables.resize(num_consistency + penalties_.size());
    workspace.blocks.resize(num_consistency + penalties_.size());

    // E_kf to the block (k, f) and theta_f E_kf^T to the block (f, k): the
    // adjoint term has the functions of the consistency term exchanged
    for (std::size_t form = 0; form < num_consistency; ++form) {
        const Consistency& terms = consistency_[form];
        Eigen::MatrixXd& block = workspace.blocks[form];

        terms.form.matrix_on(element, terms.ones, workspace.tables[form],
                             block);
        matrices[terms.block] += block;

        if (terms.theta != 0.0) {
            matrices[terms.adjoint_block] += terms.theta * block.transpose();
        }
    }

    for (std::size_t form = 0; form < penalties_.size(); ++form) {
        const Penalty& penalty = penalties_[form];
        Eigen::MatrixXd& block = workspace.blocks[num_consistency + form];

        penalty.form.matrix_on(element, penalty.ones,
                               workspace.tables[num_consistency + form], block);
        matrices[penalty.block] += block;
    }
}

template<int d> requires(d >= 1 && d <= 3)
void MixedNitscheCondition<d>::vectors_on(
    const MultiIndex& element,
    const Eigen::MatrixXd& values,
    Workspace& workspace,
    std::vector<Eigen::VectorXd>& vectors) const
{
    assert(values.cols() == num_imposed_);

    vectors.resize(vector_fields_.size());

    for (std::size_t v = 0; v < vector_fields_.size(); ++v) {
        vectors[v].setZero(vector_sizes_[v]);
    }

    // Each form has scratch memory of its own, as those of the matrix
    workspace.sources.resize(loads_.size());
    workspace.vectors.resize(loads_.size());
    workspace.parts.resize(loads_.size());

    // Loop over the forms of the vector
    for (std::size_t form = 0; form < loads_.size(); ++form) {
        const Load& load = loads_[form];
        const Eigen::Index num_terms = load.form.num_terms();
        Eigen::MatrixXd& sources = workspace.sources[form];
        Eigen::VectorXd& part = workspace.parts[form];

        // The source of each term is its factor by the values of its
        // imposed field
        sources.resize(values.rows(), num_terms);

        // Loop over the terms t of the form
        for (Eigen::Index t = 0; t < num_terms; ++t) {
            sources.col(t) = load.factors[static_cast<std::size_t>(t)]
                             * values.col(load.imposed);
        }

        load.form.vector_on(element, sources, workspace.vectors[form], part);
        vectors[load.vector] += part;
    }
}

template class MixedNitscheCondition<1>;
template class MixedNitscheCondition<2>;
template class MixedNitscheCondition<3>;

} // namespace iguanax

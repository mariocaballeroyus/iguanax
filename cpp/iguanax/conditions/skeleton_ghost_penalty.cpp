/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/skeleton_ghost_penalty.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"
#include "iguanax/basis/bspline_table.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/grid/knot_vector.hpp"
#include "iguanax/quadrature/gauss_legendre.hpp"
#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
SkeletonGhostPenalty<d>::SkeletonGhostPenalty(const FunctionSpace<d>& space,
                                              const Quadrature<d>& quadrature,
                                              double kappa)
{
    // The constant is the same on every rank, so that all of them throw
    // alike, before anything is tabulated
    if (!std::isfinite(kappa) || kappa <= 0.0) {
        throw std::invalid_argument("SkeletonGhostPenalty: "
                                    "kappa must be positive and finite");
    }

    const auto [begin, end] = space.elements().owned_box();

    first_element_ = begin;

    // Loop over the directions k, each integrated on its own
    for (int k = 0; k < d; ++k) {
        const std::size_t direction = static_cast<std::size_t>(k);
        const BSpline& basis = space.basis().bspline(k);
        const KnotVector& knot_vector = basis.knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const int degree = knot_vector.degree();
        const Eigen::Index num_active = knot_vector.num_active();

        num_active_[direction] = num_active;

        // Mass matrices of the elements of the rank, which a face takes
        // along the directions other than its normal: in one direction
        // there is none
        if constexpr (d > 1) {
            const GaussLegendre& rule = quadrature.rule(k);
            const std::span<const double> weights = rule.weights();
            const std::size_t mass_size =
                static_cast<std::size_t>(num_active * num_active);

            // Functions of each element at its points
            const BSplineTable values(basis, begin[k], end[k], rule.points(),
                                      1);

            masses_[direction].resize(
                static_cast<std::size_t>(end[k] - begin[k]) * mass_size);

            // Weights of the points of an element, reused by every one
            Eigen::VectorXd mapped(rule.num_points());

            double* mass = masses_[direction].data();

            // Loop over the elements e_k of the rank
            for (int e_k = begin[k]; e_k < end[k]; ++e_k) {
                // The element has the length h = t_{s+1} - t_s
                const int span = knot_vector.element_span(e_k);
                const double h = knots[span + 1] - knots[span];

                // Loop over the points q, each with the weight h w_q on
                // the element
                for (int q = 0; q < rule.num_points(); ++q) {
                    mapped[q] = h * weights[q];
                }

                // M_k[r, s] = sum_{q} N_r(u_q) h w_q N_s(u_q)
                Eigen::Map<Eigen::MatrixXd>(mass, num_active, num_active)
                    .noalias() = values.factor_on(e_k, 0) * mapped.asDiagonal()
                                 * values.factor_on(e_k, 0).transpose();

                mass += mass_size;
            }
        }

        // Faces of the rank normal to the direction: one after each of its
        // elements that has an element after it, which may be of the next
        // rank
        const typename CartesianPartition<d>::Box faces =
            space.elements().owned_box_before(k);

        // Derivatives of every order at the knot of each face, from the
        // element before it and from the one after it
        const BSplineTable before(basis, faces.begin[k], faces.end[k],
                                  Side::upper, degree + 1);
        const BSplineTable after(basis, faces.begin[k] + 1, faces.end[k] + 1,
                                 Side::lower, degree + 1);

        const std::size_t num_faces =
            static_cast<std::size_t>(faces.end[k] - faces.begin[k]);

        num_across_[direction].reserve(num_faces);
        jump_begin_[direction].reserve(num_faces);

        // Jump of a derivative of every function of a face, reused by every
        // order and face
        Eigen::VectorXd jump;

        // Loop over the faces, each after an element e_k of the rank
        for (int e_k = faces.begin[k]; e_k < faces.end[k]; ++e_k) {
            // The element after a knot of multiplicity r has r functions
            // that the one before has not: the face has p_k + 1 + r
            const int multiplicity = knot_vector.first_active(e_k + 1)
                                     - knot_vector.first_active(e_k);
            const Eigen::Index num_across = num_active + multiplicity;
            const std::size_t jump_begin = jumps_[direction].size();

            num_across_[direction].push_back(num_across);
            jump_begin_[direction].push_back(jump_begin);
            jumps_[direction].resize(
                jump_begin + static_cast<std::size_t>(num_across * num_across),
                0.0);

            Eigen::Map<Eigen::MatrixXd> jumps(
                jumps_[direction].data() + jump_begin, num_across, num_across);

            // Length h: the mean of the lengths of the two elements
            const int span = knot_vector.element_span(e_k);
            const int next = knot_vector.element_span(e_k + 1);
            const double length = 0.5
                                  * ((knots[span + 1] - knots[span])
                                     + (knots[next + 1] - knots[next]));

            double factorial = 1.0;

            // Loop over the orders l up to the degree, each with its
            // factorial: those from p_k - r + 1 jump at the knot
            for (int l = 0; l <= degree; ++l) {
                if (l > 1) {
                    factorial *= l;
                }

                if (l < degree - multiplicity + 1) {
                    continue;
                }

                // [[D^l N]] of every function of the face: those of the
                // element after are its last ones, and those of the element
                // before its first ones
                jump.setZero(num_across);
                jump.tail(num_active) += after.factor_on(e_k + 1, l);
                jump.head(num_active) -= before.factor_on(e_k, l);

                // J_k += kappa_l h^(2l - 1) [[D^l N]] [[D^l N]]^T
                const double scale = kappa
                                     / (factorial * factorial * (2 * l + 1))
                                     * std::pow(length, 2 * l - 1);

                jumps.noalias() += scale * jump * jump.transpose();
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> SkeletonGhostPenalty<d>::factor_on(
    int direction, int normal, int element) const noexcept
{
    const std::size_t l = static_cast<std::size_t>(direction);
    const std::size_t e = static_cast<std::size_t>(element - first_element_[l]);

    // Along the normal, the matrix of the jumps of the face after the
    // element
    if (direction == normal) {
        return {jumps_[l].data() + jump_begin_[l][e], num_across_[l][e],
                num_across_[l][e]};
    }

    // Along the face, the mass matrix of the element: they follow one
    // another
    const Eigen::Index size = num_active_[l] * num_active_[l];

    return {masses_[l].data() + static_cast<Eigen::Index>(e) * size,
            num_active_[l], num_active_[l]};
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonGhostPenalty<d>::matrix_on(int direction,
                                        const MultiIndex& element,
                                        Eigen::MatrixXd& matrix) const
{
    assert(0 <= direction && direction < d);

    // A_{d-1} x ... x A_0, with the matrix of the jumps along the normal
    // and the mass matrix of the element along every other direction
    if constexpr (d == 1) {
        kronecker_product<1>({factor_on(0, direction, element[0])}, matrix);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({factor_on(0, direction, element[0]),
                              factor_on(1, direction, element[1])},
                             matrix);
    }
    else {
        kronecker_product<3>({factor_on(0, direction, element[0]),
                              factor_on(1, direction, element[1]),
                              factor_on(2, direction, element[2])},
                             matrix);
    }
}

template class SkeletonGhostPenalty<1>;
template class SkeletonGhostPenalty<2>;
template class SkeletonGhostPenalty<3>;

} // namespace iguanax

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/skeleton_ghost_penalty.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "iguanax/grid/face.hpp"
#include "iguanax/grid/knot_vector.hpp"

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
    forms_.reserve(d);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::size_t direction = static_cast<std::size_t>(k);
        const KnotVector& knot_vector = space.basis().bspline(k).knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const int num_elements = knot_vector.num_elements();
        const int degree = knot_vector.degree();

        degrees_[direction] = degree;

        // Points of a face: those of the rule in every direction but the
        // normal
        Eigen::Index num_points = 1;

        // Loop over the directions m along the face
        for (int m = 0; m < d; ++m) {
            if (m != k) {
                num_points *= quadrature.rule(m).num_points();
            }
        }

        num_points_[direction] = num_points;

        // Lengths along the direction of the elements of the rank and,
        // where the grid goes on, of the one after the last of them. And
        // the multiplicity of the knot after each of them that has an
        // element after it: the element after a knot of multiplicity r has
        // r functions that the one before has not
        const int last = std::min(end[k], num_elements - 1);
        int largest_multiplicity = 1;

        // Loop over the elements e_k of the direction that the rank reads
        for (int e_k = begin[k]; e_k <= last; ++e_k) {
            const std::size_t span =
                static_cast<std::size_t>(knot_vector.element_span(e_k));

            lengths_[direction].push_back(knots[span + 1] - knots[span]);

            if (e_k < last) {
                const int multiplicity = knot_vector.first_active(e_k + 1)
                                         - knot_vector.first_active(e_k);

                multiplicities_[direction].push_back(multiplicity);
                largest_multiplicity =
                    std::max(largest_multiplicity, multiplicity);
            }
        }

        // The derivatives of the orders from p_k - r + 1 jump at a knot of
        // multiplicity r, so the form holds every order from the lowest
        // that jumps at a knot of the faces of the rank
        const int lowest = degree - largest_multiplicity + 1;

        lowest_orders_[direction] = lowest;

        // Terms of the form: for each order l, the constant kappa_l by the
        // jumps of the derivatives of order l of the two functions along
        // the normal, as the four pairs of their sides. A jump is the
        // function of the element after less that of the element before,
        // so two functions of one side have the sign plus, and two of
        // other sides the sign minus
        std::vector<SkeletonBilinearTerm<d>> terms;
        terms.reserve(4 * static_cast<std::size_t>(degree - lowest + 1));

        double factorial = 1.0;

        // Loop over the orders l up to the degree, each with its factorial:
        // the form holds those from the lowest one
        for (int l = 0; l <= degree; ++l) {
            if (l > 1) {
                factorial *= l;
            }

            if (l < lowest) {
                continue;
            }

            const double constant =
                kappa / (factorial * factorial * (2 * l + 1));
            std::array<int, d> orders{};

            orders[direction] = l;

            terms.push_back(SkeletonBilinearTerm<d>{
                Side::lower, orders, Side::lower, orders, constant});
            terms.push_back(SkeletonBilinearTerm<d>{
                Side::lower, orders, Side::upper, orders, -constant});
            terms.push_back(SkeletonBilinearTerm<d>{
                Side::upper, orders, Side::lower, orders, -constant});
            terms.push_back(SkeletonBilinearTerm<d>{
                Side::upper, orders, Side::upper, orders, constant});
        }

        forms_.emplace_back(space, space, quadrature, k, std::move(terms));
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonGhostPenalty<d>::matrix_on(int direction,
                                        const MultiIndex& element,
                                        Workspace& workspace,
                                        Eigen::MatrixXd& matrix) const
{
    assert(0 <= direction && direction < d);

    const std::size_t k = static_cast<std::size_t>(direction);
    const std::size_t e_k =
        static_cast<std::size_t>(element[k] - first_element_[k]);

    // Length h: the mean of the lengths of the two elements along the
    // normal. And the lowest order that jumps at the knot of the face,
    // from its multiplicity
    const double length = 0.5 * (lengths_[k][e_k] + lengths_[k][e_k + 1]);
    const int lowest_jumping = degrees_[k] - multiplicities_[k][e_k] + 1;
    const int num_orders = degrees_[k] - lowest_orders_[k] + 1;

    workspace.coefficients.resize(num_points_[k], 4 * num_orders);

    // Loop over the orders l that the form holds, four terms each
    for (int l = lowest_orders_[k]; l <= degrees_[k]; ++l) {
        // h^(2l - 1) where the order jumps at the knot of the face, and
        // zero where its derivative is continuous there
        const double scale =
            l >= lowest_jumping ? std::pow(length, 2 * l - 1) : 0.0;

        workspace.coefficients.middleCols(4 * (l - lowest_orders_[k]), 4)
            .setConstant(scale);
    }

    forms_[k].matrix_on(element, workspace.coefficients, workspace.tables,
                        matrix);
}

template class SkeletonGhostPenalty<1>;
template class SkeletonGhostPenalty<2>;
template class SkeletonGhostPenalty<3>;

} // namespace iguanax

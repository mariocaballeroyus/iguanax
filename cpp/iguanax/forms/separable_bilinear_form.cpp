/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/forms/separable_bilinear_form.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"
#include "iguanax/basis/bspline_table.hpp"
#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

namespace
{

// Largest number of functions active on an element in one direction, which
// bounds the integrals of a direction copied to the stack
constexpr int max_functions = BSpline::max_degree + 1;

} // namespace

template<int d> requires(d >= 1 && d <= 3)
SeparableBilinearForm<d>::SeparableBilinearForm(
    const TensorBSpline<d>& test,
    const TensorBSpline<d>& trial,
    const MultiIndex& begin,
    const MultiIndex& end,
    const Quadrature<d>& quadrature,
    std::vector<BilinearTerm<d>> terms)
    : terms_(std::move(terms)), begin_(begin), num_orders_(1)
{
    assert(!terms_.empty());

    // Loop over the terms of the form, to hold one order more than their
    // largest
    for (const BilinearTerm<d>& term : terms_) {
        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            assert(term.test_orders[k] >= 0 && term.trial_orders[k] >= 0);

            num_orders_ = std::max({num_orders_, term.test_orders[k] + 1,
                                    term.trial_orders[k] + 1});
        }
    }

    const std::size_t num_pairs =
        static_cast<std::size_t>(num_orders_) * num_orders_;

    // Loop over the directions k, each integrated on its own
    for (int k = 0; k < d; ++k) {
        const BSpline& test_k = test.bspline(k);
        const BSpline& trial_k = trial.bspline(k);
        const KnotVector& knot_vector = test_k.knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const GaussLegendre& rule = quadrature.rule(k);
        const std::span<const double> weights = rule.weights();

        assert(trial_k.knot_vector().num_elements()
               == knot_vector.num_elements());
        assert(0 <= begin[k] && begin[k] <= end[k]
               && end[k] <= knot_vector.num_elements());

        num_test_[k] = knot_vector.num_active();
        num_trial_[k] = trial_k.knot_vector().num_active();

        // Derivatives of both bases at the points of the rule on each
        // element
        const BSplineTable test_table(test_k, begin[k], end[k], rule.points(),
                                      num_orders_);
        const BSplineTable trial_table(trial_k, begin[k], end[k], rule.points(),
                                       num_orders_);

        const std::size_t num_elements =
            static_cast<std::size_t>(end[k] - begin[k]);
        const std::size_t matrix_size =
            static_cast<std::size_t>(num_test_[k] * num_trial_[k]);

        integrals_[k].resize(num_elements * num_pairs * matrix_size);

        // Weights of the points of an element, reused by every one
        Eigen::VectorXd mapped(rule.num_points());

        double* matrix = integrals_[k].data();

        // Loop over the elements e of the direction
        for (int e = begin[k]; e < end[k]; ++e) {
            // The element has the length h = t_{s+1} - t_s
            const int span = knot_vector.element_span(e);
            const double h = knots[span + 1] - knots[span];

            // Loop over the points q, each with the weight h w_q on the
            // element
            for (int q = 0; q < rule.num_points(); ++q) {
                mapped[q] = h * weights[q];
            }

            // Loop over the orders alpha of the test functions
            for (int alpha = 0; alpha < num_orders_; ++alpha) {
                // Loop over the orders beta of the trial functions
                for (int beta = 0; beta < num_orders_; ++beta) {
                    // A_k[r, s] = sum_{q} D^alpha N_r(u_q) h w_q
                    //             D^beta M_s(u_q)
                    Eigen::Map<Eigen::MatrixXd>(matrix, num_test_[k],
                                                num_trial_[k])
                        .noalias() =
                        test_table.factor_on(e, alpha) * mapped.asDiagonal()
                        * trial_table.factor_on(e, beta).transpose();

                    matrix += matrix_size;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> SeparableBilinearForm<d>::integrals_on(
    int direction, int element, int test_order, int trial_order) const noexcept
{
    // The matrices follow one another: the trial orders of a test order,
    // the test orders of an element, then those of the next element
    const Eigen::Index pair =
        static_cast<Eigen::Index>(test_order) * num_orders_ + trial_order;
    const Eigen::Index matrix =
        static_cast<Eigen::Index>(element - begin_[direction]) * num_orders_
            * num_orders_
        + pair;
    const Eigen::Index size = num_test_[direction] * num_trial_[direction];

    return {integrals_[direction].data() + matrix * size, num_test_[direction],
            num_trial_[direction]};
}

template<int d> requires(d >= 1 && d <= 3)
void SeparableBilinearForm<d>::matrix_on(const MultiIndex& element,
                                         Eigen::MatrixXd& workspace,
                                         Eigen::MatrixXd& matrix) const
{
    std::array<double, max_functions * max_functions> storage;

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const std::array<int, d>& beta = terms_[t].trial_orders;

        // The coefficient goes into a copy of the integrals of the last
        // direction, c A_{d-1}, so that the product needs no further pass
        const Eigen::Map<const Eigen::MatrixXd> last =
            integrals_on(d - 1, element[d - 1], alpha[d - 1], beta[d - 1]);
        Eigen::Map<Eigen::MatrixXd> scaled(storage.data(), last.rows(),
                                           last.cols());
        scaled = terms_[t].coefficient * last;

        // The first term is written to the matrix and the others to the
        // workspace, from where they are added
        Eigen::MatrixXd& product = t == 0 ? matrix : workspace;

        // c A_{d-1} x ... x A_0, with the integrals A_k of the orders alpha_k
        // and beta_k on the element of direction k
        if constexpr (d == 1) {
            kronecker_product<1>({scaled}, product);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>(
                {integrals_on(0, element[0], alpha[0], beta[0]), scaled},
                product);
        }
        else {
            kronecker_product<3>(
                {integrals_on(0, element[0], alpha[0], beta[0]),
                 integrals_on(1, element[1], alpha[1], beta[1]), scaled},
                product);
        }

        if (t != 0) {
            matrix += workspace;
        }
    }
}

template class SeparableBilinearForm<1>;
template class SeparableBilinearForm<2>;
template class SeparableBilinearForm<3>;

} // namespace iguanax

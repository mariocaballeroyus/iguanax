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
#include <stdexcept>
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
    : terms_(std::move(terms)),
      begin_(begin),
      num_orders_(1),
      num_trial_functions_(1)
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
        const KnotVector& trial_knot_vector = trial_k.knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const GaussLegendre& rule = quadrature.rule(k);
        const std::span<const double> weights = rule.weights();

        assert(trial_knot_vector.num_elements() == knot_vector.num_elements());
        assert(0 <= begin[k] && begin[k] <= end[k]
               && end[k] <= knot_vector.num_elements());

        num_test_[k] = knot_vector.num_active();
        num_trial_[k] = trial_knot_vector.num_active();
        num_trial_functions_ *= trial_knot_vector.num_functions();

        // Test functions active on the box, from the first one active on
        // its first element to the last one active on its last element, and
        // the elements of their supports, which are the ones integrated. An
        // empty box has no functions
        int first_function = 0;
        int end_function = 0;
        int first_element = begin[k];
        int end_element = end[k];

        if (begin[k] < end[k]) {
            first_function = knot_vector.first_active(begin[k]);
            end_function = knot_vector.element_span(end[k] - 1) + 1;
            first_element = knot_vector.first_element(first_function);
            end_element = knot_vector.last_element(end_function - 1) + 1;
        }

        begin_[k] = first_element;
        first_function_[k] = first_function;

        // Derivatives of both bases at the points of the rule on each
        // element
        const BSplineTable test_table(test_k, first_element, end_element,
                                      rule.points(), num_orders_);
        const BSplineTable trial_table(trial_k, first_element, end_element,
                                       rule.points(), num_orders_);

        const std::size_t num_elements =
            static_cast<std::size_t>(end_element - first_element);
        const std::size_t matrix_size =
            static_cast<std::size_t>(num_test_[k] * num_trial_[k]);

        integrals_[k].resize(num_elements * num_pairs * matrix_size);

        // Weights of the points of an element, reused by every one
        Eigen::VectorXd mapped(rule.num_points());

        double* matrix = integrals_[k].data();

        // Loop over the elements e integrated
        for (int e = first_element; e < end_element; ++e) {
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

        // Stencil of each test function active on the box: the trial
        // functions from the first one active on the first element of its
        // support to the last one active on its last element
        const std::size_t num_functions =
            static_cast<std::size_t>(end_function - first_function);

        stencil_width_[k].resize(num_functions);
        max_width_[k] = 0;

        for (int i = first_function; i < end_function; ++i) {
            const int first =
                trial_knot_vector.first_active(knot_vector.first_element(i));
            const int last =
                trial_knot_vector.element_span(knot_vector.last_element(i));

            stencil_width_[k][i - first_function] = last - first + 1;
            max_width_[k] = std::max(max_width_[k], last - first + 1);
        }

        const std::size_t max_width = static_cast<std::size_t>(max_width_[k]);

        row_integrals_[k].assign(num_functions * num_pairs * max_width, 0.0);

        double* row = row_integrals_[k].data();

        // Loop over the test functions i active on the box
        for (int i = first_function; i < end_function; ++i) {
            const int first_of_support = knot_vector.first_element(i);
            const int last_of_support = knot_vector.last_element(i);
            const int first_column =
                trial_knot_vector.first_active(first_of_support);

            // Loop over the elements e of the support of the function
            for (int e = first_of_support; e <= last_of_support; ++e) {
                // Row of the function in the integrals of the element, and
                // place in its stencil of the first trial function active
                // on the element
                const int r = i - knot_vector.first_active(e);
                const int first_s =
                    trial_knot_vector.first_active(e) - first_column;

                double* of_pair = row;

                // Loop over the orders alpha of the test function
                for (int alpha = 0; alpha < num_orders_; ++alpha) {
                    // Loop over the orders beta of the trial functions
                    for (int beta = 0; beta < num_orders_; ++beta) {
                        const Eigen::Map<const Eigen::MatrixXd> on_element =
                            integrals_on(k, e, alpha, beta);

                        // Loop over the trial functions s active on the
                        // element: G_k[i, j] = sum_{e} A_k[r, s]
                        for (int s = 0; s < num_trial_[k]; ++s) {
                            of_pair[first_s + s] += on_element(r, s);
                        }

                        of_pair += max_width;
                    }
                }
            }

            row += num_pairs * max_width;
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
SeparableBilinearForm<d>::SeparableBilinearForm(
    const FunctionSpace<d>& test,
    const FunctionSpace<d>& trial,
    const Quadrature<d>& quadrature,
    std::vector<BilinearTerm<d>> terms)
    // The spaces are compared inside the arguments, before the constructor
    // on a box integrates anything
    : SeparableBilinearForm(
          test.has_elements_of(trial)
              ? test.basis()
              : throw std::invalid_argument(
                    "SeparableBilinearForm: "
                    "the two spaces must have the same elements"),
          trial.basis(),
          test.elements().owned_box().begin,
          test.elements().owned_box().end,
          quadrature,
          std::move(terms))
{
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
const double* SeparableBilinearForm<d>::row_integrals_of(
    int direction, int function, int test_order, int trial_order) const noexcept
{
    // The integrals follow one another: the trial orders of a test order,
    // the test orders of a function, then those of the next function
    const std::size_t pair =
        static_cast<std::size_t>(test_order) * num_orders_ + trial_order;
    const std::size_t row =
        static_cast<std::size_t>(function - first_function_[direction])
            * num_orders_ * num_orders_
        + pair;

    return row_integrals_[direction].data() + row * max_width_[direction];
}

template<int d> requires(d >= 1 && d <= 3)
void SeparableBilinearForm<d>::matrix_on(const MultiIndex& element,
                                         Eigen::MatrixXd& matrix) const
{
    std::array<double, max_functions * max_functions> storage;

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const std::array<int, d>& beta = terms_[t].trial_orders;

        // The constant goes into a copy of the integrals of the last
        // direction, c A_{d-1}, so that the product needs no further pass
        const Eigen::Map<const Eigen::MatrixXd> last =
            integrals_on(d - 1, element[d - 1], alpha[d - 1], beta[d - 1]);
        Eigen::Map<Eigen::MatrixXd> scaled(storage.data(), last.rows(),
                                           last.cols());
        scaled = terms_[t].constant * last;

        // c A_{d-1} x ... x A_0, with the integrals A_k of the orders alpha_k
        // and beta_k on the element of direction k. The first term is
        // written to the matrix, which takes its size from it, and the
        // others are added to the matrix in place
        if constexpr (d == 1) {
            const FactorViews<1> factors{scaled};

            if (t == 0) {
                kronecker_product<1>(factors, matrix);
            }
            else {
                add_kronecker_product<1>(factors, matrix);
            }
        }
        else if constexpr (d == 2) {
            const FactorViews<2> factors{
                integrals_on(0, element[0], alpha[0], beta[0]), scaled};

            if (t == 0) {
                kronecker_product<2>(factors, matrix);
            }
            else {
                add_kronecker_product<2>(factors, matrix);
            }
        }
        else {
            const FactorViews<3> factors{
                integrals_on(0, element[0], alpha[0], beta[0]),
                integrals_on(1, element[1], alpha[1], beta[1]), scaled};

            if (t == 0) {
                kronecker_product<3>(factors, matrix);
            }
            else {
                add_kronecker_product<3>(factors, matrix);
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SeparableBilinearForm<d>::row_of(const MultiIndex& function,
                                      std::vector<double>& values) const
{
    // Number w_k of trial functions of the stencil in each direction
    std::array<int, d> width;
    std::size_t size = 1;

    for (int k = 0; k < d; ++k) {
        width[k] = stencil_width_[k][function[k] - first_function_[k]];
        size *= width[k];
    }

    values.resize(size);

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const std::array<int, d>& beta = terms_[t].trial_orders;
        const double c = terms_[t].constant;

        // Integrals G_0[i_0, .] of direction 0 over the support, by the
        // trial functions of the stencil
        const double* const g_0 =
            row_integrals_of(0, function[0], alpha[0], beta[0]);

        // The first term is written to the row and the others are added
        double* value = values.data();

        if constexpr (d == 1) {
            // Loop over the trial functions s_0 of the stencil
            if (t == 0) {
                for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                    value[s_0] = c * g_0[s_0];
                }
            }
            else {
                for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                    value[s_0] += c * g_0[s_0];
                }
            }
        }
        else if constexpr (d == 2) {
            const double* const g_1 =
                row_integrals_of(1, function[1], alpha[1], beta[1]);

            // Loop over the trial functions s_1 of the stencil in direction 1
            for (int s_1 = 0; s_1 < width[1]; ++s_1) {
                const double c_1 = c * g_1[s_1];

                // Loop over the trial functions s_0 of the stencil in
                // direction 0
                if (t == 0) {
                    for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                        value[s_0] = c_1 * g_0[s_0];
                    }
                }
                else {
                    for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                        value[s_0] += c_1 * g_0[s_0];
                    }
                }

                value += width[0];
            }
        }
        else {
            const double* const g_1 =
                row_integrals_of(1, function[1], alpha[1], beta[1]);
            const double* const g_2 =
                row_integrals_of(2, function[2], alpha[2], beta[2]);

            // Loop over the trial functions s_2 of the stencil in direction 2
            for (int s_2 = 0; s_2 < width[2]; ++s_2) {
                const double c_2 = c * g_2[s_2];

                // Loop over the trial functions s_1 of the stencil in
                // direction 1
                for (int s_1 = 0; s_1 < width[1]; ++s_1) {
                    const double c_1 = c_2 * g_1[s_1];

                    // Loop over the trial functions s_0 of the stencil in
                    // direction 0
                    if (t == 0) {
                        for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                            value[s_0] = c_1 * g_0[s_0];
                        }
                    }
                    else {
                        for (int s_0 = 0; s_0 < width[0]; ++s_0) {
                            value[s_0] += c_1 * g_0[s_0];
                        }
                    }

                    value += width[0];
                }
            }
        }
    }
}

template class SeparableBilinearForm<1>;
template class SeparableBilinearForm<2>;
template class SeparableBilinearForm<3>;

} // namespace iguanax

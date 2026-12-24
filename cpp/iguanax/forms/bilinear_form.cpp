/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/forms/bilinear_form.hpp"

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

// Largest number of entries of an operand that a product of matrices of
// Eigen packs on the stack: beyond it, the product allocates at every call
constexpr Eigen::Index max_packed =
    static_cast<Eigen::Index>(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double));

} // namespace

template<int d> requires(d >= 1 && d <= 3)
BilinearForm<d>::BilinearForm(const TensorBSpline<d>& test,
                              const TensorBSpline<d>& trial,
                              const MultiIndex& begin,
                              const MultiIndex& end,
                              const Quadrature<d>& quadrature,
                              const Face& face,
                              std::vector<BilinearTerm<d>> terms)
    : terms_(std::move(terms)), face_(face), begin_(begin), num_orders_(1)
{
    assert(!terms_.empty());
    assert(0 <= face_.direction && face_.direction < d);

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

    // Numbers of test and of trial functions active on an element
    Eigen::Index num_test = 1;
    Eigen::Index num_trial = 1;

    // Loop over the directions k, each tabulated on its own
    for (int k = 0; k < d; ++k) {
        const BSpline& test_k = test.bspline(k);
        const BSpline& trial_k = trial.bspline(k);
        const KnotVector& knot_vector = test_k.knot_vector();
        const KnotVector& trial_knot_vector = trial_k.knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const GaussLegendre& rule = quadrature.rule(k);
        const std::span<const double> reference = rule.points();
        const std::span<const double> weights = rule.weights();

        assert(trial_knot_vector.num_elements() == knot_vector.num_elements());
        assert(0 <= begin[k] && begin[k] <= end[k]
               && end[k] <= knot_vector.num_elements());

        // Along the normal to the face the rule of the direction gives way
        // to one point of weight one: the end of the element on the side
        // of the face
        const bool normal = k == face_.direction;
        const int num_points = normal ? 1 : rule.num_points();

        num_test_[k] = knot_vector.num_active();
        num_trial_[k] = trial_knot_vector.num_active();
        num_points_[k] = num_points;
        num_test *= num_test_[k];
        num_trial *= num_trial_[k];

        // Derivatives of both bases at those points on each element
        const BSplineTable test_table =
            normal ? BSplineTable(test_k, begin[k], end[k], face_.side,
                                  num_orders_)
                   : BSplineTable(test_k, begin[k], end[k], reference,
                                  num_orders_);
        const BSplineTable trial_table =
            normal ? BSplineTable(trial_k, begin[k], end[k], face_.side,
                                  num_orders_)
                   : BSplineTable(trial_k, begin[k], end[k], reference,
                                  num_orders_);

        const std::size_t num_elements =
            static_cast<std::size_t>(end[k] - begin[k]);
        const std::size_t num_orders = static_cast<std::size_t>(num_orders_);
        const std::size_t test_size = static_cast<std::size_t>(num_test_[k])
                                      * static_cast<std::size_t>(num_points);
        const std::size_t trial_size = static_cast<std::size_t>(num_trial_[k])
                                       * static_cast<std::size_t>(num_points);

        test_factors_[k].resize(num_elements * num_orders * test_size);
        trial_factors_[k].resize(num_elements * num_orders * trial_size);
        coordinates_[k].resize(num_elements
                               * static_cast<std::size_t>(num_points));

        // Weights of the points of an element, reused by every one
        Eigen::VectorXd mapped(num_points);

        double* test_factor = test_factors_[k].data();
        double* trial_factor = trial_factors_[k].data();
        double* coordinate = coordinates_[k].data();

        // Loop over the elements e of the box
        for (int e = begin[k]; e < end[k]; ++e) {
            // The element starts at a = t_s with the length
            // h = t_{s+1} - t_s
            const int span = knot_vector.element_span(e);
            const double a = knots[span];
            const double h = knots[span + 1] - a;

            if (normal) {
                // The point is the knot itself, as the tables take it,
                // and no length is integrated across the face
                coordinate[0] =
                    knots[face_.side == Side::lower ? span : span + 1];
                mapped[0] = 1.0;
            }
            else {
                // Loop over the points q, each at u_q = a + h x_q with the
                // weight v_q = h w_q on the element
                for (int q = 0; q < num_points; ++q) {
                    coordinate[q] = a + h * reference[q];
                    mapped[q] = h * weights[q];
                }
            }

            coordinate += num_points;

            // Loop over the orders of the derivatives of both bases
            for (int order = 0; order < num_orders_; ++order) {
                // F_k[r, q] = v_q D^alpha N_r(u_q), with the weights
                Eigen::Map<Eigen::MatrixXd>(test_factor, num_test_[k],
                                            num_points_[k])
                    .noalias() =
                    test_table.factor_on(e, order) * mapped.asDiagonal();

                // G_k[s, q] = D^beta M_s(u_q), without them
                std::copy_n(trial_table.factor_on(e, order).data(), trial_size,
                            trial_factor);

                test_factor += test_size;
                trial_factor += trial_size;
            }
        }
    }

    // Eigen packs each operand of a product in a buffer of its own, of
    // num_test and of num_trial entries per point. A product of the tables
    // takes as many points as keep both on the stack, and one at least
    points_per_product_ =
        std::max<Eigen::Index>(1, max_packed / std::max(num_test, num_trial));
}

template<int d> requires(d >= 1 && d <= 3)
BilinearForm<d>::BilinearForm(const FunctionSpace<d>& test,
                              const FunctionSpace<d>& trial,
                              const Quadrature<d>& quadrature,
                              const Face& face,
                              std::vector<BilinearTerm<d>> terms)
    // The spaces are compared inside the arguments, before the constructor
    // on a box tabulates anything
    : BilinearForm(test.has_elements_of(trial)
                       ? test.basis()
                       : throw std::invalid_argument(
                             "BilinearForm: "
                             "the two spaces must have the same elements"),
                   trial.basis(),
                   test.elements().owned_box_on(face).begin,
                   test.elements().owned_box_on(face).end,
                   quadrature,
                   face,
                   std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> BilinearForm<d>::test_factor_on(
    int direction, int element, int order) const noexcept
{
    // The matrices follow one another: the orders of an element, then those
    // of the next element
    const Eigen::Index matrix =
        static_cast<Eigen::Index>(element - begin_[direction]) * num_orders_
        + order;
    const Eigen::Index size = num_test_[direction] * num_points_[direction];

    return {test_factors_[direction].data() + matrix * size,
            num_test_[direction], num_points_[direction]};
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> BilinearForm<d>::trial_factor_on(
    int direction, int element, int order) const noexcept
{
    const Eigen::Index matrix =
        static_cast<Eigen::Index>(element - begin_[direction]) * num_orders_
        + order;
    const Eigen::Index size = num_trial_[direction] * num_points_[direction];

    return {trial_factors_[direction].data() + matrix * size,
            num_trial_[direction], num_points_[direction]};
}

template<int d> requires(d >= 1 && d <= 3)
void BilinearForm<d>::points_on(const MultiIndex& element,
                                Eigen::MatrixXd& points) const
{
    // Coordinates u_0 of the points of the face in direction 0
    const Eigen::Index n_0 = num_points_[0];
    const double* const u_0 =
        coordinates_[0].data() + (element[0] - begin_[0]) * n_0;

    if constexpr (d == 1) {
        points.resize(1, n_0);

        for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
            points(0, q_0) = u_0[q_0];
        }
    }
    else if constexpr (d == 2) {
        const Eigen::Index n_1 = num_points_[1];
        const double* const u_1 =
            coordinates_[1].data() + (element[1] - begin_[1]) * n_1;

        points.resize(2, n_0 * n_1);

        Eigen::Index q = 0;

        // Loop over the points q_1 of direction 1
        for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
            // Loop over the points q_0 of direction 0
            for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                points(0, q) = u_0[q_0];
                points(1, q) = u_1[q_1];
                ++q;
            }
        }
    }
    else {
        const Eigen::Index n_1 = num_points_[1];
        const Eigen::Index n_2 = num_points_[2];
        const double* const u_1 =
            coordinates_[1].data() + (element[1] - begin_[1]) * n_1;
        const double* const u_2 =
            coordinates_[2].data() + (element[2] - begin_[2]) * n_2;

        points.resize(3, n_0 * n_1 * n_2);

        Eigen::Index q = 0;

        // Loop over the points q_2 of direction 2
        for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
            // Loop over the points q_1 of direction 1
            for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
                // Loop over the points q_0 of direction 0
                for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                    points(0, q) = u_0[q_0];
                    points(1, q) = u_1[q_1];
                    points(2, q) = u_2[q_2];
                    ++q;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void BilinearForm<d>::matrix_on(const MultiIndex& element,
                                const Eigen::MatrixXd& values,
                                std::array<Eigen::MatrixXd, 3>& workspace,
                                Eigen::MatrixXd& matrix) const
{
    // Tables T and U of the test and trial functions at the points of the
    // face, and U with the constant and the coefficient of a term
    Eigen::MatrixXd& test_table = workspace[0];
    Eigen::MatrixXd& trial_table = workspace[1];
    Eigen::MatrixXd& scaled = workspace[2];

    assert(values.cols() == num_terms());

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const std::array<int, d>& beta = terms_[t].trial_orders;

        // T = F_{d-1} x ... x F_0 and U = G_{d-1} x ... x G_0, of the
        // orders of the term
        if constexpr (d == 1) {
            kronecker_product<1>({test_factor_on(0, element[0], alpha[0])},
                                 test_table);
            kronecker_product<1>({trial_factor_on(0, element[0], beta[0])},
                                 trial_table);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>({test_factor_on(0, element[0], alpha[0]),
                                  test_factor_on(1, element[1], alpha[1])},
                                 test_table);
            kronecker_product<2>({trial_factor_on(0, element[0], beta[0]),
                                  trial_factor_on(1, element[1], beta[1])},
                                 trial_table);
        }
        else {
            kronecker_product<3>({test_factor_on(0, element[0], alpha[0]),
                                  test_factor_on(1, element[1], alpha[1]),
                                  test_factor_on(2, element[2], alpha[2])},
                                 test_table);
            kronecker_product<3>({trial_factor_on(0, element[0], beta[0]),
                                  trial_factor_on(1, element[1], beta[1]),
                                  trial_factor_on(2, element[2], beta[2])},
                                 trial_table);
        }

        const Eigen::Index num_points = trial_table.cols();
        const double c = terms_[t].constant;
        const Eigen::Index term = static_cast<Eigen::Index>(t);

        assert(values.rows() == num_points);

        scaled.resize(trial_table.rows(), num_points);

        // Loop over the points q of the face: column q of c U diag(kappa)
        for (Eigen::Index q = 0; q < num_points; ++q) {
            scaled.col(q) = (c * values(q, term)) * trial_table.col(q);
        }

        // The first term starts the matrix, and the others add to it
        if (t == 0) {
            matrix.setZero(test_table.rows(), trial_table.rows());
        }

        // A += T (c U diag(kappa))^T. Loop over the blocks of points, each
        // from its first point q, which keep the product off the heap
        for (Eigen::Index q = 0; q < num_points; q += points_per_product_) {
            const Eigen::Index n =
                std::min(points_per_product_, num_points - q);

            matrix.noalias() += test_table.middleCols(q, n)
                                * scaled.middleCols(q, n).transpose();
        }
    }
}

template class BilinearForm<1>;
template class BilinearForm<2>;
template class BilinearForm<3>;

} // namespace iguanax

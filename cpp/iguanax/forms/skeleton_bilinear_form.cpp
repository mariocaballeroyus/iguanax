/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/forms/skeleton_bilinear_form.hpp"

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
SkeletonBilinearForm<d>::SkeletonBilinearForm(
    const TensorBSpline<d>& test,
    const TensorBSpline<d>& trial,
    const MultiIndex& begin,
    const MultiIndex& end,
    const Quadrature<d>& quadrature,
    int direction,
    std::vector<SkeletonBilinearTerm<d>> terms)
    : terms_(std::move(terms)),
      direction_(direction),
      begin_(begin),
      num_orders_(1)
{
    assert(!terms_.empty());
    assert(0 <= direction_ && direction_ < d);

    // Loop over the terms of the form, to hold one order more than their
    // largest
    for (const SkeletonBilinearTerm<d>& term : terms_) {
        // Loop over the directions l
        for (int l = 0; l < d; ++l) {
            assert(term.test_orders[l] >= 0 && term.trial_orders[l] >= 0);

            num_orders_ = std::max({num_orders_, term.test_orders[l] + 1,
                                    term.trial_orders[l] + 1});
        }
    }

    const std::size_t num_orders = static_cast<std::size_t>(num_orders_);

    // Largest numbers of test and of trial functions of a face
    Eigen::Index largest_num_test = 1;
    Eigen::Index largest_num_trial = 1;

    // Loop over the directions l, each tabulated on its own
    for (int l = 0; l < d; ++l) {
        const BSpline& test_l = test.bspline(l);
        const BSpline& trial_l = trial.bspline(l);
        const KnotVector& knot_vector = test_l.knot_vector();
        const KnotVector& trial_knot_vector = trial_l.knot_vector();
        const std::span<const double> knots = knot_vector.knots();

        assert(trial_knot_vector.num_elements() == knot_vector.num_elements());
        assert(0 <= begin[l] && begin[l] <= end[l]
               && end[l] <= knot_vector.num_elements());

        const std::size_t num_elements =
            static_cast<std::size_t>(end[l] - begin[l]);

        num_test_[l] = knot_vector.num_active();
        num_trial_[l] = trial_knot_vector.num_active();

        if (l == direction_) {
            assert(end[l] < knot_vector.num_elements());

            // Along the normal to the faces the rule gives way to one
            // point of weight one: the knot between the two elements, at
            // which each basis is tabulated from both. The knot is the
            // upper end of the element before the face, on its lower side,
            // and the lower end of the element after it, on its upper side
            num_points_[l] = 1;

            const BSplineTable test_before(test_l, begin[l], end[l],
                                           Side::upper, num_orders_);
            const BSplineTable test_after(test_l, begin[l] + 1, end[l] + 1,
                                          Side::lower, num_orders_);
            const BSplineTable trial_before(trial_l, begin[l], end[l],
                                            Side::upper, num_orders_);
            const BSplineTable trial_after(trial_l, begin[l] + 1, end[l] + 1,
                                           Side::lower, num_orders_);

            // The element after a face starts as many functions later as
            // the knot of the face has multiplicity: the functions that it
            // alone has. So each face has its own number of functions, and
            // its factors their own place
            test_face_begin_.resize(num_elements + 1);
            trial_face_begin_.resize(num_elements + 1);
            coordinates_[l].resize(num_elements);

            Eigen::Index largest_test_across = num_test_[l];
            Eigen::Index largest_trial_across = num_trial_[l];
            std::size_t test_size = 0;
            std::size_t trial_size = 0;

            // Loop over the faces, each after an element e of the box
            for (int e = begin[l]; e < end[l]; ++e) {
                const std::size_t face = static_cast<std::size_t>(e - begin[l]);
                const Eigen::Index test_across =
                    num_test_[l] + knot_vector.first_active(e + 1)
                    - knot_vector.first_active(e);
                const Eigen::Index trial_across =
                    num_trial_[l] + trial_knot_vector.first_active(e + 1)
                    - trial_knot_vector.first_active(e);

                // Two sides of one column per order
                test_face_begin_[face] = test_size;
                trial_face_begin_[face] = trial_size;
                test_size +=
                    2 * num_orders * static_cast<std::size_t>(test_across);
                trial_size +=
                    2 * num_orders * static_cast<std::size_t>(trial_across);

                largest_test_across =
                    std::max(largest_test_across, test_across);
                largest_trial_across =
                    std::max(largest_trial_across, trial_across);
            }

            test_face_begin_[num_elements] = test_size;
            trial_face_begin_[num_elements] = trial_size;
            test_factors_[l].assign(test_size, 0.0);
            trial_factors_[l].assign(trial_size, 0.0);
            largest_num_test *= largest_test_across;
            largest_num_trial *= largest_trial_across;

            // Loop over the faces, each after an element e of the box
            for (int e = begin[l]; e < end[l]; ++e) {
                const std::size_t face = static_cast<std::size_t>(e - begin[l]);
                const Eigen::Index test_new = knot_vector.first_active(e + 1)
                                              - knot_vector.first_active(e);
                const Eigen::Index trial_new =
                    trial_knot_vector.first_active(e + 1)
                    - trial_knot_vector.first_active(e);
                const Eigen::Index test_across = num_test_[l] + test_new;
                const Eigen::Index trial_across = num_trial_[l] + trial_new;

                // The point is the knot at which the element ends, as the
                // tables take it
                coordinates_[l][face] = knots[knot_vector.element_span(e) + 1];

                double* test_factor =
                    test_factors_[l].data() + test_face_begin_[face];
                double* trial_factor =
                    trial_factors_[l].data() + trial_face_begin_[face];

                // Loop over the orders on the lower side: the functions of
                // the element before come first, and zeros are left for
                // those that the element after alone has
                for (int order = 0; order < num_orders_; ++order) {
                    std::copy_n(test_before.factor_on(e, order).data(),
                                num_test_[l], test_factor);
                    std::copy_n(trial_before.factor_on(e, order).data(),
                                num_trial_[l], trial_factor);

                    test_factor += test_across;
                    trial_factor += trial_across;
                }

                // Loop over the orders on the upper side: zeros are left
                // for the functions that the element before alone has, and
                // those of the element after follow
                for (int order = 0; order < num_orders_; ++order) {
                    std::copy_n(test_after.factor_on(e + 1, order).data(),
                                num_test_[l], test_factor + test_new);
                    std::copy_n(trial_after.factor_on(e + 1, order).data(),
                                num_trial_[l], trial_factor + trial_new);

                    test_factor += test_across;
                    trial_factor += trial_across;
                }
            }
        }
        else {
            const GaussLegendre& rule = quadrature.rule(l);
            const std::span<const double> reference = rule.points();
            const std::span<const double> weights = rule.weights();
            const int num_points = rule.num_points();

            num_points_[l] = num_points;
            largest_num_test *= num_test_[l];
            largest_num_trial *= num_trial_[l];

            // Derivatives of both bases at the points of each element
            const BSplineTable test_table(test_l, begin[l], end[l], reference,
                                          num_orders_);
            const BSplineTable trial_table(trial_l, begin[l], end[l], reference,
                                           num_orders_);

            const std::size_t test_size =
                static_cast<std::size_t>(num_test_[l])
                * static_cast<std::size_t>(num_points);
            const std::size_t trial_size =
                static_cast<std::size_t>(num_trial_[l])
                * static_cast<std::size_t>(num_points);

            test_factors_[l].resize(num_elements * num_orders * test_size);
            trial_factors_[l].resize(num_elements * num_orders * trial_size);
            coordinates_[l].resize(num_elements
                                   * static_cast<std::size_t>(num_points));

            // Weights of the points of an element, reused by every one
            Eigen::VectorXd mapped(num_points);

            double* test_factor = test_factors_[l].data();
            double* trial_factor = trial_factors_[l].data();
            double* coordinate = coordinates_[l].data();

            // Loop over the elements e of the box
            for (int e = begin[l]; e < end[l]; ++e) {
                // The element starts at a = t_s with the length
                // h = t_{s+1} - t_s
                const int span = knot_vector.element_span(e);
                const double a = knots[span];
                const double h = knots[span + 1] - a;

                // Loop over the points q, each at u_q = a + h x_q with the
                // weight v_q = h w_q on the element
                for (int q = 0; q < num_points; ++q) {
                    coordinate[q] = a + h * reference[q];
                    mapped[q] = h * weights[q];
                }

                coordinate += num_points;

                // Loop over the orders of the derivatives of both bases
                for (int order = 0; order < num_orders_; ++order) {
                    // F_l[r, q] = v_q D^alpha N_r(u_q), with the weights
                    Eigen::Map<Eigen::MatrixXd>(test_factor, num_test_[l],
                                                num_points_[l])
                        .noalias() =
                        test_table.factor_on(e, order) * mapped.asDiagonal();

                    // G_l[s, q] = D^beta M_s(u_q), without them
                    std::copy_n(trial_table.factor_on(e, order).data(),
                                trial_size, trial_factor);

                    test_factor += test_size;
                    trial_factor += trial_size;
                }
            }
        }
    }

    // Eigen packs each operand of a product in a buffer of its own, of
    // num_test and of num_trial entries per point. A product of the tables
    // takes as many points as keep both on the stack, and one at least
    points_per_product_ = std::max<Eigen::Index>(
        1, max_packed / std::max(largest_num_test, largest_num_trial));
}

template<int d> requires(d >= 1 && d <= 3)
SkeletonBilinearForm<d>::SkeletonBilinearForm(
    const FunctionSpace<d>& test,
    const FunctionSpace<d>& trial,
    const Quadrature<d>& quadrature,
    int direction,
    std::vector<SkeletonBilinearTerm<d>> terms)
    // The spaces are compared inside the arguments, before the constructor
    // on a box tabulates anything
    : SkeletonBilinearForm(
          test.has_elements_of(trial)
              ? test.basis()
              : throw std::invalid_argument(
                    "SkeletonBilinearForm: "
                    "the two spaces must have the same elements"),
          trial.basis(),
          test.elements().owned_box_before(direction).begin,
          test.elements().owned_box_before(direction).end,
          quadrature,
          direction,
          std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> SkeletonBilinearForm<d>::test_factor_on(
    int direction, int element, Side side, int order) const noexcept
{
    if (direction == direction_) {
        // The columns of a face follow one another: the orders of the
        // lower side, then those of the upper side
        const std::size_t face =
            static_cast<std::size_t>(element - begin_[direction]);
        const std::size_t first = test_face_begin_[face];
        const std::size_t num_columns =
            2 * static_cast<std::size_t>(num_orders_);
        const std::size_t size =
            (test_face_begin_[face + 1] - first) / num_columns;
        const std::size_t column =
            static_cast<std::size_t>(side == Side::lower ? 0 : num_orders_)
            + static_cast<std::size_t>(order);

        return {test_factors_[direction].data() + first + column * size,
                static_cast<Eigen::Index>(size), 1};
    }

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
Eigen::Map<const Eigen::MatrixXd> SkeletonBilinearForm<d>::trial_factor_on(
    int direction, int element, Side side, int order) const noexcept
{
    if (direction == direction_) {
        const std::size_t face =
            static_cast<std::size_t>(element - begin_[direction]);
        const std::size_t first = trial_face_begin_[face];
        const std::size_t num_columns =
            2 * static_cast<std::size_t>(num_orders_);
        const std::size_t size =
            (trial_face_begin_[face + 1] - first) / num_columns;
        const std::size_t column =
            static_cast<std::size_t>(side == Side::lower ? 0 : num_orders_)
            + static_cast<std::size_t>(order);

        return {trial_factors_[direction].data() + first + column * size,
                static_cast<Eigen::Index>(size), 1};
    }

    const Eigen::Index matrix =
        static_cast<Eigen::Index>(element - begin_[direction]) * num_orders_
        + order;
    const Eigen::Index size = num_trial_[direction] * num_points_[direction];

    return {trial_factors_[direction].data() + matrix * size,
            num_trial_[direction], num_points_[direction]};
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonBilinearForm<d>::points_on(const MultiIndex& element,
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
void SkeletonBilinearForm<d>::matrix_on(
    const MultiIndex& element,
    const Eigen::MatrixXd& values,
    std::array<Eigen::MatrixXd, 3>& workspace,
    Eigen::MatrixXd& matrix) const
{
    // Tables T and U of the test and trial functions of the face at its
    // points, and U with the constant and the coefficient of a term
    Eigen::MatrixXd& test_table = workspace[0];
    Eigen::MatrixXd& trial_table = workspace[1];
    Eigen::MatrixXd& scaled = workspace[2];

    assert(values.cols() == num_terms());

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const std::array<int, d>& beta = terms_[t].trial_orders;
        const Side test_side = terms_[t].test_side;
        const Side trial_side = terms_[t].trial_side;

        // T = F_{d-1} x ... x F_0 and U = G_{d-1} x ... x G_0, of the
        // orders and the sides of the term
        if constexpr (d == 1) {
            kronecker_product<1>(
                {test_factor_on(0, element[0], test_side, alpha[0])},
                test_table);
            kronecker_product<1>(
                {trial_factor_on(0, element[0], trial_side, beta[0])},
                trial_table);
        }
        else if constexpr (d == 2) {
            kronecker_product<2>(
                {test_factor_on(0, element[0], test_side, alpha[0]),
                 test_factor_on(1, element[1], test_side, alpha[1])},
                test_table);
            kronecker_product<2>(
                {trial_factor_on(0, element[0], trial_side, beta[0]),
                 trial_factor_on(1, element[1], trial_side, beta[1])},
                trial_table);
        }
        else {
            kronecker_product<3>(
                {test_factor_on(0, element[0], test_side, alpha[0]),
                 test_factor_on(1, element[1], test_side, alpha[1]),
                 test_factor_on(2, element[2], test_side, alpha[2])},
                test_table);
            kronecker_product<3>(
                {trial_factor_on(0, element[0], trial_side, beta[0]),
                 trial_factor_on(1, element[1], trial_side, beta[1]),
                 trial_factor_on(2, element[2], trial_side, beta[2])},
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

template class SkeletonBilinearForm<1>;
template class SkeletonBilinearForm<2>;
template class SkeletonBilinearForm<3>;

} // namespace iguanax

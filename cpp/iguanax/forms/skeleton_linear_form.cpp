/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/forms/skeleton_linear_form.hpp"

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
#include "iguanax/tensor/sum_factorization.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
SkeletonLinearForm<d>::SkeletonLinearForm(
    const TensorBSpline<d>& test,
    const MultiIndex& begin,
    const MultiIndex& end,
    const Quadrature<d>& quadrature,
    int direction,
    std::vector<SkeletonLinearTerm<d>> terms)
    : terms_(std::move(terms)),
      direction_(direction),
      begin_(begin),
      num_orders_(1)
{
    assert(!terms_.empty());
    assert(0 <= direction_ && direction_ < d);

    // Loop over the terms of the form, to hold one order more than their
    // largest
    for (const SkeletonLinearTerm<d>& term : terms_) {
        // Loop over the directions l
        for (int l = 0; l < d; ++l) {
            assert(term.test_orders[l] >= 0);

            num_orders_ = std::max(num_orders_, term.test_orders[l] + 1);
        }
    }

    const std::size_t num_orders = static_cast<std::size_t>(num_orders_);

    // Loop over the directions l, each tabulated on its own
    for (int l = 0; l < d; ++l) {
        const BSpline& test_l = test.bspline(l);
        const KnotVector& knot_vector = test_l.knot_vector();
        const std::span<const double> knots = knot_vector.knots();

        assert(0 <= begin[l] && begin[l] <= end[l]
               && end[l] <= knot_vector.num_elements());

        const std::size_t num_elements =
            static_cast<std::size_t>(end[l] - begin[l]);

        num_test_[l] = knot_vector.num_active();

        if (l == direction_) {
            assert(end[l] < knot_vector.num_elements());

            // Along the normal to the faces the rule gives way to one
            // point of weight one: the knot between the two elements, at
            // which the basis is tabulated from both. The knot is the
            // upper end of the element before the face, on its lower side,
            // and the lower end of the element after it, on its upper side
            num_points_[l] = 1;

            const BSplineTable before(test_l, begin[l], end[l], Side::upper,
                                      num_orders_);
            const BSplineTable after(test_l, begin[l] + 1, end[l] + 1,
                                     Side::lower, num_orders_);

            // The element after a face starts as many functions later as
            // the knot of the face has multiplicity: the functions that it
            // alone has. So each face has its own number of functions, and
            // its factors their own place
            face_begin_.resize(num_elements + 1);
            coordinates_[l].resize(num_elements);

            std::size_t size = 0;

            // Loop over the faces, each after an element e of the box
            for (int e = begin[l]; e < end[l]; ++e) {
                const std::size_t face = static_cast<std::size_t>(e - begin[l]);
                const Eigen::Index num_across =
                    num_test_[l] + knot_vector.first_active(e + 1)
                    - knot_vector.first_active(e);

                // Two sides of one column per order
                face_begin_[face] = size;
                size += 2 * num_orders * static_cast<std::size_t>(num_across);
            }

            face_begin_[num_elements] = size;
            factors_[l].assign(size, 0.0);

            // Loop over the faces, each after an element e of the box
            for (int e = begin[l]; e < end[l]; ++e) {
                const std::size_t face = static_cast<std::size_t>(e - begin[l]);
                const Eigen::Index num_new = knot_vector.first_active(e + 1)
                                             - knot_vector.first_active(e);
                const Eigen::Index num_across = num_test_[l] + num_new;

                // The point is the knot at which the element ends, as the
                // tables take it
                coordinates_[l][face] = knots[knot_vector.element_span(e) + 1];

                double* factor = factors_[l].data() + face_begin_[face];

                // Loop over the orders on the lower side: the functions of
                // the element before come first, and zeros are left for
                // those that the element after alone has
                for (int order = 0; order < num_orders_; ++order) {
                    std::copy_n(before.factor_on(e, order).data(), num_test_[l],
                                factor);

                    factor += num_across;
                }

                // Loop over the orders on the upper side: zeros are left
                // for the functions that the element before alone has, and
                // those of the element after follow
                for (int order = 0; order < num_orders_; ++order) {
                    std::copy_n(after.factor_on(e + 1, order).data(),
                                num_test_[l], factor + num_new);

                    factor += num_across;
                }
            }
        }
        else {
            const GaussLegendre& rule = quadrature.rule(l);
            const std::span<const double> reference = rule.points();
            const std::span<const double> weights = rule.weights();
            const int num_points = rule.num_points();

            num_points_[l] = num_points;

            // Derivatives of the basis at the points of each element
            const BSplineTable table(test_l, begin[l], end[l], reference,
                                     num_orders_);

            const std::size_t factor_size =
                static_cast<std::size_t>(num_test_[l])
                * static_cast<std::size_t>(num_points);

            factors_[l].resize(num_elements * num_orders * factor_size);
            coordinates_[l].resize(num_elements
                                   * static_cast<std::size_t>(num_points));

            // Weights of the points of an element, reused by every one
            Eigen::VectorXd mapped(num_points);

            double* factor = factors_[l].data();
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

                // Loop over the orders of the derivatives
                for (int order = 0; order < num_orders_; ++order) {
                    // F_l[r, q] = v_q D^alpha N_r(u_q), with the weights
                    Eigen::Map<Eigen::MatrixXd>(factor, num_test_[l],
                                                num_points_[l])
                        .noalias() =
                        table.factor_on(e, order) * mapped.asDiagonal();

                    factor += factor_size;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
SkeletonLinearForm<d>::SkeletonLinearForm(
    const FunctionSpace<d>& test,
    const Quadrature<d>& quadrature,
    int direction,
    std::vector<SkeletonLinearTerm<d>> terms)
    : SkeletonLinearForm(test.basis(),
                         test.elements().owned_box_before(direction).begin,
                         test.elements().owned_box_before(direction).end,
                         quadrature,
                         direction,
                         std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> SkeletonLinearForm<d>::factor_on(
    int direction, int element, Side side, int order) const noexcept
{
    if (direction == direction_) {
        // The columns of a face follow one another: the orders of the
        // lower side, then those of the upper side
        const std::size_t face =
            static_cast<std::size_t>(element - begin_[direction]);
        const std::size_t first = face_begin_[face];
        const std::size_t num_columns =
            2 * static_cast<std::size_t>(num_orders_);
        const std::size_t size = (face_begin_[face + 1] - first) / num_columns;
        const std::size_t column =
            static_cast<std::size_t>(side == Side::lower ? 0 : num_orders_)
            + static_cast<std::size_t>(order);

        return {factors_[direction].data() + first + column * size,
                static_cast<Eigen::Index>(size), 1};
    }

    // The matrices follow one another: the orders of an element, then those
    // of the next element
    const Eigen::Index matrix =
        static_cast<Eigen::Index>(element - begin_[direction]) * num_orders_
        + order;
    const Eigen::Index size = num_test_[direction] * num_points_[direction];

    return {factors_[direction].data() + matrix * size, num_test_[direction],
            num_points_[direction]};
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonLinearForm<d>::points_on(const MultiIndex& element,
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
void SkeletonLinearForm<d>::vector_on(const MultiIndex& element,
                                      const Eigen::MatrixXd& values,
                                      std::array<Eigen::VectorXd, 2>& workspace,
                                      Eigen::VectorXd& vector) const
{
    assert(values.cols() == num_terms());

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const Side side = terms_[t].test_side;
        const Eigen::Ref<const Eigen::VectorXd> source =
            values.col(static_cast<Eigen::Index>(t));

        // The first term is written to the vector and the others to the
        // workspace, from where they are added
        Eigen::VectorXd& of_term = t == 0 ? vector : workspace[1];

        // (F_{d-1} x ... x F_0) f_t, with the factor F_l of the order
        // alpha_l and the side of the term on the element of direction l
        if constexpr (d == 1) {
            sum_factorization<1>({factor_on(0, element[0], side, alpha[0])},
                                 source, workspace[0], of_term);
        }
        else if constexpr (d == 2) {
            sum_factorization<2>({factor_on(0, element[0], side, alpha[0]),
                                  factor_on(1, element[1], side, alpha[1])},
                                 source, workspace[0], of_term);
        }
        else {
            sum_factorization<3>({factor_on(0, element[0], side, alpha[0]),
                                  factor_on(1, element[1], side, alpha[1]),
                                  factor_on(2, element[2], side, alpha[2])},
                                 source, workspace[0], of_term);
        }

        if (t != 0) {
            vector += workspace[1];
        }
    }
}

template class SkeletonLinearForm<1>;
template class SkeletonLinearForm<2>;
template class SkeletonLinearForm<3>;

} // namespace iguanax

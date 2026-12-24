/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/forms/linear_form.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <optional>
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
LinearForm<d>::LinearForm(const TensorBSpline<d>& test,
                          const MultiIndex& begin,
                          const MultiIndex& end,
                          const Quadrature<d>& quadrature,
                          std::vector<LinearTerm<d>> terms)
    : LinearForm(test, begin, end, quadrature, std::nullopt, std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
LinearForm<d>::LinearForm(const TensorBSpline<d>& test,
                          const MultiIndex& begin,
                          const MultiIndex& end,
                          const Quadrature<d>& quadrature,
                          const Face& face,
                          std::vector<LinearTerm<d>> terms)
    : LinearForm(test,
                 begin,
                 end,
                 quadrature,
                 std::optional<Face>(face),
                 std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
LinearForm<d>::LinearForm(const FunctionSpace<d>& test,
                          const Quadrature<d>& quadrature,
                          std::vector<LinearTerm<d>> terms)
    : LinearForm(test.basis(),
                 test.elements().owned_box().begin,
                 test.elements().owned_box().end,
                 quadrature,
                 std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
LinearForm<d>::LinearForm(const FunctionSpace<d>& test,
                          const Quadrature<d>& quadrature,
                          const Face& face,
                          std::vector<LinearTerm<d>> terms)
    : LinearForm(test.basis(),
                 test.elements().owned_box_on(face).begin,
                 test.elements().owned_box_on(face).end,
                 quadrature,
                 face,
                 std::move(terms))
{
}

template<int d> requires(d >= 1 && d <= 3)
LinearForm<d>::LinearForm(const TensorBSpline<d>& test,
                          const MultiIndex& begin,
                          const MultiIndex& end,
                          const Quadrature<d>& quadrature,
                          const std::optional<Face>& face,
                          std::vector<LinearTerm<d>> terms)
    : terms_(std::move(terms)), face_(face), begin_(begin), num_orders_(1)
{
    assert(!terms_.empty());
    assert(!face_ || (0 <= face_->direction && face_->direction < d));

    // Loop over the terms of the form, to hold one order more than their
    // largest
    for (const LinearTerm<d>& term : terms_) {
        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            assert(term.test_orders[k] >= 0);

            num_orders_ = std::max(num_orders_, term.test_orders[k] + 1);
        }
    }

    // Loop over the directions k, each tabulated on its own
    for (int k = 0; k < d; ++k) {
        const BSpline& test_k = test.bspline(k);
        const KnotVector& knot_vector = test_k.knot_vector();
        const std::span<const double> knots = knot_vector.knots();

        assert(0 <= begin[k] && begin[k] <= end[k]
               && end[k] <= knot_vector.num_elements());

        num_test_[k] = knot_vector.num_active();

        const std::size_t num_elements =
            static_cast<std::size_t>(end[k] - begin[k]);
        const std::size_t num_orders = static_cast<std::size_t>(num_orders_);

        if (face_ && k == face_->direction) {
            // Along the normal to the face the rule is one point of weight
            // one, the end of the element on the side of the face
            num_points_[k] = 1;

            const std::size_t factor_size =
                static_cast<std::size_t>(num_test_[k]);

            factors_[k].resize(num_elements * num_orders * factor_size);
            coordinates_[k].resize(num_elements);

            // Derivatives of the basis at the end of an element, reused by
            // every one
            std::vector<Eigen::MatrixXd> derivatives(num_orders);

            double* factor = factors_[k].data();
            double* coordinate = coordinates_[k].data();

            // Loop over the elements e of the box
            for (int e = begin[k]; e < end[k]; ++e) {
                // The end of the element is a knot, t_s or t_{s+1}. It is
                // taken as it is, and not as the start plus the length, so
                // that the functions that vanish there are exactly zero
                const int span = knot_vector.element_span(e);
                const double u =
                    knots[face_->side == Side::lower ? span : span + 1];

                *coordinate = u;
                ++coordinate;

                test_k.derivatives_on(e, {&u, 1}, derivatives);

                // Loop over the orders alpha of the test functions
                for (std::size_t alpha = 0; alpha < num_orders; ++alpha) {
                    // F_k[r, 0] = D^alpha N_r(u), the limit from inside
                    // the element
                    std::copy_n(derivatives[alpha].data(), factor_size, factor);

                    factor += factor_size;
                }
            }
        }
        else {
            const GaussLegendre& rule = quadrature.rule(k);
            const std::span<const double> reference = rule.points();
            const std::span<const double> weights = rule.weights();

            num_points_[k] = rule.num_points();

            // Derivatives of the basis at the points of the rule on each
            // element
            const BSplineTable table(test_k, begin[k], end[k], reference,
                                     num_orders_);

            const std::size_t num_points =
                static_cast<std::size_t>(rule.num_points());
            const std::size_t factor_size =
                static_cast<std::size_t>(num_test_[k]) * num_points;

            factors_[k].resize(num_elements * num_orders * factor_size);
            coordinates_[k].resize(num_elements * num_points);

            // Weights of the points of an element, reused by every one
            Eigen::VectorXd mapped(rule.num_points());

            double* factor = factors_[k].data();
            double* coordinate = coordinates_[k].data();

            // Loop over the elements e of the box
            for (int e = begin[k]; e < end[k]; ++e) {
                // The element starts at a = t_s with the length
                // h = t_{s+1} - t_s
                const int span = knot_vector.element_span(e);
                const double a = knots[span];
                const double h = knots[span + 1] - a;

                // Loop over the points q, each at u_q = a + h x_q with the
                // weight v_q = h w_q on the element
                for (int q = 0; q < rule.num_points(); ++q) {
                    coordinate[q] = a + h * reference[q];
                    mapped[q] = h * weights[q];
                }

                coordinate += rule.num_points();

                // Loop over the orders alpha of the test functions
                for (int alpha = 0; alpha < num_orders_; ++alpha) {
                    // F_k[r, q] = v_q D^alpha N_r(u_q)
                    Eigen::Map<Eigen::MatrixXd>(factor, num_test_[k],
                                                num_points_[k])
                        .noalias() =
                        table.factor_on(e, alpha) * mapped.asDiagonal();

                    factor += factor_size;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> LinearForm<d>::factor_on(
    int direction, int element, int order) const noexcept
{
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
void LinearForm<d>::points_on(const MultiIndex& element,
                              Eigen::MatrixXd& points) const
{
    // Coordinates u_0 of the points of the element in direction 0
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
void LinearForm<d>::vector_on(const MultiIndex& element,
                              const Eigen::MatrixXd& values,
                              std::array<Eigen::VectorXd, 2>& workspace,
                              Eigen::VectorXd& vector) const
{
    assert(values.cols() == num_terms());

    // Loop over the terms t of the form
    for (std::size_t t = 0; t < terms_.size(); ++t) {
        const std::array<int, d>& alpha = terms_[t].test_orders;
        const Eigen::Ref<const Eigen::VectorXd> source =
            values.col(static_cast<Eigen::Index>(t));

        // The first term is written to the vector and the others to the
        // workspace, from where they are added
        Eigen::VectorXd& of_term = t == 0 ? vector : workspace[1];

        // (F_{d-1} x ... x F_0) f_t, with the factor F_k of the order
        // alpha_k on the element of direction k
        if constexpr (d == 1) {
            sum_factorization<1>({factor_on(0, element[0], alpha[0])}, source,
                                 workspace[0], of_term);
        }
        else if constexpr (d == 2) {
            sum_factorization<2>({factor_on(0, element[0], alpha[0]),
                                  factor_on(1, element[1], alpha[1])},
                                 source, workspace[0], of_term);
        }
        else {
            sum_factorization<3>({factor_on(0, element[0], alpha[0]),
                                  factor_on(1, element[1], alpha[1]),
                                  factor_on(2, element[2], alpha[2])},
                                 source, workspace[0], of_term);
        }

        if (t != 0) {
            vector += workspace[1];
        }
    }
}

template class LinearForm<1>;
template class LinearForm<2>;
template class LinearForm<3>;

} // namespace iguanax

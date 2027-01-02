/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/conditions/skeleton_nitsche_condition.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/bspline.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/grid/knot_vector.hpp"
#include "iguanax/quadrature/gauss_legendre.hpp"
#include "iguanax/tensor/khatri_rao_product.hpp"
#include "iguanax/tensor/kronecker_product.hpp"

namespace iguanax
{

namespace
{

// Largest number of entries of an operand that a product of matrices of
// Eigen packs on the stack: beyond it, the product allocates at every call
constexpr Eigen::Index max_packed =
    static_cast<Eigen::Index>(EIGEN_STACK_ALLOCATION_LIMIT / sizeof(double));

// The factor theta, after the checks of the arguments of a condition. They
// depend on replicated data alone, so every rank throws alike, and they come
// before anything is tabulated
template<int d>
double checked_theta(const Flux<d>& flux, double theta, double chi)
{
    if (!std::isfinite(theta) || !std::isfinite(chi)) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "theta and chi must be finite");
    }

    // No method has a factor beyond those of the symmetric and the
    // skew-symmetric ones. It also refuses most calls that give the constant
    // in the place of the factor
    if (std::abs(theta) > 1.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "theta must lie in [-1, 1]");
    }

    if (chi < 0.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "chi must not be negative");
    }

    // Without a penalty only the skew-symmetric method is stable
    if (chi == 0.0 && theta != -1.0) {
        throw std::invalid_argument("SkeletonNitscheCondition: "
                                    "chi must be positive unless theta is -1");
    }

    for (const std::vector<FluxTerm<d>>& component : flux) {
        if (component.empty()) {
            throw std::invalid_argument(
                "SkeletonNitscheCondition: "
                "the flux must have a term along every direction");
        }
    }

    return theta;
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
SkeletonNitscheCondition<d>::SkeletonNitscheCondition(
    const FunctionSpace<d>& space,
    const Quadrature<d>& quadrature,
    const Flux<d>& flux,
    double theta,
    double chi)
    : theta_(checked_theta<d>(flux, theta, chi)),
      basis_(space.basis()),
      flux_(flux)
{
    const auto [begin, end] = space.elements().owned_box();

    at_points_.reserve(d);
    before_.reserve(d);
    after_.reserve(d);

    // Largest number of functions of a face normal to each direction:
    // those of an element, with those of two along the normal
    std::array<Eigen::Index, d> largest_across;
    std::array<Eigen::Index, d> num_active;

    // Loop over the directions l, each tabulated on its own
    for (int l = 0; l < d; ++l) {
        const std::size_t direction = static_cast<std::size_t>(l);
        const BSpline& bspline = basis_.bspline(l);
        const KnotVector& knot_vector = bspline.knot_vector();
        const GaussLegendre& rule = quadrature.rule(l);

        num_active[direction] = knot_vector.num_active();
        penalties_[direction] =
            chi * knot_vector.num_active() * knot_vector.num_active();
        rule_points_[direction].assign(rule.points().begin(),
                                       rule.points().end());
        rule_weights_[direction].assign(rule.weights().begin(),
                                        rule.weights().end());

        // One order more than the largest along the direction of any term
        // of the flux
        int num_orders = 1;

        // Loop over the components of the flux
        for (const std::vector<FluxTerm<d>>& component : flux_) {
            // Loop over the terms of the component
            for (const FluxTerm<d>& term : component) {
                assert(term.orders[direction] >= 0);

                num_orders = std::max(num_orders, term.orders[direction] + 1);
            }
        }

        // Along a face, the functions of its element at the points of the
        // rule
        at_points_.emplace_back(bspline, begin[l], end[l], rule.points(),
                                num_orders);

        // Along the normal, the functions of the two elements of each face
        // of the rank at its knot: the end of the element before, which is
        // of the rank, and the start of the one after, which may not be
        const typename CartesianPartition<d>::Box faces =
            space.elements().owned_box_before(l);

        before_.emplace_back(bspline, faces.begin[l], faces.end[l], Side::upper,
                             num_orders);
        after_.emplace_back(bspline, faces.begin[l] + 1, faces.end[l] + 1,
                            Side::lower, num_orders);

        Eigen::Index largest = num_active[direction];

        // Loop over the faces, each after an element e_l of the rank
        for (int e_l = faces.begin[l]; e_l < faces.end[l]; ++e_l) {
            largest = std::max<Eigen::Index>(
                largest, num_active[direction]
                             + knot_vector.first_active(e_l + 1)
                             - knot_vector.first_active(e_l));
        }

        largest_across[direction] = largest;
    }

    Eigen::Index largest_num_functions = 1;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        Eigen::Index num_functions = 1;

        // Loop over the directions l of a face, its normal included
        for (int l = 0; l < d; ++l) {
            const std::size_t direction = static_cast<std::size_t>(l);

            num_functions *=
                l == k ? largest_across[direction] : num_active[direction];
        }

        largest_num_functions = std::max(largest_num_functions, num_functions);
    }

    // Eigen packs each operand of a product in a buffer of its own, of as
    // many entries per point as a face has functions. A product of the
    // tables takes as many points as keep both on the stack, and one at
    // least
    points_per_product_ =
        std::max<Eigen::Index>(1, max_packed / largest_num_functions);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::points_on(int direction,
                                            const MultiIndex& element,
                                            Eigen::MatrixXd& points) const
{
    assert(0 <= direction && direction < d);

    // Coordinates of the points of the face in each direction, and their
    // number: those of the rule on the element, and along the normal the
    // knot at which the element ends, one point
    std::array<std::array<double, GaussLegendre::max_points>, d> coordinates;
    std::array<Eigen::Index, d> num_points;

    // Loop over the directions l
    for (int l = 0; l < d; ++l) {
        const std::size_t index = static_cast<std::size_t>(l);
        const KnotVector& knot_vector = basis_.bspline(l).knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const std::size_t span =
            static_cast<std::size_t>(knot_vector.element_span(element[index]));

        if (l == direction) {
            num_points[index] = 1;
            coordinates[index][0] = knots[span + 1];
        }
        else {
            // The element starts at a = t_s with the length h = t_{s+1} - t_s
            const double a = knots[span];
            const double h = knots[span + 1] - a;
            const std::vector<double>& reference = rule_points_[index];

            num_points[index] = static_cast<Eigen::Index>(reference.size());

            // Loop over the points q of the rule, each at u_q = a + h x_q
            for (std::size_t q = 0; q < reference.size(); ++q) {
                coordinates[index][q] = a + h * reference[q];
            }
        }
    }

    if constexpr (d == 1) {
        points.resize(1, 1);
        points(0, 0) = coordinates[0][0];
    }
    else if constexpr (d == 2) {
        const Eigen::Index n_0 = num_points[0], n_1 = num_points[1];

        points.resize(2, n_0 * n_1);

        Eigen::Index q = 0;

        // Loop over the points q_1 of direction 1
        for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
            // Loop over the points q_0 of direction 0
            for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                points(0, q) = coordinates[0][static_cast<std::size_t>(q_0)];
                points(1, q) = coordinates[1][static_cast<std::size_t>(q_1)];
                ++q;
            }
        }
    }
    else {
        const Eigen::Index n_0 = num_points[0], n_1 = num_points[1];
        const Eigen::Index n_2 = num_points[2];

        points.resize(3, n_0 * n_1 * n_2);

        Eigen::Index q = 0;

        // Loop over the points q_2 of direction 2
        for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
            // Loop over the points q_1 of direction 1
            for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
                // Loop over the points q_0 of direction 0
                for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                    points(0, q) =
                        coordinates[0][static_cast<std::size_t>(q_0)];
                    points(1, q) =
                        coordinates[1][static_cast<std::size_t>(q_1)];
                    points(2, q) =
                        coordinates[2][static_cast<std::size_t>(q_2)];
                    ++q;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::mean_along(int normal,
                                             int element,
                                             int order,
                                             double share_before,
                                             double share_after,
                                             Eigen::MatrixXd& column) const
{
    const std::size_t k = static_cast<std::size_t>(normal);
    const KnotVector& knot_vector = basis_.bspline(normal).knot_vector();
    const Eigen::Index num_active = knot_vector.num_active();

    // The element after a knot of multiplicity m has m functions that the
    // one before has not: the face has p_k + 1 + m along its normal, those
    // of the element before first and those of the element after last
    const Eigen::Index multiplicity = knot_vector.first_active(element + 1)
                                      - knot_vector.first_active(element);

    column.setZero(num_active + multiplicity, 1);
    column.col(0).head(num_active) +=
        share_before * before_[k].factor_on(element, order).col(0);
    column.col(0).tail(num_active) +=
        share_after * after_[k].factor_on(element + 1, order).col(0);
}

template<int d> requires(d >= 1 && d <= 3)
Eigen::Map<const Eigen::MatrixXd> SkeletonNitscheCondition<d>::factor_on(
    int direction,
    int normal,
    int element,
    int order,
    const Eigen::MatrixXd& column) const noexcept
{
    // Along the normal, the mean at the knot of the functions of the face
    if (direction == normal) {
        return {column.data(), column.rows(), 1};
    }

    // Along the face, the functions of its element at the points of the
    // rule
    return at_points_[static_cast<std::size_t>(direction)].factor_on(element,
                                                                     order);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::tabulate_on(
    int direction,
    const MultiIndex& element,
    const std::array<double, 2>& shares,
    Workspace& workspace) const
{
    const std::size_t k = static_cast<std::size_t>(direction);
    const int e_k = element[k];
    Eigen::MatrixXd& column = workspace.column;

    // T_N: the mean of the functions, whose two sides differ in the factor
    // along the normal alone, which takes their shares
    mean_along(direction, e_k, 0, shares[0], shares[1], column);

    if constexpr (d == 1) {
        kronecker_product<1>({factor_on(0, direction, element[0], 0, column)},
                             workspace.functions);
    }
    else if constexpr (d == 2) {
        kronecker_product<2>({factor_on(0, direction, element[0], 0, column),
                              factor_on(1, direction, element[1], 0, column)},
                             workspace.functions);
    }
    else {
        kronecker_product<3>({factor_on(0, direction, element[0], 0, column),
                              factor_on(1, direction, element[1], 0, column),
                              factor_on(2, direction, element[2], 0, column)},
                             workspace.functions);
    }

    const std::vector<FluxTerm<d>>& normal_flux = flux_[k];

    // T_F: the mean of the flux along the normal, term by term, each with
    // its constant in the factor along the normal. Loop over the terms t
    for (std::size_t t = 0; t < normal_flux.size(); ++t) {
        const std::array<int, d>& gamma = normal_flux[t].orders;
        const double c = normal_flux[t].constant;

        mean_along(direction, e_k, gamma[k], c * shares[0], c * shares[1],
                   column);

        // The first term is written to the table and the others are added
        if constexpr (d == 1) {
            const FactorViews<1> factors{
                factor_on(0, direction, element[0], gamma[0], column)};

            if (t == 0) {
                kronecker_product<1>(factors, workspace.flux);
            }
            else {
                add_kronecker_product<1>(factors, workspace.flux);
            }
        }
        else if constexpr (d == 2) {
            const FactorViews<2> factors{
                factor_on(0, direction, element[0], gamma[0], column),
                factor_on(1, direction, element[1], gamma[1], column)};

            if (t == 0) {
                kronecker_product<2>(factors, workspace.flux);
            }
            else {
                add_kronecker_product<2>(factors, workspace.flux);
            }
        }
        else {
            const FactorViews<3> factors{
                factor_on(0, direction, element[0], gamma[0], column),
                factor_on(1, direction, element[1], gamma[1], column),
                factor_on(2, direction, element[2], gamma[2], column)};

            if (t == 0) {
                kronecker_product<3>(factors, workspace.flux);
            }
            else {
                add_kronecker_product<3>(factors, workspace.flux);
            }
        }
    }

    // Weights of the points of each direction of the face, h w_q on its
    // element, and one along the normal
    std::array<std::array<double, GaussLegendre::max_points>, d> weights;
    std::array<Eigen::Index, d> num_points;

    // Loop over the directions l
    for (int l = 0; l < d; ++l) {
        const std::size_t index = static_cast<std::size_t>(l);

        if (l == direction) {
            num_points[index] = 1;
            weights[index][0] = 1.0;
        }
        else {
            const KnotVector& knot_vector = basis_.bspline(l).knot_vector();
            const std::span<const double> knots = knot_vector.knots();
            const std::size_t span = static_cast<std::size_t>(
                knot_vector.element_span(element[index]));
            const double h = knots[span + 1] - knots[span];
            const std::vector<double>& rule = rule_weights_[index];

            num_points[index] = static_cast<Eigen::Index>(rule.size());

            // Loop over the points q of the rule
            for (std::size_t q = 0; q < rule.size(); ++q) {
                weights[index][q] = h * rule[q];
            }
        }
    }

    // W: the weight of a point of the face is the product of those of its
    // directions
    Eigen::VectorXd& face_weights = workspace.weights;

    if constexpr (d == 1) {
        face_weights.resize(1);
        face_weights[0] = weights[0][0];
    }
    else if constexpr (d == 2) {
        const Eigen::Index n_0 = num_points[0], n_1 = num_points[1];

        face_weights.resize(n_0 * n_1);

        Eigen::Index q = 0;

        // Loop over the points q_1 of direction 1
        for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
            // Loop over the points q_0 of direction 0
            for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                face_weights[q] = weights[1][static_cast<std::size_t>(q_1)]
                                  * weights[0][static_cast<std::size_t>(q_0)];
                ++q;
            }
        }
    }
    else {
        const Eigen::Index n_0 = num_points[0], n_1 = num_points[1];
        const Eigen::Index n_2 = num_points[2];

        face_weights.resize(n_0 * n_1 * n_2);

        Eigen::Index q = 0;

        // Loop over the points q_2 of direction 2
        for (Eigen::Index q_2 = 0; q_2 < n_2; ++q_2) {
            // Loop over the points q_1 of direction 1
            for (Eigen::Index q_1 = 0; q_1 < n_1; ++q_1) {
                const double weight_12 =
                    weights[2][static_cast<std::size_t>(q_2)]
                    * weights[1][static_cast<std::size_t>(q_1)];

                // Loop over the points q_0 of direction 0
                for (Eigen::Index q_0 = 0; q_0 < n_0; ++q_0) {
                    face_weights[q] =
                        weight_12 * weights[0][static_cast<std::size_t>(q_0)];
                    ++q;
                }
            }
        }
    }

    // T_F W. Loop over the points q of the face
    for (Eigen::Index q = 0; q < face_weights.size(); ++q) {
        workspace.flux.col(q) *= face_weights[q];
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::shift_on(
    int direction,
    const MultiIndex& element,
    const std::array<double, 2>& shares,
    const Eigen::MatrixXd& closest_points,
    Workspace& workspace) const
{
    const Eigen::Index num_points = closest_points.cols();

    // As many closest points as the face has points, which the tables of
    // tabulate_on() hold
    assert(closest_points.rows() == d);
    assert(num_points == workspace.weights.size());

    workspace.coordinates.resize(static_cast<std::size_t>(num_points));

    // Loop over the directions l, each with the functions of the face along
    // it at the closest points: the polynomials that they are on their
    // elements, which the points may lie beyond
    for (int l = 0; l < d; ++l) {
        const std::size_t index = static_cast<std::size_t>(l);
        const BSpline& bspline = basis_.bspline(l);
        Eigen::MatrixXd& factor = workspace.factors[index];

        // Loop over the points q, for their coordinates along direction l
        for (Eigen::Index q = 0; q < num_points; ++q) {
            workspace.coordinates[static_cast<std::size_t>(q)] =
                closest_points(l, q);
        }

        if (l != direction) {
            // Along the face both sides have the functions of one element
            bspline.evaluate_on(element[index], workspace.coordinates, factor);
        }
        else {
            // Along the normal, the functions of the element before come
            // first and those of the element after last, each side with
            // its share: a function of both takes the mean of its two
            // polynomials
            const KnotVector& knot_vector = bspline.knot_vector();
            const Eigen::Index num_active = knot_vector.num_active();
            const Eigen::Index multiplicity =
                knot_vector.first_active(element[index] + 1)
                - knot_vector.first_active(element[index]);

            factor.setZero(num_active + multiplicity, num_points);

            bspline.evaluate_on(element[index], workspace.coordinates,
                                workspace.values);
            factor.topRows(num_active) += shares[0] * workspace.values;

            bspline.evaluate_on(element[index] + 1, workspace.coordinates,
                                workspace.values);
            factor.bottomRows(num_active) += shares[1] * workspace.values;
        }
    }

    // T_S: at each closest point, the product of the functions of the
    // directions
    if constexpr (d == 1) {
        khatri_rao_product<1>({workspace.factors[0]}, workspace.shifted);
    }
    else if constexpr (d == 2) {
        khatri_rao_product<2>({workspace.factors[0], workspace.factors[1]},
                              workspace.shifted);
    }
    else {
        khatri_rao_product<3>(
            {workspace.factors[0], workspace.factors[1], workspace.factors[2]},
            workspace.shifted);
    }
}

template<int d> requires(d >= 1 && d <= 3)
double SkeletonNitscheCondition<d>::inverse_length_on(
    int normal, int element, const std::array<double, 2>& shares) const
{
    const KnotVector& knot_vector = basis_.bspline(normal).knot_vector();
    const std::span<const double> knots = knot_vector.knots();
    const std::size_t before =
        static_cast<std::size_t>(knot_vector.element_span(element));
    const std::size_t after =
        static_cast<std::size_t>(knot_vector.element_span(element + 1));

    // 1 / h: the mean of the inverses of the lengths of the two elements
    // along the normal, with the shares of the mean of a quantity
    return shares[0] / (knots[before + 1] - knots[before])
           + shares[1] / (knots[after + 1] - knots[after]);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::matrix_from(double jump,
                                              double penalty,
                                              const Eigen::MatrixXd& shifted,
                                              Workspace& workspace,
                                              Eigen::MatrixXd& matrix) const
{
    const Eigen::MatrixXd& functions = workspace.functions;
    const Eigen::MatrixXd& flux = workspace.flux;
    const Eigen::Index num_points = functions.cols();

    matrix.setZero(functions.rows(), functions.rows());

    if (penalty > 0.0) {
        // beta |j| / h T_S W
        workspace.scaled.resize(shifted.rows(), num_points);

        // Loop over the points q of the face
        for (Eigen::Index q = 0; q < num_points; ++q) {
            workspace.scaled.col(q) =
                (penalty * workspace.weights[q]) * shifted.col(q);
        }
    }

    // Loop over the blocks of points, each from its first point q, which
    // keep the products off the heap
    for (Eigen::Index q = 0; q < num_points; q += points_per_product_) {
        const Eigen::Index n = std::min(points_per_product_, num_points - q);

        // -j T_N W T_F^T, the consistency term
        matrix.noalias() -= jump * functions.middleCols(q, n)
                            * flux.middleCols(q, n).transpose();

        // -theta j T_F W T_S^T, the adjoint term
        if (theta_ != 0.0) {
            matrix.noalias() -= (theta_ * jump) * flux.middleCols(q, n)
                                * shifted.middleCols(q, n).transpose();
        }

        // beta |j| / h T_S W T_S^T, the penalty
        if (penalty > 0.0) {
            matrix.noalias() += workspace.scaled.middleCols(q, n)
                                * shifted.middleCols(q, n).transpose();
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::vector_from(double jump,
                                              double penalty,
                                              const Eigen::MatrixXd& shifted,
                                              const Eigen::MatrixXd& values,
                                              Workspace& workspace,
                                              Eigen::VectorXd& vector) const
{
    assert(values.rows() == workspace.flux.cols() && values.cols() == 1);

    vector.setZero(workspace.flux.rows());

    // -theta j T_F W v, the adjoint term
    if (theta_ != 0.0) {
        vector.noalias() -= (theta_ * jump) * (workspace.flux * values.col(0));
    }

    // beta |j| / h T_S W v, the penalty
    if (penalty > 0.0) {
        workspace.weighted = workspace.weights.cwiseProduct(values.col(0));
        vector.noalias() += penalty * (shifted * workspace.weighted);
    }
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::matrix_on(int direction,
                                            const MultiIndex& element,
                                            double weight_before,
                                            double weight_after,
                                            Workspace& workspace,
                                            Eigen::MatrixXd& matrix) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};
    const double penalty =
        penalties_[k] > 0.0
            ? penalties_[k] * std::abs(jump)
                  * inverse_length_on(direction, element[k], shares)
            : 0.0;

    // The values are imposed at the points of the face, where the shifted
    // functions are the functions
    tabulate_on(direction, element, shares, workspace);
    matrix_from(jump, penalty, workspace.functions, workspace, matrix);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::matrix_on(
    int direction,
    const MultiIndex& element,
    double weight_before,
    double weight_after,
    const Eigen::MatrixXd& closest_points,
    Workspace& workspace,
    Eigen::MatrixXd& matrix) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};
    const double penalty =
        penalties_[k] > 0.0
            ? penalties_[k] * std::abs(jump)
                  * inverse_length_on(direction, element[k], shares)
            : 0.0;

    tabulate_on(direction, element, shares, workspace);
    shift_on(direction, element, shares, closest_points, workspace);
    matrix_from(jump, penalty, workspace.shifted, workspace, matrix);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::vector_on(int direction,
                                            const MultiIndex& element,
                                            double weight_before,
                                            double weight_after,
                                            const Eigen::MatrixXd& values,
                                            Workspace& workspace,
                                            Eigen::VectorXd& vector) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};
    const double penalty =
        penalties_[k] > 0.0
            ? penalties_[k] * std::abs(jump)
                  * inverse_length_on(direction, element[k], shares)
            : 0.0;

    tabulate_on(direction, element, shares, workspace);
    vector_from(jump, penalty, workspace.functions, values, workspace, vector);
}

template<int d> requires(d >= 1 && d <= 3)
void SkeletonNitscheCondition<d>::vector_on(
    int direction,
    const MultiIndex& element,
    double weight_before,
    double weight_after,
    const Eigen::MatrixXd& closest_points,
    const Eigen::MatrixXd& values,
    Workspace& workspace,
    Eigen::VectorXd& vector) const
{
    assert(0 <= direction && direction < d);
    assert(weight_before != weight_after);

    const std::size_t k = static_cast<std::size_t>(direction);

    // Jump j of the weights, and share of each side in the mean of a
    // quantity: g for the element before the face and 1 - g for the one
    // after it
    const double jump = weight_before - weight_after;
    const double share_before = weight_before / (weight_before + weight_after);
    const std::array<double, 2> shares{share_before, 1.0 - share_before};
    const double penalty =
        penalties_[k] > 0.0
            ? penalties_[k] * std::abs(jump)
                  * inverse_length_on(direction, element[k], shares)
            : 0.0;

    tabulate_on(direction, element, shares, workspace);

    // The shifted functions enter the vector through the penalty alone
    if (penalty > 0.0) {
        shift_on(direction, element, shares, closest_points, workspace);
    }

    vector_from(jump, penalty, workspace.shifted, values, workspace, vector);
}

template class SkeletonNitscheCondition<1>;
template class SkeletonNitscheCondition<2>;
template class SkeletonNitscheCondition<3>;

} // namespace iguanax

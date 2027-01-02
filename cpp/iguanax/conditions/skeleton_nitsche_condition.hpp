/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP
#define IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/bspline_table.hpp"
#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/conditions/flux.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Condition that imposes values on the faces where the weights of
 *        two elements differ, by Nitsche's method, through the flux
 *        conjugate to them, at the points of the faces or at the closest
 *        points of a boundary
 *
 * A form on the elements, multiplied on each element by its weight, leaves
 * on the face between two elements, when it is integrated by parts, the
 * jump of their weights by the flux. Where the two weights are equal
 * nothing is left. Where they differ the face is a piece of the boundary of
 * the weighted domain: with weights one and zero, of the elements of weight
 * one. The condition imposes values on those faces
 *
 * On the face after an element along direction k, with the weights a_b of
 * the element before the face and a_a of the element after it, let
 *
 *     j = a_b - a_a,   g = a_b / (a_b + a_a),   {{f}} = g f_b + (1 - g) f_a
 *
 * be the jump of the weights, the share of the element before, and the mean
 * of a quantity f of the two elements, each taken from its side. The flux
 * of a function M along the normal, from the element before to the one
 * after, is
 *
 *     F(M) = sum_{t} c_t D^{gamma_t} M
 *
 * with the terms of component k of the flux of the formulation. With the
 * test functions N, the trial functions M and the values v to impose, the
 * condition adds to the matrix and to the vector of a problem
 *
 *     -j <{{N}}, {{F(M)}}> - theta j <{{F(N)}}, {{S M}}>
 *         + beta |j| / h <{{S N}}, {{S M}}>
 *     -theta j <{{F(N)}}, v> + beta |j| / h <{{S N}}, v>
 *
 * integrated on the face: the consistency term, which integration by parts
 * leaves there, the adjoint term and the penalty. S shifts a function to
 * the point where its value is imposed. Where the values are imposed at the
 * points of the face, S M is M. Where the face does not lie on the boundary
 * they are imposed at the closest point x of the boundary to each point of
 * the face, and S M is there the polynomial that M is on the element of its
 * side, evaluated at x. It is the series of M about the point of the face
 * with every derivative of an order up to the degree in each direction,
 * which for such a polynomial is exact. The values v are then those at the
 * closest points
 *
 * The factor theta of the adjoint term, from -1 to 1, chooses the method as
 * in NitscheCondition: 1 the symmetric one, -1 the skew-symmetric one and 0
 * the incomplete one. The penalty is
 *
 *     beta = chi (p_k + 1)^2,   1 / h = g / h_b + (1 - g) / h_a
 *
 * with the constant chi, the degree p_k along the normal, and the lengths
 * h_b and h_a along the normal of the element before and of the one after:
 * the inverse of h is the mean of the inverses of the two lengths. With
 * chi = 0 there is no penalty, which only theta = -1 allows
 *
 * A mean is one table over the functions of the face, those of its two
 * elements: the two sides differ in the factor along the normal alone,
 * which takes the shares g and 1 - g. So a face takes the tables T_N of
 * the means of its functions at its points, T_F of those of their flux and
 * T_S of those of the shifted functions, and with the weights W of the
 * points its matrix is
 *
 *     -j T_N W T_F^T - theta j T_F W T_S^T + beta |j| / h T_S W T_S^T
 *
 * Without a shift T_S is T_N. Then, with weights one and zero, the
 * condition is NitscheCondition on the face of the element of weight one,
 * term by term: the jump is one in absolute value, the means are the
 * quantities of that element, and h is its length. For the Laplacian, on a
 * face whose two elements have no other face of the condition normal to the
 * same direction, the symmetric method is then coercive when
 *
 *     chi > (p_k / (p_k + 1))^2 |j| / (a_b + a_a)
 *
 * which for weights one and zero is the bound of NitscheCondition on a
 * face with no opposite one, and for any other weights is less. The mean
 * of the inverses of the lengths is the one that gives this bound whatever
 * the lengths of the two elements
 *
 * The method is meant for functions that are continuous across the faces,
 * whose mean on a face is the function itself, and the flux has constant
 * coefficients
 *
 * Rank-local: a rank builds it for the faces of a space that belong to it,
 * those after its own elements, without communicating. It keeps a copy of
 * the basis of the space, and nothing else of it
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class SkeletonNitscheCondition
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Scratch memory of the condition, which a caller keeps for
     *        every face. All of it is resized when needed
     */
    struct Workspace
    {
        /// @brief Table T_N of the means of the functions of a face at its
        ///        points, of size (num_functions,num_points)
        Eigen::MatrixXd functions;

        /// @brief Table T_F W of the means of the flux of those functions,
        ///        by the weights of the points, of the same size
        Eigen::MatrixXd flux;

        /// @brief Table T_S of the means of the shifted functions, of the
        ///        same size
        Eigen::MatrixXd shifted;

        /// @brief A table by the weights of the points
        Eigen::MatrixXd scaled;

        /// @brief Factor of each direction of the table of the shifted
        ///        functions: the functions of the face along the direction
        ///        at the closest points, of size (rows,num_points)
        std::array<Eigen::MatrixXd, 3> factors;

        /// @brief Factor along the normal of a table at the points of a
        ///        face: the mean of the functions of the face along the
        ///        normal at the knot, a column
        Eigen::MatrixXd column;

        /// @brief Functions of an element of one direction at the closest
        ///        points
        Eigen::MatrixXd values;

        /// @brief Coordinates of the closest points along one direction
        std::vector<double> coordinates;

        /// @brief Weights W of the points of a face
        Eigen::VectorXd weights;

        /// @brief Values to impose by the weights of the points
        Eigen::VectorXd weighted;
    };

    /**
     * @brief Tabulates the functions of a space at the points of the faces
     *        normal to every direction that belong to the calling rank
     *
     * @param space Space of the test and the trial functions
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the normal of a face is not used on it
     * @param flux Flux of the formulation, of which the component along the
     *        normal of each face is taken
     * @param theta Factor of the adjoint term, in [-1, 1]: 1 for the
     *        symmetric method, -1 for the skew-symmetric one and 0 for the
     *        incomplete one
     * @param chi Constant of the penalty, given after theta: zero for the
     *        penalty-free method. The caller multiplies into it the
     *        constant of the normal derivative of the flux, such as a
     *        conductivity
     *
     * @pre The orders of the terms of @p flux are not negative
     *
     * @throws std::invalid_argument If @p theta or @p chi is not finite,
     *         which every rank finds alike
     * @throws std::invalid_argument If @p theta does not lie in [-1, 1],
     *         which every rank finds alike
     * @throws std::invalid_argument If @p chi is negative, which every rank
     *         finds alike
     * @throws std::invalid_argument If @p chi is zero and @p theta is not
     *         -1, which every rank finds alike
     * @throws std::invalid_argument If @p flux has no term along some
     *         direction, which every rank finds alike
     */
    SkeletonNitscheCondition(const FunctionSpace<d>& space,
                             const Quadrature<d>& quadrature,
                             const Flux<d>& flux,
                             double theta,
                             double chi);

    /**
     * @brief Points of the rule on the face after an element along a
     *        direction, where the values to impose are given, or whose
     *        closest points are
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     */
    void points_on(int direction,
                   const MultiIndex& element,
                   Eigen::MatrixXd& points) const;

    /**
     * @brief Matrix of the condition on the face after an element along a
     *        direction, with the values imposed at the points of the face
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param weight_before Weight a_b of the element before the face
     * @param weight_after Weight a_a of the element after the face
     * @param workspace Scratch memory
     * @param matrix Matrix of the face, with a row per test function and a
     *        column per trial function of the face: those active on the
     *        element or on the one after it, as
     *        FunctionSpace::dofs_across() lists them. It is resized when
     *        needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     * @pre The two weights are finite, not negative and different, so that
     *      their sum is positive
     * @pre @p workspace and @p matrix share no storage
     */
    void matrix_on(int direction,
                   const MultiIndex& element,
                   double weight_before,
                   double weight_after,
                   Workspace& workspace,
                   Eigen::MatrixXd& matrix) const;

    /**
     * @brief Matrix of the condition on the face after an element along a
     *        direction, with the values imposed at the closest points of a
     *        boundary
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param weight_before Weight a_b of the element before the face
     * @param weight_after Weight a_a of the element after the face
     * @param closest_points Coordinates of the closest point of the
     *        boundary to each point of the face, of size (d,num_points), in
     *        the order of points_on(). They may lie outside the two
     *        elements
     * @param workspace Scratch memory
     * @param matrix Matrix of the face, as that of the values imposed at
     *        its points. It is resized when needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     * @pre The two weights are finite, not negative and different, so that
     *      their sum is positive
     * @pre @p workspace and @p matrix share no storage with each other or
     *      with @p closest_points
     */
    void matrix_on(int direction,
                   const MultiIndex& element,
                   double weight_before,
                   double weight_after,
                   const Eigen::MatrixXd& closest_points,
                   Workspace& workspace,
                   Eigen::MatrixXd& matrix) const;

    /**
     * @brief Vector of the condition on the face after an element along a
     *        direction, with the values imposed at the points of the face
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param weight_before Weight a_b of the element before the face
     * @param weight_after Weight a_a of the element after the face
     * @param values Values to impose at the points of the face, of size
     *        (num_points,1), in the order of points_on()
     * @param workspace Scratch memory
     * @param vector Vector of the face, with an entry per test function of
     *        the face, as FunctionSpace::dofs_across() lists them. It is
     *        resized when needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     * @pre The two weights are finite, not negative and different, so that
     *      their sum is positive
     * @pre @p workspace and @p vector share no storage with each other or
     *      with @p values
     */
    void vector_on(int direction,
                   const MultiIndex& element,
                   double weight_before,
                   double weight_after,
                   const Eigen::MatrixXd& values,
                   Workspace& workspace,
                   Eigen::VectorXd& vector) const;

    /**
     * @brief Vector of the condition on the face after an element along a
     *        direction, with the values imposed at the closest points of a
     *        boundary
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param weight_before Weight a_b of the element before the face
     * @param weight_after Weight a_a of the element after the face
     * @param closest_points Coordinates of the closest point of the
     *        boundary to each point of the face, of size (d,num_points), in
     *        the order of points_on(). The penalty alone reads them: without
     *        one the vector takes them through @p values only
     * @param values Values to impose at the closest points, of size
     *        (num_points,1), in the same order
     * @param workspace Scratch memory
     * @param vector Vector of the face, as that of the values imposed at
     *        its points. It is resized when needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     * @pre The two weights are finite, not negative and different, so that
     *      their sum is positive
     * @pre @p workspace and @p vector share no storage with each other,
     *      with @p closest_points or with @p values
     */
    void vector_on(int direction,
                   const MultiIndex& element,
                   double weight_before,
                   double weight_after,
                   const Eigen::MatrixXd& closest_points,
                   const Eigen::MatrixXd& values,
                   Workspace& workspace,
                   Eigen::VectorXd& vector) const;

private:
    /**
     * @brief Mean along the normal of a face of a derivative of the
     *        functions of the face, at its knot: a column over those
     *        functions along the normal, with the shares of the two sides
     *
     * @param normal Direction k normal to the face
     * @param element Element before the face along the normal
     * @param order Order of the derivative along the normal
     * @param share_before Share of the element before the face
     * @param share_after Share of the element after the face
     * @param column Column of p_k + 1 + m entries, with the multiplicity m
     *        of the knot. It is resized when needed
     */
    void mean_along(int normal,
                    int element,
                    int order,
                    double share_before,
                    double share_after,
                    Eigen::MatrixXd& column) const;

    /**
     * @brief Factor of a direction in a table at the points of a face:
     *        along the normal a column over the functions of the face, and
     *        along any other direction the functions of the element at its
     *        points
     *
     * @param direction Direction l of the factor
     * @param normal Direction k normal to the face
     * @param element Element of the face along direction l
     * @param order Order of the derivative along direction l
     * @param column Factor along the normal
     * @return View of the factor, valid while the condition and the column
     *         live
     */
    Eigen::Map<const Eigen::MatrixXd> factor_on(
        int direction,
        int normal,
        int element,
        int order,
        const Eigen::MatrixXd& column) const noexcept;

    /**
     * @brief Fills the tables of a face at its points: T_N of the means of
     *        its functions, T_F W of those of their flux by the weights of
     *        the points, and those weights
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param shares Shares g and 1 - g of the two sides
     * @param workspace Scratch memory, which receives them
     */
    void tabulate_on(int direction,
                     const MultiIndex& element,
                     const std::array<double, 2>& shares,
                     Workspace& workspace) const;

    /**
     * @brief Fills the table T_S of the means of the functions of a face
     *        shifted to the closest points
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
     * @param shares Shares g and 1 - g of the two sides
     * @param closest_points Closest points, of size (d,num_points)
     * @param workspace Scratch memory, with the tables of tabulate_on(),
     *        which receives it
     */
    void shift_on(int direction,
                  const MultiIndex& element,
                  const std::array<double, 2>& shares,
                  const Eigen::MatrixXd& closest_points,
                  Workspace& workspace) const;

    /**
     * @brief Mean of the inverses of the lengths along the normal of the
     *        two elements of a face, 1 / h
     *
     * @param normal Direction k normal to the face
     * @param element Element before the face along the normal
     * @param shares Shares g and 1 - g of the two sides
     */
    double inverse_length_on(int normal,
                             int element,
                             const std::array<double, 2>& shares) const;

    /**
     * @brief Matrix of a face from its tables
     *
     * @param jump Jump j of the weights
     * @param penalty Factor beta |j| / h of the penalty, zero without one
     * @param shifted Table T_S, or T_N without a shift
     * @param workspace Scratch memory, with the tables of tabulate_on()
     * @param matrix Matrix of the face, resized when needed
     */
    void matrix_from(double jump,
                     double penalty,
                     const Eigen::MatrixXd& shifted,
                     Workspace& workspace,
                     Eigen::MatrixXd& matrix) const;

    /**
     * @brief Vector of a face from its tables
     *
     * @param jump Jump j of the weights
     * @param penalty Factor beta |j| / h of the penalty, zero without one
     * @param shifted Table T_S, or T_N without a shift
     * @param values Values to impose, of size (num_points,1)
     * @param workspace Scratch memory, with the tables of tabulate_on()
     * @param vector Vector of the face, resized when needed
     */
    void vector_from(double jump,
                     double penalty,
                     const Eigen::MatrixXd& shifted,
                     const Eigen::MatrixXd& values,
                     Workspace& workspace,
                     Eigen::VectorXd& vector) const;

    /// @brief Factor theta of the adjoint term. It is the first member, so
    ///        that the arguments are checked before anything is tabulated
    double theta_;

    /// @brief Basis of the space, whose functions the shift evaluates
    ///        beyond their elements
    TensorBSpline<d> basis_;

    /// @brief Flux of the formulation
    Flux<d> flux_;

    /// @brief Constant beta = chi (p_k + 1)^2 of the penalty on the faces
    ///        normal to each direction k, zero without a penalty
    std::array<double, d> penalties_;

    /// @brief Points of the rule of each direction, on [0, 1]
    std::array<std::vector<double>, d> rule_points_;

    /// @brief Weights of the rule of each direction
    std::array<std::vector<double>, d> rule_weights_;

    /// @brief Functions of each direction and their derivatives, up to the
    ///        largest order of the flux along it, at the points of the rule
    ///        on the elements of the calling rank
    std::vector<BSplineTable> at_points_;

    /// @brief The same at the end of each element of the rank that has an
    ///        element after it along the direction: the knot of the face
    ///        between the two, from the element before
    std::vector<BSplineTable> before_;

    /// @brief The same at the start of the element after each of those:
    ///        the knot of the face, from the element after
    std::vector<BSplineTable> after_;

    /// @brief Number of points that one product of the tables takes: few
    ///        enough for it to keep its scratch memory on the stack
    Eigen::Index points_per_product_;
};

extern template class SkeletonNitscheCondition<1>;
extern template class SkeletonNitscheCondition<2>;
extern template class SkeletonNitscheCondition<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP

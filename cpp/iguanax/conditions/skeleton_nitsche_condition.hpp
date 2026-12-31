/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP
#define IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "iguanax/conditions/flux.hpp"
#include "iguanax/forms/skeleton_bilinear_form.hpp"
#include "iguanax/forms/skeleton_linear_form.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Condition that imposes values on the faces where the weights of
 *        two elements differ, by Nitsche's method, through the flux
 *        conjugate to them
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
 *     -j <{{N}}, {{F(M)}}> - theta j <{{F(N)}}, {{M}}>
 *         + beta |j| / h <{{N}}, {{M}}>
 *     -theta j <{{F(N)}}, v> + beta |j| / h <{{N}}, v>
 *
 * integrated on the face: the consistency term, which integration by parts
 * leaves there, the adjoint term and the penalty. Both functions are of one
 * space, so the adjoint term is theta times the transpose of the matrix E
 * of the consistency term, and the matrix of a face is
 *
 *     E + theta E^T + J
 *
 * with J that of the penalty. A mean is the sum of the terms of its two
 * sides, so E takes four products of matrices per term of the flux, and J
 * four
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
 * With weights one and zero the condition is NitscheCondition on the face
 * of the element of weight one, term by term: the jump is one in absolute
 * value, the means are the quantities of that element, and h is its
 * length. For the Laplacian, on a face whose two elements have no other
 * face of the condition normal to the same direction, the symmetric method
 * is coercive when
 *
 *     chi > (p_k / (p_k + 1))^2 |j| / (a_b + a_a)
 *
 * which for weights one and zero is the bound of NitscheCondition on a
 * face with no opposite one, and for any other weights is less. The mean
 * of the inverses of the lengths is the one that gives this bound whatever
 * the lengths of the two elements
 *
 * The method is meant for functions that are continuous across the faces,
 * whose mean on a face is the function itself. The values are imposed at
 * the points of the faces, and the flux has constant coefficients
 *
 * Rank-local: a rank builds it for the faces of a space that belong to it,
 * those after its own elements, without communicating. It keeps nothing of
 * the space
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
        /// @brief Scratch memory of the forms of the matrix
        std::array<Eigen::MatrixXd, 3> tables;

        /// @brief Matrix of one form on a face
        Eigen::MatrixXd block;

        /// @brief Coefficients of the terms of the consistency form at the
        ///        points of a face, of size (num_points,num_terms)
        Eigen::MatrixXd consistency_coefficients;

        /// @brief Coefficients of the terms of the penalty form at the
        ///        points of a face, of size (num_points,4)
        Eigen::MatrixXd penalty_coefficients;

        /// @brief Sources of the terms of the vector at the points of a
        ///        face, of size (num_points,num_terms)
        Eigen::MatrixXd sources;

        /// @brief Scratch memory of the form of the vector
        std::array<Eigen::VectorXd, 2> vectors;
    };

    /**
     * @brief Tabulates the terms of the method for a space, on the faces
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
     *        direction, where the values to impose are given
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
     *        direction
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
     * @brief Vector of the condition on the face after an element along a
     *        direction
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

private:
    /// @brief Factor theta of the adjoint term. It is the first member, so
    ///        that the arguments are checked before anything is tabulated
    double theta_;

    /// @brief Constant beta = chi (p_k + 1)^2 of the penalty on the faces
    ///        normal to each direction k, zero without a penalty
    std::array<double, d> penalties_;

    /// @brief Number of points of a face normal to each direction
    std::array<Eigen::Index, d> num_points_;

    /// @brief Constant c_j of each term of the component of the flux along
    ///        each direction
    std::array<std::vector<double>, d> flux_constants_;

    /// @brief First element of the calling rank in each direction
    MultiIndex first_element_;

    /// @brief Length along each direction k of the elements that the rank
    ///        reads along it: its own, and the one after the last of them
    ///        where the grid goes on
    std::array<std::vector<double>, d> lengths_;

    /// @brief Form of the consistency term on the faces normal to each
    ///        direction, whose matrix is E: for each term of the flux, the
    ///        four pairs of sides of the two functions
    std::vector<SkeletonBilinearForm<d>> consistency_forms_;

    /// @brief Form of the penalty on the faces normal to each direction,
    ///        whose matrix is J, if there is a penalty: the four pairs of
    ///        sides of the two functions
    std::vector<SkeletonBilinearForm<d>> penalty_forms_;

    /// @brief Form of the vector on the faces normal to each direction:
    ///        the two sides of each term of the flux, for the adjoint term,
    ///        unless theta is zero, and then the two sides of the test
    ///        function, for the penalty, if there is one
    std::vector<SkeletonLinearForm<d>> vector_forms_;
};

extern template class SkeletonNitscheCondition<1>;
extern template class SkeletonNitscheCondition<2>;
extern template class SkeletonNitscheCondition<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_SKELETON_NITSCHE_CONDITION_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_NITSCHE_CONDITION_HPP
#define IGUANAX_CONDITIONS_NITSCHE_CONDITION_HPP

#include <array>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "iguanax/forms/bilinear_form.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Term of a flux: a constant by a derivative of the function M
 *
 *     c D^gamma M
 *
 * with the order gamma_l of the derivative along each direction l
 *
 * Replicated: every rank describes a flux with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct FluxTerm
{
    /// @brief Order gamma_l of the derivative of the function along each
    ///        direction
    std::array<int, d> orders;

    /// @brief Constant c
    double constant;
};

/**
 * @brief Flux of a formulation: the vector whose component along the outward
 *        normal of a boundary is conjugate to the values of the function
 *        there. Component k is the sum of its terms
 *
 * It is what integrating the form of the elements by parts leaves on a
 * face. A term of that form with the constant c, the derivative of order
 * one along direction k of the test function and the orders gamma of the
 * trial function gives the term {gamma, c} of component k. With e_l the
 * orders of one along direction l and zero along the others, the stiffness
 * of the Laplacian gives the gradient, the one term {e_k, 1} for each
 * component k, without the minus sign of a heat flux, and that of a
 * conductivity tensor K the terms {e_l, K_kl} of component k. In two
 * directions the gradient is
 *
 *     flux[0] = {FluxTerm<2>{{1, 0}, 1.0}};
 *     flux[1] = {FluxTerm<2>{{0, 1}, 1.0}};
 *
 * Replicated: every rank describes a formulation with the same flux
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
using Flux = std::array<std::vector<FluxTerm<d>>, d>;

/**
 * @brief Condition that imposes values on a face of the grid by Nitsche's
 *        method, through the flux conjugate to them
 *
 * On the face of the grid normal to direction k, the flux of a function M
 * along the outward normal is
 *
 *     F(M) = sign sum_{j} c_j D^{gamma_j} M
 *
 * with the terms of component k of the flux of the formulation, and the
 * sign -1 on the lower side and +1 on the upper one. With the test
 * functions N, the trial functions M and the values g to impose, the
 * condition adds to the matrix and to the vector of a problem
 *
 *     -<F(M), N> - theta <M, F(N)> + beta <M, N>
 *     -theta <g, F(N)> + beta <g, N>
 *
 * integrated on the face: the consistency term, which integration by parts
 * leaves there, the adjoint term and the penalty. Both functions are of one
 * space, so the adjoint term is theta times the transpose of the matrix E
 * of the consistency term, and the matrix of a face is
 *
 *     E + theta E^T + J
 *
 * with J that of the penalty: one product of matrices per term of the flux
 * and one for the penalty
 *
 * The factor theta of the adjoint term, from -1 to 1, chooses the method:
 * 1 gives the symmetric one, -1 the skew-symmetric one, also called
 * non-symmetric, and 0 the incomplete one. Only theta = 1 gives a symmetric
 * matrix. The penalty, which is here beta and not an order of a term, is
 *
 *     beta = chi (p + 1)^2 / h_n
 *
 * with the constant chi, and the degree p and the length h_n of the
 * elements of the face along its normal. For the Laplacian the method is
 * coercive when chi > ((1 + theta) / 2)^2 p / (p + 1): for the symmetric
 * one chi > p / (p + 1), a bound that one element between two opposite
 * faces with the condition attains and that any chi >= 1 satisfies, and
 * chi > p^2 / (p + 1)^2 when no element lies between two such faces. The
 * constant of a normal derivative in the flux, such as a conductivity,
 * multiplies those bounds, and the caller puts it in chi. A flux with
 * derivatives along the face may need more: up to about 1.6 times that
 * constant in two directions and 2.1 in three, on one element, for the
 * nearly singular tensors computed
 *
 * With theta = -1 any chi is stable, and chi = 0 leaves the penalty out:
 * the penalty-free method, stable by an inf-sup condition and not by
 * coercivity. For a flux with the normal derivative alone, the matrix of a
 * problem is then singular when its faces with the condition are all
 * either the two opposite faces of a direction of degree one with one
 * element, both with the condition, or faces of degree zero along their
 * normal
 *
 * The condition imposes the values of the functions of one space. Its flux
 * has constant coefficients, and the test functions have the flux of the
 * trial functions
 *
 * Rank-local: a rank builds it for its own elements of a space on a face of
 * the grid, without communicating. It keeps nothing of the space
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class NitscheCondition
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

        /// @brief Sources of the terms of the vector at the points of a
        ///        face, of size (num_points,num_terms)
        Eigen::MatrixXd sources;

        /// @brief Scratch memory of the form of the vector
        std::array<Eigen::VectorXd, 2> vectors;
    };

    /**
     * @brief Tabulates the terms of the method for a space on a face of the
     *        grid, on the elements of the calling rank that touch it
     *
     * @param space Space of the test and the trial functions
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of the grid
     * @param flux Flux of the formulation, of which the component along
     *        the direction of the face is taken
     * @param theta Factor of the adjoint term, in [-1, 1]: 1 for the
     *        symmetric method, -1 for the skew-symmetric one and 0 for the
     *        incomplete one
     * @param chi Constant of the penalty, given after theta: zero for the
     *        penalty-free method. The caller multiplies into it the
     *        constant of the normal derivative of the flux, such as a
     *        conductivity
     *
     * @pre face.direction lies in [0, d)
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
     * @throws std::invalid_argument If @p flux has no term along the
     *         direction of the face, which every rank finds alike
     */
    NitscheCondition(const FunctionSpace<d>& space,
                     const Quadrature<d>& quadrature,
                     const Face& face,
                     const Flux<d>& flux,
                     double theta,
                     double chi);

    /// @brief Face of the grid on which the condition imposes its values
    const Face& face() const noexcept { return consistency_form_.face(); }

    /**
     * @brief Points of the rule on the face of an element, where the values
     *        to impose are given
     *
     * @param element Index of the element in each direction
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     */
    void points_on(const MultiIndex& element, Eigen::MatrixXd& points) const;

    /**
     * @brief Matrix of the condition on the face of an element
     *
     * @param element Index of the element in each direction
     * @param workspace Scratch memory
     * @param matrix Matrix of the face, of size (num_active,num_active),
     *        with a row per test function and a column per trial function
     *        active on the element, both ordered as their multi-indices
     *        with direction 0 fastest. It is resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     * @pre @p workspace and @p matrix share no storage
     */
    void matrix_on(const MultiIndex& element,
                   Workspace& workspace,
                   Eigen::MatrixXd& matrix) const;

    /**
     * @brief Vector of the condition on the face of an element
     *
     * @param element Index of the element in each direction
     * @param values Values to impose at the points of the face, of size
     *        (num_points,1), in the order of points_on()
     * @param workspace Scratch memory
     * @param vector Vector of the face, with an entry per test function
     *        active on the element, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     * @pre @p workspace and @p vector share no storage with each other or
     *      with @p values
     */
    void vector_on(const MultiIndex& element,
                   const Eigen::MatrixXd& values,
                   Workspace& workspace,
                   Eigen::VectorXd& vector) const;

private:
    /// @brief Penalty beta of the face. It is the first member, so that the
    ///        arguments are checked before anything is tabulated
    double penalty_;

    /// @brief Factor theta of the adjoint term
    double theta_;

    /// @brief Form of the consistency term, whose matrix is E
    BilinearForm<d> consistency_form_;

    /// @brief Form of the penalty, whose matrix is J, if there is one
    std::optional<BilinearForm<d>> penalty_form_;

    /// @brief Form of the vector: the terms of the adjoint term, unless
    ///        theta is zero, and then that of the penalty, if there is one
    LinearForm<d> vector_form_;

    /// @brief Coefficients of the terms of the consistency form, which are
    ///        constants: ones, of size (num_points,num_terms)
    Eigen::MatrixXd consistency_ones_;

    /// @brief Coefficient of the term of the penalty form: ones, of size
    ///        (num_points,1)
    Eigen::MatrixXd penalty_ones_;

    /// @brief Factor of the values to impose in the source of each term of
    ///        the form of the vector, whose terms have no constant
    std::vector<double> factors_;
};

extern template class NitscheCondition<1>;
extern template class NitscheCondition<2>;
extern template class NitscheCondition<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_NITSCHE_CONDITION_HPP

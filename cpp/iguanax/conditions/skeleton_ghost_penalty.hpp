/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP
#define IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "iguanax/forms/skeleton_bilinear_form.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Ghost penalty on the faces between two elements: a penalty on the
 *        jumps of the normal derivatives of the functions across a face,
 *        which extends them smoothly from one element to the next
 *
 * Where the forms on the elements are multiplied by weights, a function
 * that only elements of weight zero hold has no equation, and one that
 * elements of small weights hold has a weak one. The penalty ties those
 * functions to their neighbours, so that the matrix of a problem is not
 * singular and its conditioning does not follow the weights
 *
 * On the face after an element along direction k, with the jump
 *
 *     [[f]] = f_a - f_b
 *
 * of a quantity f of the element after the face and of the one before it,
 * each taken from its side, the penalty adds to the matrix of a problem
 *
 *     sum_{l} kappa_l h^(2l - 1) <[[D_k^l N]], [[D_k^l M]]>
 *
 * integrated on the face, with the test functions N and the trial
 * functions M of one space. The sum runs over the orders l of the
 * derivatives along the normal that jump at the knot of the face: with the
 * degree p_k along the normal and the multiplicity r of that knot, the
 * orders from p_k - r + 1 to p_k. At a simple knot it is the order p_k
 * alone, and at one repeated p_k + 1 times, where the functions are
 * discontinuous, every order from zero. The constant of an order and the
 * length are
 *
 *     kappa_l = kappa / ((l!)^2 (2l + 1)),   h = (h_b + h_a) / 2
 *
 * with the constant kappa of the penalty and the lengths h_b and h_a along
 * the normal of the element before the face and of the one after it. The
 * divisor lets one constant act alike on the derivatives of every order
 *
 * The jumps vanish on a function that is one polynomial across the face,
 * and so on the solution of a problem that is smooth there, but not on the
 * functions of the space, whose derivatives jump: the penalty adds to the
 * discrete solution an error that grows with kappa, and that converges at
 * the orders of the degree. Its matrix is symmetric and positive
 * semidefinite. A jump is the difference of the terms of its two sides, so
 * an order takes four products of matrices. An order that does not jump at
 * the knot of a face adds exact zeros there
 *
 * The penalty reads no weights: an assembly gives it the faces on which
 * it acts
 *
 * Rank-local: a rank builds it for the faces of a space that belong to it,
 * those after its own elements, without communicating. It keeps nothing of
 * the space
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class SkeletonGhostPenalty
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Scratch memory of the penalty, which a caller keeps for every
     *        face. All of it is resized when needed
     */
    struct Workspace
    {
        /// @brief Scratch memory of the form of the matrix
        std::array<Eigen::MatrixXd, 3> tables;

        /// @brief Coefficients of the terms of the form at the points of a
        ///        face, of size (num_points,num_terms)
        Eigen::MatrixXd coefficients;
    };

    /**
     * @brief Tabulates the jumps of the functions of a space, on the faces
     *        normal to every direction that belong to the calling rank
     *
     * @param space Space of the test and the trial functions
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the normal of a face is not used on it
     * @param kappa Constant of the penalty, positive
     *
     * @throws std::invalid_argument If @p kappa is not finite or is not
     *         positive, which every rank finds alike
     */
    SkeletonGhostPenalty(const FunctionSpace<d>& space,
                         const Quadrature<d>& quadrature,
                         double kappa);

    /**
     * @brief Matrix of the penalty on the face after an element along a
     *        direction
     *
     * @param direction Direction k normal to the face
     * @param element Index in each direction of the element before the face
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
     * @pre @p workspace and @p matrix share no storage
     */
    void matrix_on(int direction,
                   const MultiIndex& element,
                   Workspace& workspace,
                   Eigen::MatrixXd& matrix) const;

private:
    /// @brief Degree p_k of the space along each direction
    std::array<int, d> degrees_;

    /// @brief Lowest order of the derivatives that the form of each
    ///        direction holds: the lowest that jumps at the knot of a face
    ///        of the calling rank
    std::array<int, d> lowest_orders_;

    /// @brief Number of points of a face normal to each direction
    std::array<Eigen::Index, d> num_points_;

    /// @brief First element of the calling rank in each direction
    MultiIndex first_element_;

    /// @brief Length along each direction k of the elements that the rank
    ///        reads along it: its own, and the one after the last of them
    ///        where the grid goes on
    std::array<std::vector<double>, d> lengths_;

    /// @brief Multiplicity along each direction k of the knot after each
    ///        element of the rank that has an element after it along k
    std::array<std::vector<int>, d> multiplicities_;

    /// @brief Form of the jumps on the faces normal to each direction: for
    ///        each order that it holds, the four pairs of sides of the two
    ///        functions
    std::vector<SkeletonBilinearForm<d>> forms_;
};

extern template class SkeletonGhostPenalty<1>;
extern template class SkeletonGhostPenalty<2>;
extern template class SkeletonGhostPenalty<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP

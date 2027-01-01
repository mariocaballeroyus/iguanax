/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP
#define IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP

#include <array>
#include <cstddef>
#include <vector>

#include <Eigen/Core>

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
 * semidefinite
 *
 * The constants and the length are the same all along a face, and a
 * function is a product of functions of one direction each. So the matrix
 * of a face is a Kronecker product: the matrix of the jumps at its knot
 * along the normal, its orders added up, by the mass matrix of its element
 * along every other direction. The penalty holds those matrices of each
 * direction, integrated once, and the matrix of a face is one product of
 * them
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
     * @brief Integrates the matrices of each direction: the matrix of the
     *        jumps at the knot after each element of the calling rank that
     *        has an element after it and, from two directions on, the mass
     *        matrix of each of its elements
     *
     * @param space Space of the test and the trial functions
     * @param quadrature Tensor-product rule of the elements, whose rule of
     *        each direction integrates the mass matrices of that direction.
     *        One of p_k + 1 points or more integrates them exactly. In one
     *        direction a face has no mass matrix, and the rule is not used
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
     * @param matrix Matrix of the face, with a row per test function and a
     *        column per trial function of the face: those active on the
     *        element or on the one after it, as
     *        FunctionSpace::dofs_across() lists them. It is resized when
     *        needed
     *
     * @pre @p direction lies in [0, d)
     * @pre @p element is one of the calling rank that has an element after
     *      it along the direction
     */
    void matrix_on(int direction,
                   const MultiIndex& element,
                   Eigen::MatrixXd& matrix) const;

private:
    /**
     * @brief Factor of a direction in the matrix of a face: the matrix of
     *        the jumps along the normal of the face, and the mass matrix of
     *        its element along any other direction
     *
     * @param direction Direction l of the factor
     * @param normal Direction k normal to the face
     * @param element Element of the face along direction l: the one before
     *        the face along its normal
     * @return View of the factor, valid while the penalty lives
     */
    Eigen::Map<const Eigen::MatrixXd> factor_on(int direction,
                                                int normal,
                                                int element) const noexcept;

    /// @brief First element of the calling rank in each direction
    MultiIndex first_element_;

    /// @brief Number of functions active on an element in each direction,
    ///        p_k + 1
    std::array<Eigen::Index, d> num_active_;

    /// @brief Mass matrices of each direction: element after element of the
    ///        calling rank, each of size (p_k+1,p_k+1) stored by columns.
    ///        None in one direction, where no face takes them
    std::array<std::vector<double>, d> masses_;

    /// @brief Matrices of the jumps of each direction: face after face, one
    ///        after each element of the calling rank that has an element
    ///        after it, each of size (p_k+1+r,p_k+1+r) stored by columns,
    ///        with the multiplicity r of its knot
    std::array<std::vector<double>, d> jumps_;

    /// @brief Number of functions of each of those faces along its normal,
    ///        p_k + 1 + r: those of the element before it, and those that
    ///        the element after it alone has
    std::array<std::vector<Eigen::Index>, d> num_across_;

    /// @brief Place among the matrices of the jumps of each direction where
    ///        that of each face starts
    std::array<std::vector<std::size_t>, d> jump_begin_;
};

extern template class SkeletonGhostPenalty<1>;
extern template class SkeletonGhostPenalty<2>;
extern template class SkeletonGhostPenalty<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_SKELETON_GHOST_PENALTY_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_SKELETON_BILINEAR_FORM_HPP
#define IGUANAX_FORMS_SKELETON_BILINEAR_FORM_HPP

#include <array>
#include <cstddef>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Term of a bilinear form on the face between two elements: a
 *        constant times the integral of a derivative of the test function N
 *        by a derivative of the trial function M, each taken from one of the
 *        two elements
 *
 *     c int kappa D^alpha N^s D^beta M^t
 *
 * with the orders alpha_k and beta_k of the derivatives along each direction
 * k, the sides s and t of the face from which the two functions are taken,
 * and the coefficient kappa of the term, given at the points of the face. A
 * function taken from a side has there its limits from the element of that
 * side, and is zero when it is not active on that element. A jump or a mean
 * across the face is the sum of the terms of its sides
 *
 * Replicated: every rank describes a form with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct SkeletonBilinearTerm
{
    /// @brief Side s of the face from which the test function is taken: the
    ///        element before it on the lower side, the one after it on the
    ///        upper side
    Side test_side;

    /// @brief Order alpha_k of the derivative of the test function along
    ///        each direction
    std::array<int, d> test_orders;

    /// @brief Side t of the face from which the trial function is taken
    Side trial_side;

    /// @brief Order beta_k of the derivative of the trial function along
    ///        each direction
    std::array<int, d> trial_orders;

    /// @brief Constant c
    double constant;
};

/**
 * @brief Bilinear form between two tensor-product spline spaces, integrated
 *        on the faces between two elements, with each function taken from
 *        either element, from the values of its coefficients at the points
 *        of the face
 *
 * A face normal to direction k lies between an element, before it, and the
 * element after it along k. Its functions are those active on either
 * element. Along k the element before has p_k + 1 of them and the element
 * after starts m functions later, with m the multiplicity of the knot
 * between the two, so the face has p_k + 1 + m, and p_l + 1 along every
 * other direction l. They are ordered as their multi-indices with
 * direction 0 fastest, as FunctionSpace::dofs_across() lists them, and none
 * is repeated
 *
 * The rule of a face is that of its two elements with one point along k:
 * the knot between them, with the weight one. Along the other directions
 * the form holds the factors of a face of one element,
 *
 *     F_l[r, q] = v_q D^alpha N_r(u_q),    G_l[s, q] = D^beta M_s(u_q)
 *
 * and along k, for each side, a column over the functions of the face: on
 * the lower side the derivatives at the knot of the functions of the
 * element before, from inside it, and zeros for the m functions that the
 * element after alone has. On the upper side, zeros for the m functions
 * that the element before alone has, and the derivatives of the functions
 * of the element after, from inside it. The Kronecker products of the
 * factors of a term are then its tables over the functions of the face,
 *
 *     T = F_{d-1} x ... x F_0,    U = G_{d-1} x ... x G_0
 *
 * of sizes (num_test,num_points) and (num_trial,num_points), and with the
 * constant c_t of a term and its coefficient kappa_t at the points, the
 * matrix of a face is
 *
 *     A = sum_{t} c_t T_t diag(kappa_t) U_t^T
 *
 * Where the multiplicity of the knots changes from one face to the next,
 * so does the size of that matrix
 *
 * Rank-local: a rank builds it for a box of elements, or for the faces of
 * two spaces that belong to it, without communicating. It keeps nothing of
 * the bases or the spaces it was built from
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class SkeletonBilinearForm
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Tabulates the factors of both bases on the face after each
     *        element of a box along a direction
     *
     * @param test Basis of the test functions, the rows
     * @param trial Basis of the trial functions, the columns
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction is not used
     * @param direction Direction k normal to the faces
     * @param terms Terms of the form
     *
     * @pre @p test and @p trial have the same elements
     * @pre @p direction lies in [0, d)
     * @pre 0 <= begin[l] <= end[l] <= number of elements of direction l,
     *      and along the direction every element of the box has one after
     *      it: end[k] is less than the number of elements
     * @pre @p terms is not empty, and its orders are not negative
     */
    SkeletonBilinearForm(const TensorBSpline<d>& test,
                         const TensorBSpline<d>& trial,
                         const MultiIndex& begin,
                         const MultiIndex& end,
                         const Quadrature<d>& quadrature,
                         int direction,
                         std::vector<SkeletonBilinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of two spaces on the faces normal to a
     *        direction that belong to the calling rank
     *
     * A face between two elements belongs to the rank of the element before
     * it. So the box is that of the elements of the rank, without those
     * that end the grid along the direction, and the element after the last
     * ones may be of another rank. It is empty along the direction on a
     * rank with the last element of the grid alone
     *
     * @param test Space of the test functions, the rows
     * @param trial Space of the trial functions, the columns
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction is not used
     * @param direction Direction k normal to the faces
     * @param terms Terms of the form
     *
     * @pre @p direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     *
     * @throws std::invalid_argument If the two spaces have not the same
     *         elements, which every rank finds alike
     */
    SkeletonBilinearForm(const FunctionSpace<d>& test,
                         const FunctionSpace<d>& trial,
                         const Quadrature<d>& quadrature,
                         int direction,
                         std::vector<SkeletonBilinearTerm<d>> terms);

    /// @brief Number of terms of the form, each with its own coefficient
    int num_terms() const noexcept { return static_cast<int>(terms_.size()); }

    /// @brief Direction k normal to the faces of the form
    int direction() const noexcept { return direction_; }

    /**
     * @brief Points of the rule on the face after an element, where the
     *        coefficients are given
     *
     * @param element Index in each direction of the element before the face
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre element[l] lies in [begin[l], end[l])
     */
    void points_on(const MultiIndex& element, Eigen::MatrixXd& points) const;

    /**
     * @brief Matrix of the form on the face after an element
     *
     * @param element Index in each direction of the element before the face
     * @param values Coefficients at the points of the face, of size
     *        (num_points,num_terms), with one column per term and the
     *        points in the order of points_on()
     * @param workspace Scratch memory, resized when needed
     * @param matrix Matrix of the face, of size (num_test,num_trial), with
     *        a row per test function and a column per trial function of
     *        the face: those active on the element or on the one after it,
     *        both ordered as their multi-indices with direction 0 fastest.
     *        It is resized when needed
     *
     * @pre element[l] lies in [begin[l], end[l])
     * @pre @p workspace and @p matrix share no storage with each other or
     *      with @p values
     */
    void matrix_on(const MultiIndex& element,
                   const Eigen::MatrixXd& values,
                   std::array<Eigen::MatrixXd, 3>& workspace,
                   Eigen::MatrixXd& matrix) const;

private:
    /**
     * @brief Factor of the test functions of a direction on one of its
     *        elements, for a side and an order
     *
     * @param direction Direction index l
     * @param element Element index in that direction: along the direction
     *        of the form, that of the element before the face
     * @param side Side of the face from which the functions are taken,
     *        which only the factor of the direction of the form reads
     * @param order Order alpha of the derivative of the test functions
     * @return View of F_l, of size (p_l+1,n_l), or along the direction of
     *         the form a column over the functions of the face, valid
     *         while the form lives
     */
    Eigen::Map<const Eigen::MatrixXd> test_factor_on(int direction,
                                                     int element,
                                                     Side side,
                                                     int order) const noexcept;

    /**
     * @brief Factor of the trial functions of a direction on one of its
     *        elements, for a side and an order
     *
     * @param direction Direction index l
     * @param element Element index in that direction: along the direction
     *        of the form, that of the element before the face
     * @param side Side of the face from which the functions are taken,
     *        which only the factor of the direction of the form reads
     * @param order Order beta of the derivative of the trial functions
     * @return View of G_l, of size (p'_l+1,n_l), or along the direction of
     *         the form a column over the functions of the face, valid
     *         while the form lives
     */
    Eigen::Map<const Eigen::MatrixXd> trial_factor_on(int direction,
                                                      int element,
                                                      Side side,
                                                      int order) const noexcept;

    /// @brief Terms of the form
    std::vector<SkeletonBilinearTerm<d>> terms_;

    /// @brief Direction k normal to the faces
    int direction_;

    /// @brief First element of the box in each direction
    MultiIndex begin_;

    /// @brief Number of orders held for each basis, one more than the
    ///        largest order of the terms
    int num_orders_;

    /// @brief Number of test functions active on an element in each
    ///        direction, p_l + 1
    std::array<Eigen::Index, d> num_test_;

    /// @brief Number of trial functions active on an element in each
    ///        direction, p'_l + 1
    std::array<Eigen::Index, d> num_trial_;

    /// @brief Number of points n_l of a face in each direction, one along
    ///        the direction normal to it
    std::array<Eigen::Index, d> num_points_;

    /// @brief Number of points that one product of the tables takes: few
    ///        enough for it to keep its scratch memory on the stack
    Eigen::Index points_per_product_;

    /// @brief Factors of the test functions of each direction. Along the
    ///        directions of a face: element after element and order after
    ///        order, each a matrix of size (p_l+1,n_l) stored by columns.
    ///        Along the direction of the form: face after face, the lower
    ///        side and then the upper one, order after order, each a column
    ///        over the functions of the face
    std::array<std::vector<double>, d> test_factors_;

    /// @brief Factors of the trial functions of each direction, stored
    ///        alike
    std::array<std::vector<double>, d> trial_factors_;

    /// @brief Place among the factors of the test functions of the
    ///        direction of the form where those of each face start,
    ///        followed by their size
    std::vector<std::size_t> test_face_begin_;

    /// @brief Place among the factors of the trial functions of the
    ///        direction of the form where those of each face start,
    ///        followed by their size
    std::vector<std::size_t> trial_face_begin_;

    /// @brief Coordinates of the points of each direction, element after
    ///        element, n_l of them each: along the direction of the form,
    ///        the knot after each element
    std::array<std::vector<double>, d> coordinates_;
};

extern template class SkeletonBilinearForm<1>;
extern template class SkeletonBilinearForm<2>;
extern template class SkeletonBilinearForm<3>;

} // namespace iguanax

#endif // IGUANAX_FORMS_SKELETON_BILINEAR_FORM_HPP

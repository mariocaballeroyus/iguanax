/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_SKELETON_LINEAR_FORM_HPP
#define IGUANAX_FORMS_SKELETON_LINEAR_FORM_HPP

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
 * @brief Term of a linear form on the face between two elements: the
 *        integral of a source by a derivative of the test function N, taken
 *        from one of the two elements
 *
 *     int f D^alpha N^s
 *
 * with the orders alpha_k of the derivative along each direction k, the
 * side s of the face from which the test function is taken, and the source
 * f of the term, given at the points of the face. A function taken from a
 * side has there its limits from the element of that side, and is zero when
 * it is not active on that element
 *
 * Replicated: every rank describes a form with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct SkeletonLinearTerm
{
    /// @brief Side s of the face from which the test function is taken: the
    ///        element before it on the lower side, the one after it on the
    ///        upper side
    Side test_side;

    /// @brief Order alpha_k of the derivative of the test function along
    ///        each direction
    std::array<int, d> test_orders;
};

/**
 * @brief Linear form on a tensor-product spline space, integrated on the
 *        faces between two elements, with the test function taken from
 *        either element, from the values of its sources at the points of
 *        the face
 *
 * The faces, their functions and their rule are those of
 * SkeletonBilinearForm: the functions of a face normal to direction k are
 * those active on the element before it or on the one after it, once each,
 * ordered as their multi-indices with direction 0 fastest, and its rule
 * has one point along k, the knot between the two, with the weight one. The
 * form holds the factors of the test functions,
 *
 *     F_l[r, q] = v_q D^alpha N_r(u_q)
 *
 * along the directions of the face, and along k, for each side, a column
 * over the functions of the face, with zeros for those that the element of
 * the other side alone has. With the source f_t of a term at the points,
 * the vector of a face is
 *
 *     b = sum_{t} (F_{d-1} x ... x F_0) f_t
 *
 * with the factors of the orders and the side of each term, applied one
 * direction at a time
 *
 * Rank-local: a rank builds it for a box of elements, or for the faces of a
 * space that belong to it, without communicating. It keeps nothing of the
 * basis or the space it was built from
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class SkeletonLinearForm
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Tabulates the factors of a basis on the face after each
     *        element of a box along a direction
     *
     * @param test Basis of the test functions
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction is not used
     * @param direction Direction k normal to the faces
     * @param terms Terms of the form
     *
     * @pre @p direction lies in [0, d)
     * @pre 0 <= begin[l] <= end[l] <= number of elements of direction l,
     *      and along the direction every element of the box has one after
     *      it: end[k] is less than the number of elements
     * @pre @p terms is not empty, and its orders are not negative
     */
    SkeletonLinearForm(const TensorBSpline<d>& test,
                       const MultiIndex& begin,
                       const MultiIndex& end,
                       const Quadrature<d>& quadrature,
                       int direction,
                       std::vector<SkeletonLinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of a space on the faces normal to a
     *        direction that belong to the calling rank
     *
     * A face between two elements belongs to the rank of the element before
     * it. So the box is that of the elements of the rank, without those
     * that end the grid along the direction, and the element after the last
     * ones may be of another rank
     *
     * @param test Space of the test functions
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction is not used
     * @param direction Direction k normal to the faces
     * @param terms Terms of the form
     *
     * @pre @p direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     */
    SkeletonLinearForm(const FunctionSpace<d>& test,
                       const Quadrature<d>& quadrature,
                       int direction,
                       std::vector<SkeletonLinearTerm<d>> terms);

    /// @brief Number of terms of the form, each with its own source
    int num_terms() const noexcept { return static_cast<int>(terms_.size()); }

    /// @brief Direction k normal to the faces of the form
    int direction() const noexcept { return direction_; }

    /**
     * @brief Points of the rule on the face after an element, where the
     *        sources are given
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
     * @brief Vector of the form on the face after an element
     *
     * @param element Index in each direction of the element before the face
     * @param values Sources at the points of the face, of size
     *        (num_points,num_terms), with one column per term and the
     *        points in the order of points_on()
     * @param workspace Scratch memory, resized when needed
     * @param vector Vector of the face, with an entry per test function of
     *        the face: those active on the element or on the one after it,
     *        ordered as their multi-indices with direction 0 fastest. It is
     *        resized when needed
     *
     * @pre element[l] lies in [begin[l], end[l])
     * @pre @p workspace and @p vector share no storage with each other or
     *      with @p values
     */
    void vector_on(const MultiIndex& element,
                   const Eigen::MatrixXd& values,
                   std::array<Eigen::VectorXd, 2>& workspace,
                   Eigen::VectorXd& vector) const;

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
    Eigen::Map<const Eigen::MatrixXd> factor_on(int direction,
                                                int element,
                                                Side side,
                                                int order) const noexcept;

    /// @brief Terms of the form
    std::vector<SkeletonLinearTerm<d>> terms_;

    /// @brief Direction k normal to the faces
    int direction_;

    /// @brief First element of the box in each direction
    MultiIndex begin_;

    /// @brief Number of orders held, one more than the largest order of the
    ///        terms
    int num_orders_;

    /// @brief Number of test functions active on an element in each
    ///        direction, p_l + 1
    std::array<Eigen::Index, d> num_test_;

    /// @brief Number of points n_l of a face in each direction, one along
    ///        the direction normal to it
    std::array<Eigen::Index, d> num_points_;

    /// @brief Factors of the test functions of each direction. Along the
    ///        directions of a face: element after element and order after
    ///        order, each a matrix of size (p_l+1,n_l) stored by columns.
    ///        Along the direction of the form: face after face, the lower
    ///        side and then the upper one, order after order, each a column
    ///        over the functions of the face
    std::array<std::vector<double>, d> factors_;

    /// @brief Place among the factors of the direction of the form where
    ///        those of each face start, followed by their size
    std::vector<std::size_t> face_begin_;

    /// @brief Coordinates of the points of each direction, element after
    ///        element, n_l of them each: along the direction of the form,
    ///        the knot after each element
    std::array<std::vector<double>, d> coordinates_;
};

extern template class SkeletonLinearForm<1>;
extern template class SkeletonLinearForm<2>;
extern template class SkeletonLinearForm<3>;

} // namespace iguanax

#endif // IGUANAX_FORMS_SKELETON_LINEAR_FORM_HPP

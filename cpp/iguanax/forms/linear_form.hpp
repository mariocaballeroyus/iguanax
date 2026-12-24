/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_LINEAR_FORM_HPP
#define IGUANAX_FORMS_LINEAR_FORM_HPP

#include <array>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Term of a linear form: the integral of a source f by a derivative
 *        of the test function N
 *
 *     int f(u) D^alpha N(u) du
 *
 * with the order alpha_k of the derivative along each direction k. Each term
 * has a source of its own: the load vector is one term of orders zero, and
 * the integral of a vector g by the gradient of N one term per direction, of
 * order one along it, with that component of g as its source
 *
 * Replicated: every rank describes a form with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct LinearTerm
{
    /// @brief Order alpha_k of the derivative of the test function along
    ///        each direction
    std::array<int, d> test_orders;
};

/**
 * @brief Linear form on a tensor-product spline space, integrated from the
 *        values of its sources at the points of a tensor-product rule
 *
 * On a box element the points of the rule form a grid, on which a test
 * function is the product of one value per direction. With the test
 * functions N_r active on an element of direction k, and the points u_q and
 * weights v_q of its rule there, the form holds the factor
 *
 *     F_k[r, q] = v_q D^alpha N_r(u_q)
 *
 * of every order alpha, computed once, at construction. The element vector
 * is the sum over the terms of the Kronecker product of the factors of each
 * direction, applied by sum factorization to the source f_t of the term at
 * the points,
 *
 *     b = sum_{t} (F_{d-1} x ... x F_0) f_t
 *
 * The sources are arbitrary functions: only the rule is a tensor product
 *
 * A form may integrate on one face of each element instead. The rule of a
 * face is that of its element with one point along the direction normal to
 * the face: the end of the element on that side, whose coordinate is the
 * knot itself, with the weight one, so that no length is integrated along
 * that direction. The factor of that direction is then the column
 *
 *     F_k[r, 0] = D^alpha N_r(end)
 *
 * of the limits from inside the element, and all the rest stays as it is.
 * In one direction the face is that point alone
 *
 * Rank-local: a rank builds it for a box of elements, or for its own
 * elements of a space, without communicating. It keeps nothing of the basis
 * or the space it was built from
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class LinearForm
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Tabulates the factors of each direction, on a box of elements
     *
     * @param test Basis of the test functions
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements
     * @param terms Terms of the form
     *
     * @pre 0 <= begin[k] <= end[k] <= number of elements of direction k
     * @pre @p terms is not empty, and its orders are not negative
     */
    LinearForm(const TensorBSpline<d>& test,
               const MultiIndex& begin,
               const MultiIndex& end,
               const Quadrature<d>& quadrature,
               std::vector<LinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of each direction on one face of each
     *        element of a box
     *
     * An assembly takes such a form on the elements of the rank that touch
     * that face of the grid alone, which the box must hold
     *
     * @param test Basis of the test functions
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of each element on which the form integrates
     * @param terms Terms of the form
     *
     * @pre 0 <= begin[k] <= end[k] <= number of elements of direction k
     * @pre face.direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     */
    LinearForm(const TensorBSpline<d>& test,
               const MultiIndex& begin,
               const MultiIndex& end,
               const Quadrature<d>& quadrature,
               const Face& face,
               std::vector<LinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of each direction for a space, on the
     *        elements of the calling rank
     *
     * It is the form of the basis of the space on the box of elements that
     * the calling rank owns, which an assembly on that space takes
     *
     * @param test Space of the test functions
     * @param quadrature Tensor-product rule of the elements
     * @param terms Terms of the form
     *
     * @pre @p terms is not empty, and its orders are not negative
     */
    LinearForm(const FunctionSpace<d>& test,
               const Quadrature<d>& quadrature,
               std::vector<LinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of each direction for a space on a face
     *        of the grid, on the elements of the calling rank that touch it
     *
     * It is the form of the basis of the space on the faces of the box of
     * elements that the calling rank owns on that face of the grid, which
     * an assembly on that space takes. The box is empty on a rank away
     * from that face
     *
     * @param test Space of the test functions
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of the grid
     * @param terms Terms of the form
     *
     * @pre face.direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     */
    LinearForm(const FunctionSpace<d>& test,
               const Quadrature<d>& quadrature,
               const Face& face,
               std::vector<LinearTerm<d>> terms);

    /// @brief Number of terms of the form, each with its own source
    int num_terms() const noexcept { return static_cast<int>(terms_.size()); }

    /// @brief Face of each element on which the form integrates, or none
    ///        when it integrates on the elements themselves
    const std::optional<Face>& face() const noexcept { return face_; }

    /**
     * @brief Points of the rule on an element, or on its face, where the
     *        sources are given
     *
     * @param element Index of the element in each direction
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre element[k] lies in [begin[k], end[k])
     */
    void points_on(const MultiIndex& element, Eigen::MatrixXd& points) const;

    /**
     * @brief Vector of the form on an element, or on its face
     *
     * @param element Index of the element in each direction
     * @param values Sources at the points of the element, or of its face,
     *        of size (num_points,num_terms), with one column per term and
     *        the points in the order of points_on()
     * @param workspace Scratch memory, resized when needed
     * @param vector Element vector, with an entry per test function active
     *        on the element, ordered as their multi-indices with direction
     *        0 fastest. It is resized when needed
     *
     * @pre element[k] lies in [begin[k], end[k])
     * @pre @p workspace and @p vector share no storage with each other or
     *      with @p values
     */
    void vector_on(const MultiIndex& element,
                   const Eigen::MatrixXd& values,
                   std::array<Eigen::VectorXd, 2>& workspace,
                   Eigen::VectorXd& vector) const;

private:
    /**
     * @brief Tabulates the factors of each direction on a box of elements,
     *        or on one face of each of them when a face is given
     *
     * The public constructors on a box delegate to it
     *
     * @param test Basis of the test functions
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements
     * @param face Face of each element on which the form integrates, if
     *        any
     * @param terms Terms of the form
     */
    LinearForm(const TensorBSpline<d>& test,
               const MultiIndex& begin,
               const MultiIndex& end,
               const Quadrature<d>& quadrature,
               const std::optional<Face>& face,
               std::vector<LinearTerm<d>> terms);

    /**
     * @brief Factor of a direction on one of its elements, for an order
     *
     * @param direction Direction index k
     * @param element Element index in that direction
     * @param order Order alpha of the derivative of the test functions
     * @return View of F_k, of size (p_k+1,n_k), valid while the form lives
     */
    Eigen::Map<const Eigen::MatrixXd> factor_on(int direction,
                                                int element,
                                                int order) const noexcept;

    /// @brief Terms of the form
    std::vector<LinearTerm<d>> terms_;

    /// @brief Face of each element on which the form integrates, if any
    std::optional<Face> face_;

    /// @brief First element of the box in each direction
    MultiIndex begin_;

    /// @brief Number of orders held, one more than the largest order of the
    ///        terms
    int num_orders_;

    /// @brief Number of test functions active on an element in each
    ///        direction, p_k + 1
    std::array<Eigen::Index, d> num_test_;

    /// @brief Number of points n_k of an element in each direction, one
    ///        along the direction normal to a face
    std::array<Eigen::Index, d> num_points_;

    /// @brief Factors of each direction: element after element and order
    ///        after order, each a matrix of size (p_k+1,n_k) stored by
    ///        columns
    std::array<std::vector<double>, d> factors_;

    /// @brief Coordinates of the points of each direction, element after
    ///        element, n_k of them each
    std::array<std::vector<double>, d> coordinates_;
};

extern template class LinearForm<1>;
extern template class LinearForm<2>;
extern template class LinearForm<3>;

} // namespace iguanax

#endif // IGUANAX_FORMS_LINEAR_FORM_HPP

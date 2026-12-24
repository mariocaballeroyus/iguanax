/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_BILINEAR_FORM_HPP
#define IGUANAX_FORMS_BILINEAR_FORM_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/forms/bilinear_term.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Bilinear form between two tensor-product spline spaces, integrated
 *        on one face of each element from the values of its coefficients at
 *        the points of the face
 *
 * The rule of a face is that of its element with one point along the
 * direction normal to the face: the end of the element on that side, whose
 * coordinate is the knot itself, with the weight one, so that no length is
 * integrated along that direction. With the test functions N_r and the
 * trial functions M_s active on an element of direction k, and the points
 * u_q and weights v_q of that rule there, the form holds the factors
 *
 *     F_k[r, q] = v_q D^alpha N_r(u_q),    G_k[s, q] = D^beta M_s(u_q)
 *
 * of every order, computed once, at construction. Their Kronecker products
 * are the tables of the functions at the points of a face,
 *
 *     T = F_{d-1} x ... x F_0,    U = G_{d-1} x ... x G_0
 *
 * of sizes (num_test,num_points) and (num_trial,num_points). With the
 * constant c_t of a term and its coefficient kappa_t at the points, the
 * matrix of a face is
 *
 *     A = sum_{t} c_t T_t diag(kappa_t) U_t^T
 *
 * The coefficients are arbitrary functions: only the rule is a tensor
 * product. The form integrates on faces only: on the elements themselves, a
 * form with constant coefficients is a SeparableBilinearForm
 *
 * Rank-local: a rank builds it for a box of elements, or for its own
 * elements of two spaces on a face of the grid, without communicating. It
 * keeps nothing of the bases or the spaces it was built from
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class BilinearForm
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Tabulates the factors of both bases on one face of each
     *        element of a box
     *
     * An assembly takes such a form on the elements of the rank that touch
     * that face of the grid alone, which the box must hold
     *
     * @param test Basis of the test functions, the rows
     * @param trial Basis of the trial functions, the columns
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of each element on which the form integrates
     * @param terms Terms of the form
     *
     * @pre @p test and @p trial have the same elements
     * @pre 0 <= begin[k] <= end[k] <= number of elements of direction k
     * @pre face.direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     */
    BilinearForm(const TensorBSpline<d>& test,
                 const TensorBSpline<d>& trial,
                 const MultiIndex& begin,
                 const MultiIndex& end,
                 const Quadrature<d>& quadrature,
                 const Face& face,
                 std::vector<BilinearTerm<d>> terms);

    /**
     * @brief Tabulates the factors of two spaces on a face of the grid, on
     *        the elements of the calling rank that touch it
     *
     * It is the form of the bases of the two spaces on the faces of the box
     * of elements that the calling rank owns on that face of the grid,
     * which an assembly on those spaces takes. The box is empty on a rank
     * away from that face
     *
     * @param test Space of the test functions, the rows
     * @param trial Space of the trial functions, the columns
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of the grid
     * @param terms Terms of the form
     *
     * @pre face.direction lies in [0, d)
     * @pre @p terms is not empty, and its orders are not negative
     *
     * @throws std::invalid_argument If the two spaces have not the same
     *         elements, which every rank finds alike
     */
    BilinearForm(const FunctionSpace<d>& test,
                 const FunctionSpace<d>& trial,
                 const Quadrature<d>& quadrature,
                 const Face& face,
                 std::vector<BilinearTerm<d>> terms);

    /// @brief Number of terms of the form, each with its own coefficient
    int num_terms() const noexcept { return static_cast<int>(terms_.size()); }

    /// @brief Face of each element on which the form integrates
    const Face& face() const noexcept { return face_; }

    /**
     * @brief Points of the rule on the face of an element, where the
     *        coefficients are given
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
     * @brief Matrix of the form on the face of an element
     *
     * @param element Index of the element in each direction
     * @param values Coefficients at the points of the face, of size
     *        (num_points,num_terms), with one column per term and the
     *        points in the order of points_on()
     * @param workspace Scratch memory, resized when needed
     * @param matrix Matrix of the face, of size (num_test,num_trial), with
     *        a row per test function and a column per trial function
     *        active on the element, both ordered as their multi-indices
     *        with direction 0 fastest. It is resized when needed
     *
     * @pre element[k] lies in [begin[k], end[k])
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
     *        elements, for an order
     *
     * @param direction Direction index k
     * @param element Element index in that direction
     * @param order Order alpha of the derivative of the test functions
     * @return View of F_k, of size (p_k+1,n_k), valid while the form lives
     */
    Eigen::Map<const Eigen::MatrixXd> test_factor_on(int direction,
                                                     int element,
                                                     int order) const noexcept;

    /**
     * @brief Factor of the trial functions of a direction on one of its
     *        elements, for an order
     *
     * @param direction Direction index k
     * @param element Element index in that direction
     * @param order Order beta of the derivative of the trial functions
     * @return View of G_k, of size (p'_k+1,n_k), valid while the form lives
     */
    Eigen::Map<const Eigen::MatrixXd> trial_factor_on(int direction,
                                                      int element,
                                                      int order) const noexcept;

    /// @brief Terms of the form
    std::vector<BilinearTerm<d>> terms_;

    /// @brief Face of each element on which the form integrates
    Face face_;

    /// @brief First element of the box in each direction
    MultiIndex begin_;

    /// @brief Number of orders held for each basis, one more than the
    ///        largest order of the terms
    int num_orders_;

    /// @brief Number of test functions active on an element in each
    ///        direction, p_k + 1
    std::array<Eigen::Index, d> num_test_;

    /// @brief Number of trial functions active on an element in each
    ///        direction, p'_k + 1
    std::array<Eigen::Index, d> num_trial_;

    /// @brief Number of points n_k of a face in each direction, one along
    ///        the direction normal to it
    std::array<Eigen::Index, d> num_points_;

    /// @brief Number of points that one product of the tables takes: few
    ///        enough for it to keep its scratch memory on the stack
    Eigen::Index points_per_product_;

    /// @brief Factors of the test functions of each direction: element
    ///        after element and order after order, each a matrix of size
    ///        (p_k+1,n_k) stored by columns
    std::array<std::vector<double>, d> test_factors_;

    /// @brief Factors of the trial functions of each direction, stored
    ///        alike, each of size (p'_k+1,n_k)
    std::array<std::vector<double>, d> trial_factors_;

    /// @brief Coordinates of the points of each direction, element after
    ///        element, n_k of them each
    std::array<std::vector<double>, d> coordinates_;
};

extern template class BilinearForm<1>;
extern template class BilinearForm<2>;
extern template class BilinearForm<3>;

} // namespace iguanax

#endif // IGUANAX_FORMS_BILINEAR_FORM_HPP

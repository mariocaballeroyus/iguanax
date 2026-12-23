/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_FORMS_SEPARABLE_BILINEAR_FORM_HPP
#define IGUANAX_FORMS_SEPARABLE_BILINEAR_FORM_HPP

#include <array>
#include <vector>

#include <Eigen/Core>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Term of a bilinear form: a constant times the integral of a
 *        derivative of the test function N by a derivative of the trial
 *        function M
 *
 *     c int D^alpha N(u) D^beta M(u) du
 *
 * with the orders alpha_k and beta_k of the derivatives along each direction
 * k. The mass matrix is one term of orders zero, and the Laplacian one term
 * per direction, of order one along it for both functions
 *
 * Replicated: every rank describes a form with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct BilinearTerm
{
    /// @brief Order alpha_k of the derivative of the test function along
    ///        each direction
    std::array<int, d> test_orders;

    /// @brief Order beta_k of the derivative of the trial function along
    ///        each direction
    std::array<int, d> trial_orders;

    /// @brief Constant coefficient c
    double coefficient;
};

/**
 * @brief Bilinear form between two tensor-product spline spaces whose
 *        integrals separate into one per direction
 *
 * On a box element, with constant coefficients, the integral of a term is
 * the product of one integral per direction. With the test functions N_r
 * and the trial functions M_s active on an element of direction k, and the
 * points u_q and weights v_q of its rule there, that integral is
 *
 *     A_k[r, s] = sum_{q=0}^{n-1} v_q D^alpha N_r(u_q) D^beta M_s(u_q)
 *
 * for the orders alpha and beta of the term along the direction. These
 * matrices are computed once, at construction, and the element matrix is
 * the sum over the terms of their Kronecker products,
 *
 *     A = sum_{t} c_t (A_{d-1} x ... x A_0)
 *
 * A form is not separable when the weights of its rule are not products of
 * one weight per direction, or when a coefficient or the geometry varies
 * inside the element
 *
 * The same integrals, added over the elements e of the support of a test
 * function N_i, give its row: the matrix of the form on a whole box is
 * itself a sum of Kronecker products, of the matrices G_k of each direction,
 *
 *     G_k[i, j] = sum_{e} A_k[r, s]
 *
 * with r and s the places of N_i and M_j among the functions active on e.
 * The rows of G_k are computed at construction as well
 *
 * Rank-local: a rank builds it for a box of elements, or for its own
 * elements of two spaces, without communicating. It keeps nothing of the
 * bases or the spaces it was built from
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class SeparableBilinearForm
{
public:
    /// @brief Index in each direction of an element or of a function
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Integrates the terms of a form in each direction, on a box of
     *        elements
     *
     * In each direction it integrates as well the elements of the supports
     * of the test functions active on the box, at most p_k on each side of
     * it, so that the rows of those functions are whole
     *
     * @param test Basis of the test functions, the rows
     * @param trial Basis of the trial functions, the columns
     * @param begin First element of the box in each direction
     * @param end One past the last element of the box in each direction
     * @param quadrature Tensor-product rule of the elements
     * @param terms Terms of the form
     *
     * @pre @p test and @p trial have the same elements
     * @pre 0 <= begin[k] <= end[k] <= number of elements of direction k
     * @pre @p terms is not empty, and its orders are not negative
     */
    SeparableBilinearForm(const TensorBSpline<d>& test,
                          const TensorBSpline<d>& trial,
                          const MultiIndex& begin,
                          const MultiIndex& end,
                          const Quadrature<d>& quadrature,
                          std::vector<BilinearTerm<d>> terms);

    /**
     * @brief Integrates the terms of a form between two spaces, on the
     *        elements of the calling rank
     *
     * It is the form of the bases of the two spaces on the box of elements
     * that the calling rank owns, which an assembly on those spaces takes
     *
     * @param test Space of the test functions, the rows
     * @param trial Space of the trial functions, the columns
     * @param quadrature Tensor-product rule of the elements
     * @param terms Terms of the form
     *
     * @pre @p terms is not empty, and its orders are not negative
     *
     * @throws std::invalid_argument If the two spaces have not the same
     *         elements, which every rank finds alike
     */
    SeparableBilinearForm(const FunctionSpace<d>& test,
                          const FunctionSpace<d>& trial,
                          const Quadrature<d>& quadrature,
                          std::vector<BilinearTerm<d>> terms);

    /**
     * @brief Element matrix of the form
     *
     * @param element Index of the element in each direction
     * @param workspace Scratch memory, resized when needed
     * @param matrix Element matrix, with a row per test function and a
     *        column per trial function active on the element, both ordered
     *        as their multi-indices with direction 0 fastest. It is resized
     *        when needed
     *
     * @pre element[k] lies in [begin[k], end[k])
     * @pre @p workspace and @p matrix share no storage
     */
    void matrix_on(const MultiIndex& element,
                   Eigen::MatrixXd& workspace,
                   Eigen::MatrixXd& matrix) const;

    /**
     * @brief Row of a test function: its integrals, over the whole of its
     *        support, by every trial function of its stencil
     *
     * In each direction the stencil of a test function is the trial
     * functions that share an element with it, which are consecutive. The
     * row is the sum over the terms of the products of the integrals of
     * each direction over the support,
     *
     *     A[i, j] = sum_{t} c_t G_{d-1}[i_{d-1}, j_{d-1}] ... G_0[i_0, j_0]
     *
     * It is the row of the function in the matrix of the form when every
     * element of its support is integrated, as on a whole box
     *
     * @param function Index of the test function in each direction
     * @param values Integral by each trial function of the stencil, ordered
     *        as their multi-indices with direction 0 fastest. It is resized
     *        when needed
     *
     * @pre function[k] is active on an element of the box in direction k
     */
    void row_of(const MultiIndex& function, std::vector<double>& values) const;

private:
    /**
     * @brief Integrals of a direction on one of its elements, for a pair of
     *        orders
     *
     * @param direction Direction index k
     * @param element Index of the element in that direction
     * @param test_order Order alpha of the derivative of the test functions
     * @param trial_order Order beta of the derivative of the trial functions
     * @return View of size (p_k+1,p'_k+1), with row r for the test function
     *         first_active(element) + r and column s for the trial function
     *         first_active(element) + s of its own basis
     */
    Eigen::Map<const Eigen::MatrixXd> integrals_on(
        int direction,
        int element,
        int test_order,
        int trial_order) const noexcept;

    /**
     * @brief Integrals of a direction over the support of a test function,
     *        for a pair of orders
     *
     * @param direction Direction index k
     * @param function Index of the test function in that direction
     * @param test_order Order alpha of the derivative of the test function
     * @param trial_order Order beta of the derivative of the trial functions
     * @return First of the integrals by the trial functions of the stencil
     *         of the function, which follow one another
     */
    const double* row_integrals_of(int direction,
                                   int function,
                                   int test_order,
                                   int trial_order) const noexcept;

    /// @brief Terms of the form
    std::vector<BilinearTerm<d>> terms_;

    /// @brief First element integrated in each direction: the first one of
    ///        the supports of the test functions active on the box
    MultiIndex begin_;

    /// @brief Number of orders integrated for each basis, one more than the
    ///        largest order of the terms
    int num_orders_;

    /// @brief Number of test functions active on an element in each
    ///        direction, p_k + 1
    std::array<Eigen::Index, d> num_test_;

    /// @brief Number of trial functions active on an element in each
    ///        direction, p'_k + 1
    std::array<Eigen::Index, d> num_trial_;

    /// @brief Integrals of each direction: element after element, test
    ///        order after test order and trial order after trial order,
    ///        each a matrix of size (p_k+1,p'_k+1) stored by columns
    std::array<std::vector<double>, d> integrals_;

    /// @brief First test function active on the box in each direction
    MultiIndex first_function_;

    /// @brief Number of trial functions in the stencil of each test function
    ///        active on the box, in each direction
    std::array<std::vector<int>, d> stencil_width_;

    /// @brief Largest of those numbers in each direction
    std::array<int, d> max_width_;

    /// @brief Integrals of each direction over the supports: test function
    ///        after test function, test order after test order and trial
    ///        order after trial order, each max_width values, one per trial
    ///        function of the stencil and then zeros
    std::array<std::vector<double>, d> row_integrals_;
};

extern template class SeparableBilinearForm<1>;
extern template class SeparableBilinearForm<2>;
extern template class SeparableBilinearForm<3>;

} // namespace iguanax

#endif // IGUANAX_FORMS_SEPARABLE_BILINEAR_FORM_HPP

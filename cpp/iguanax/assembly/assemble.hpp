/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_ASSEMBLY_ASSEMBLE_HPP
#define IGUANAX_ASSEMBLY_ASSEMBLE_HPP

#include <functional>

#include <Eigen/Core>

#include "iguanax/conditions/nitsche_condition.hpp"
#include "iguanax/forms/bilinear_form.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/forms/separable_bilinear_form.hpp"
#include "iguanax/linalg/matrix.hpp"
#include "iguanax/linalg/vector.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Sources of a linear form at the points of an element, or of its
 *        face
 *
 * It is called once per element, or per face, with the coordinates of all
 * its points, of
 * size (d,num_points) with one column per point, and fills the values of
 * the sources there, of size (num_points,num_terms) with one column per
 * term, which the caller has already sized
 */
using Source =
    std::function<void(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)>;

/**
 * @brief Coefficients of a bilinear form at the points of a face
 *
 * It is called once per face with the coordinates of all its points, of
 * size (d,num_points) with one column per point, and fills the values of
 * the coefficients there, of size (num_points,num_terms) with one column
 * per term, which the caller has already sized
 */
using Coefficient =
    std::function<void(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)>;

/**
 * @brief Data of a condition at the points of a face, such as the values
 *        that it imposes
 *
 * It is called once per face with the coordinates of all its points, of
 * size (d,num_points) with one column per point, and fills the values of
 * the data there, of size (num_points,1), which the caller has already
 * sized
 */
using ConditionData =
    std::function<void(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)>;

/**
 * @brief Adds to a matrix the element matrices of a form, on the elements
 *        of the calling rank
 *
 * Every rank adds the matrix of each element it owns to the rows and the
 * columns of the functions active on that element. It does not
 * communicate: the rows of the functions that other ranks own are kept by
 * the matrix, and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param test Space of the test functions, the rows
 * @param trial Space of the trial functions, the columns
 * @param matrix Block of the two spaces in a matrix, to which their own
 *        matrix converts
 *
 * @throws std::invalid_argument If the block has not the sizes of the two
 *         spaces
 *
 * @pre @p form was built on @p test and @p trial, and @p matrix is their
 *      block: the sizes do not tell two spaces of equal sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              MatrixBlock matrix);

/**
 * @brief Adds to a matrix the rows of a form, for the test functions that
 *        the calling rank owns
 *
 * Every rank adds the whole row of each test function it owns, integrated
 * over the support of the function, also on the elements of other ranks. No
 * element matrix is formed, and nothing is left for other ranks: it gives
 * the matrix that the element matrices of every element add up to
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param test Space of the test functions, the rows
 * @param matrix Block of the test space and the trial space of the form
 *        in a matrix, to which their own matrix converts
 *
 * @throws std::invalid_argument If the block has not the rows of the test
 *         space, or the columns of the trial space of the form
 *
 * @pre @p form was built on @p test and on one trial space, and @p matrix
 *      is the block of those two: the sizes do not tell two spaces of equal
 *      sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              MatrixBlock matrix);

/**
 * @brief Adds to a matrix the matrices of a form on faces, on the elements
 *        of the calling rank that touch the face of the grid of the form
 *
 * Every rank evaluates the coefficients at the points of the face of each
 * of those elements, and adds the matrix of the face to the rows and the
 * columns of the functions active on the element. A rank away from that
 * face of the grid adds nothing. It does not communicate: the rows of the
 * functions that other ranks own are kept by the matrix, and
 * Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds those elements
 * @param test Space of the test functions, the rows
 * @param trial Space of the trial functions, the columns
 * @param coefficient Coefficients of the terms of the form at the points
 *        of a face
 * @param matrix Block of the two spaces in a matrix, to which their own
 *        matrix converts
 *
 * @throws std::invalid_argument If the block has not the sizes of the two
 *         spaces
 *
 * @pre @p form was built on @p test and @p trial, and @p matrix is their
 *      block: the sizes do not tell two spaces of equal sizes apart
 * @pre @p coefficient does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const BilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              const Coefficient& coefficient,
              MatrixBlock matrix);

/**
 * @brief Adds to a vector the element vectors of a form, on the elements of
 *        the calling rank
 *
 * Every rank evaluates the sources at the points of each element it owns
 * and adds the vector of the element to the functions active on it. A form
 * on a face is integrated on the faces of the elements of the rank that
 * touch that face of the grid, and on none on a rank away from it. It does
 * not communicate: the values of the functions that other ranks own are
 * kept by the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements on which it
 *        is integrated: those of the rank, or those of them that touch its
 *        face of the grid
 * @param test Space of the test functions
 * @param source Sources of the terms of the form at the points of an
 *        element, or of its face
 * @param vector Block of the test space in a vector, to which the vector
 *        of its index map converts
 *
 * @throws std::invalid_argument If the block has not the size of the test
 *         space
 *
 * @pre @p form was built on @p test, and @p vector is its block: the size
 *      does not tell two spaces of equal sizes apart
 * @pre @p source does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const LinearForm<d>& form,
              const FunctionSpace<d>& test,
              const Source& source,
              VectorBlock vector);

/**
 * @brief Adds to a matrix the matrices of a condition, on the elements of
 *        the calling rank that touch the face of the grid of the condition
 *
 * Every rank adds the matrix of the condition on the face of each of those
 * elements to the rows and the columns of the functions active on the
 * element. A rank away from that face of the grid adds nothing. It does not
 * communicate: the rows of the functions that other ranks own are kept by
 * the matrix, and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on a face of the grid
 * @param space Space of the test and the trial functions
 * @param matrix Block of the space with itself in a matrix, to which its
 *        own matrix converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 *         in rows and in columns
 *
 * @pre @p condition was built on @p space, and @p matrix is its block with
 *      itself: the sizes do not tell two spaces of equal sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const NitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              MatrixBlock matrix);

/**
 * @brief Adds to a vector the vectors of a condition, on the elements of
 *        the calling rank that touch the face of the grid of the condition
 *
 * Every rank evaluates the data at the points of the face of each of those
 * elements, the values that the condition imposes there, and adds the
 * vector of the condition on the face to the functions active on the
 * element. A rank away from that face of the grid adds nothing. It does not
 * communicate: the values of the functions that other ranks own are kept by
 * the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on a face of the grid
 * @param space Space of the test functions
 * @param data Values that the condition imposes, at the points of a face
 * @param vector Block of the space in a vector, to which the vector of
 *        its index map converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 *
 * @pre @p condition was built on @p space, and @p vector is its block: the
 *      size does not tell two spaces of equal sizes apart
 * @pre @p data does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const NitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ConditionData& data,
              VectorBlock vector);

} // namespace iguanax

#endif // IGUANAX_ASSEMBLY_ASSEMBLE_HPP

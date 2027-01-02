/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_ASSEMBLY_ASSEMBLE_HPP
#define IGUANAX_ASSEMBLY_ASSEMBLE_HPP

#include <cstdint>
#include <functional>

#include <Eigen/Core>

#include "iguanax/conditions/mixed_nitsche_condition.hpp"
#include "iguanax/conditions/nitsche_condition.hpp"
#include "iguanax/conditions/skeleton_ghost_penalty.hpp"
#include "iguanax/conditions/skeleton_nitsche_condition.hpp"
#include "iguanax/forms/bilinear_form.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/forms/separable_bilinear_form.hpp"
#include "iguanax/forms/skeleton_bilinear_form.hpp"
#include "iguanax/forms/skeleton_linear_form.hpp"
#include "iguanax/grid/element_weights.hpp"
#include "iguanax/linalg/matrix.hpp"
#include "iguanax/linalg/vector.hpp"
#include "iguanax/spaces/function_space.hpp"
#include "iguanax/spaces/mixed_function_space.hpp"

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
 * the data there, which the caller has already sized: of size
 * (num_points,1) for the condition of one space, and of size
 * (num_points,num_imposed), with a column per imposed field, for that of a
 * space of several. A condition on the faces between two elements calls it
 * on the faces where the weights of the two elements differ, and on no
 * other
 */
using ConditionData =
    std::function<void(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)>;

/**
 * @brief Closest points of a boundary to the points of a face
 *
 * It is called once per face with the coordinates of all its points, of
 * size (d,num_points) with one column per point, and fills the coordinates
 * of the closest point of the boundary to each of them, of the same size,
 * which the caller has already sized. A condition on the faces between two
 * elements calls it on the faces where the weights of the two elements
 * differ, and on no other
 */
using ClosestPoints = std::function<void(const Eigen::MatrixXd& points,
                                         Eigen::MatrixXd& closest)>;

/**
 * @brief Coefficients of a bilinear form at the points of the face between
 *        two elements
 *
 * It is called once per face with the numbers of its two elements among
 * those that the calling rank lists, the one before the face and the one
 * after it, and the coordinates of all its points, of size (d,num_points)
 * with one column per point. It fills the values of the coefficients
 * there, of size (num_points,num_terms) with one column per term, which the
 * caller has already sized, and returns whether the face adds anything:
 * when it returns false the face is left out, and the values are not read
 *
 * The numbers are those of FunctionSpace::dofs_on() and
 * CartesianPartition::after(), so that a caller reads at them the data of
 * the two elements of the face that it keeps in that order, such as the
 * weights of the elements, which ElementWeights::values() gives so
 */
using SkeletonCoefficient = std::function<bool(std::int32_t before,
                                               std::int32_t after,
                                               const Eigen::MatrixXd& points,
                                               Eigen::MatrixXd& values)>;

/**
 * @brief Sources of a linear form at the points of the face between two
 *        elements
 *
 * It is called once per face with the numbers of its two elements among
 * those that the calling rank lists, the one before the face and the one
 * after it, and the coordinates of all its points, of size (d,num_points)
 * with one column per point. It fills the values of the sources there, of
 * size (num_points,num_terms) with one column per term, which the caller
 * has already sized, and returns whether the face adds anything: when it
 * returns false the face is left out, and the values are not read
 */
using SkeletonSource = std::function<bool(std::int32_t before,
                                          std::int32_t after,
                                          const Eigen::MatrixXd& points,
                                          Eigen::MatrixXd& values)>;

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
 * @brief Adds to a matrix the element matrices of a form, each multiplied
 *        by the weight of its element, on the elements of the calling rank
 *
 * It is the form with the test functions weighted element by element: what
 * is integrated on an element is multiplied by its weight, constant on it.
 * Every rank adds the weighted matrix of each element it owns to the rows
 * and the columns of the functions active on that element, and leaves out
 * an element of weight zero, whose matrix is not formed. It does not
 * communicate: the rows of the functions that other ranks own are kept by
 * the matrix, and Matrix::finalize() then sends them
 *
 * The rows of a weighted form are not sums of Kronecker products, so it has
 * no assembly by rows
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param test Space of the test functions, the rows
 * @param trial Space of the trial functions, the columns
 * @param weights Weights of the elements
 * @param matrix Block of the two spaces in a matrix, to which their own
 *        matrix converts
 *
 * @throws std::invalid_argument If the block has not the sizes of the two
 *         spaces
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the spaces, partitioned alike, which every rank finds
 *         alike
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
              const ElementWeights<d>& weights,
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
 * @brief Adds to a vector the element vectors of a form, each multiplied by
 *        the weight of its element, on the elements of the calling rank
 *
 * It is the form with the test functions weighted element by element: what
 * is integrated on an element is multiplied by its weight, constant on it.
 * Every rank adds the weighted vector of each element it owns to the
 * functions active on it, and leaves out an element of weight zero: the
 * sources are not evaluated there, so they need not be defined on it. A
 * form on a face of the grid is weighted by the element of each face, as
 * integrating the weighted form of the elements by parts leaves it there.
 * It does not communicate: the values of the functions that other ranks own
 * are kept by the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements on which it
 *        is integrated: those of the rank, or those of them that touch its
 *        face of the grid
 * @param test Space of the test functions
 * @param source Sources of the terms of the form at the points of an
 *        element, or of its face
 * @param weights Weights of the elements
 * @param vector Block of the test space in a vector, to which the vector
 *        of its index map converts
 *
 * @throws std::invalid_argument If the block has not the size of the test
 *         space
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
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
              const ElementWeights<d>& weights,
              VectorBlock vector);

/**
 * @brief Adds to a matrix the matrices of a form on the faces between two
 *        elements, on the faces that belong to the calling rank
 *
 * A face between two elements belongs to the rank of the element before
 * it. Every rank asks the coefficient for each face after one of its own
 * elements along the direction of the form and, where it answers that the
 * face adds something, adds the matrix of the face to the rows and the
 * columns of the functions active on either element, as
 * FunctionSpace::dofs_across() lists them. So each face is added once. It
 * does not communicate: the rows of the functions that other ranks own are
 * kept by the matrix, and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 *        that have one after them along its direction
 * @param test Space of the test functions, the rows
 * @param trial Space of the trial functions, the columns
 * @param coefficient Coefficients of the terms of the form at the points
 *        of a face, which also tells the faces that add nothing
 * @param matrix Block of the two spaces in a matrix, to which their own
 *        matrix converts
 *
 * @throws std::invalid_argument If the block has not the sizes of the two
 *         spaces
 * @throws std::invalid_argument If the matrix was not created with
 *         Pattern::faces, which every rank finds alike
 *
 * @pre @p form was built on @p test and @p trial, and @p matrix is their
 *      block: the sizes do not tell two spaces of equal sizes apart
 * @pre @p coefficient does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              const SkeletonCoefficient& coefficient,
              MatrixBlock matrix);

/**
 * @brief Adds to a vector the vectors of a form on the faces between two
 *        elements, on the faces that belong to the calling rank
 *
 * A face between two elements belongs to the rank of the element before
 * it. Every rank asks the source for each face after one of its own
 * elements along the direction of the form and, where it answers that the
 * face adds something, adds the vector of the face to the functions active
 * on either element, as FunctionSpace::dofs_across() lists them. So each
 * face is added once. It does not communicate: the values of the functions
 * that other ranks own are kept by the vector, and Vector::finalize() then
 * sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 *        that have one after them along its direction
 * @param test Space of the test functions
 * @param source Sources of the terms of the form at the points of a face,
 *        which also tells the faces that add nothing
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
void assemble(const SkeletonLinearForm<d>& form,
              const FunctionSpace<d>& test,
              const SkeletonSource& source,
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

/**
 * @brief Adds to a matrix the matrices of a condition on the faces between
 *        two elements of other weights, on the faces that belong to the
 *        calling rank
 *
 * A face between two elements belongs to the rank of the element before
 * it. For the faces normal to each direction, every rank reads the weights
 * of the two elements of each face after one of its own elements and,
 * where they differ, adds the matrix of the condition on the face to the
 * rows and the columns of the functions active on either element, as
 * FunctionSpace::dofs_across() lists them. A face of equal weights adds
 * nothing, and each of the others is added once. It does not communicate:
 * the rows of the functions that other ranks own are kept by the matrix,
 * and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on the faces between two elements
 * @param space Space of the test and the trial functions
 * @param weights Weights of the elements
 * @param matrix Block of the space with itself in a matrix, to which its
 *        own matrix converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 *         in rows and in columns
 * @throws std::invalid_argument If the matrix was not created with
 *         Pattern::faces, which every rank finds alike
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
 *
 * @pre @p condition was built on @p space, and @p matrix is its block with
 *      itself: the sizes do not tell two spaces of equal sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ElementWeights<d>& weights,
              MatrixBlock matrix);

/**
 * @brief Adds to a vector the vectors of a condition on the faces between
 *        two elements of other weights, on the faces that belong to the
 *        calling rank
 *
 * A face between two elements belongs to the rank of the element before
 * it. For the faces normal to each direction, every rank reads the weights
 * of the two elements of each face after one of its own elements and,
 * where they differ, evaluates the data at the points of the face, the
 * values that the condition imposes there, and adds the vector of the
 * condition on the face to the functions active on either element, as
 * FunctionSpace::dofs_across() lists them. A face of equal weights adds
 * nothing, and the data are not evaluated on it. It does not communicate:
 * the values of the functions that other ranks own are kept by the vector,
 * and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on the faces between two elements
 * @param space Space of the test functions
 * @param data Values that the condition imposes, at the points of a face
 * @param weights Weights of the elements
 * @param vector Block of the space in a vector, to which the vector of
 *        its index map converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
 *
 * @pre @p condition was built on @p space, and @p vector is its block: the
 *      size does not tell two spaces of equal sizes apart
 * @pre @p data does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ConditionData& data,
              const ElementWeights<d>& weights,
              VectorBlock vector);

/**
 * @brief Adds to a matrix the matrices of a condition on the faces between
 *        two elements of other weights, with its values imposed at the
 *        closest points of a boundary, on the faces that belong to the
 *        calling rank
 *
 * It is the assembly of the condition with its values imposed at the
 * points of the faces, with the shift: on each face where the weights
 * differ it asks for the closest points of the boundary to the points of
 * the face, to which the condition shifts its functions. A face of equal
 * weights adds nothing, and its closest points are not asked. It does not
 * communicate
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on the faces between two elements
 * @param space Space of the test and the trial functions
 * @param closest Closest points of the boundary to the points of a face
 * @param weights Weights of the elements
 * @param matrix Block of the space with itself in a matrix, to which its
 *        own matrix converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 *         in rows and in columns
 * @throws std::invalid_argument If the matrix was not created with
 *         Pattern::faces, which every rank finds alike
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
 *
 * @pre @p condition was built on @p space, and @p matrix is its block with
 *      itself: the sizes do not tell two spaces of equal sizes apart
 * @pre @p closest does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ClosestPoints& closest,
              const ElementWeights<d>& weights,
              MatrixBlock matrix);

/**
 * @brief Adds to a vector the vectors of a condition on the faces between
 *        two elements of other weights, with its values imposed at the
 *        closest points of a boundary, on the faces that belong to the
 *        calling rank
 *
 * It is the assembly of the condition with its values imposed at the
 * points of the faces, with the shift: on each face where the weights
 * differ it asks for the closest points of the boundary to the points of
 * the face, and evaluates the data at those closest points, the values
 * that the condition imposes there. A face of equal weights adds nothing,
 * and neither its closest points nor its data are asked. It does not
 * communicate
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on the faces between two elements
 * @param space Space of the test functions
 * @param closest Closest points of the boundary to the points of a face
 * @param data Values that the condition imposes, at the closest points
 * @param weights Weights of the elements
 * @param vector Block of the space in a vector, to which the vector of
 *        its index map converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
 *
 * @pre @p condition was built on @p space, and @p vector is its block: the
 *      size does not tell two spaces of equal sizes apart
 * @pre @p closest and @p data do not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ClosestPoints& closest,
              const ConditionData& data,
              const ElementWeights<d>& weights,
              VectorBlock vector);

/**
 * @brief Adds to a matrix the matrices of a ghost penalty on the faces next
 *        to an element that is not full, on the faces that belong to the
 *        calling rank
 *
 * A face between two elements belongs to the rank of the element before
 * it. For the faces normal to each direction, every rank reads the weights
 * of the two elements of each face after one of its own elements and,
 * where the smaller of the two is below one, adds the matrix of the penalty
 * on the face to the rows and the columns of the functions active on either
 * element, as FunctionSpace::dofs_across() lists them. A face between two
 * elements of weights of at least one adds nothing, and each of the others
 * is added once: the faces of every element of a weight below one, those
 * between two elements of weight zero included. It does not communicate:
 * the rows of the functions that other ranks own are kept by the matrix,
 * and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param penalty Ghost penalty on the faces between two elements
 * @param space Space of the test and the trial functions
 * @param weights Weights of the elements
 * @param matrix Block of the space with itself in a matrix, to which its
 *        own matrix converts
 *
 * @throws std::invalid_argument If the block has not the size of the space
 *         in rows and in columns
 * @throws std::invalid_argument If the matrix was not created with
 *         Pattern::faces, which every rank finds alike
 * @throws std::invalid_argument If the weights are not those of the
 *         elements of the space, partitioned alike, which every rank finds
 *         alike
 *
 * @pre @p penalty was built on @p space, and @p matrix is its block with
 *      itself: the sizes do not tell two spaces of equal sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonGhostPenalty<d>& penalty,
              const FunctionSpace<d>& space,
              const ElementWeights<d>& weights,
              MatrixBlock matrix);

/**
 * @brief Adds to a matrix the matrices of a condition on some fields of a
 *        space of several, on the elements of the calling rank that touch
 *        the face of the grid of the condition
 *
 * Every rank adds the matrix of each block of the condition on the face of
 * each of those elements to the block of its two fields in the matrix, in
 * the rows and the columns of their functions active on the element. A rank
 * away from that face of the grid adds nothing. It does not communicate:
 * the rows of the functions that other ranks own are kept by the matrix,
 * and Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on a face of the grid
 * @param space Space of the fields
 * @param matrix Matrix of the space, with a block for each pair of fields
 *        of the blocks of the condition
 *
 * @throws std::invalid_argument If the matrix has no block for a pair of
 *         fields of a block of the condition, which every rank finds alike
 * @throws std::invalid_argument If a block of the matrix has not the sizes
 *         of its two fields
 *
 * @pre @p condition and @p matrix were built on @p space: the sizes do not
 *      tell two spaces of equal sizes apart
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const MixedNitscheCondition<d>& condition,
              const MixedFunctionSpace<d>& space,
              Matrix& matrix);

/**
 * @brief Adds to a vector the vectors of a condition on some fields of a
 *        space of several, on the elements of the calling rank that touch
 *        the face of the grid of the condition
 *
 * Every rank evaluates the data at the points of the face of each of those
 * elements, the values that the condition imposes there on each field, and
 * adds the vector of each field of the condition on the face to the block
 * of that field in the vector, at its functions active on the element. A
 * rank away from that face of the grid adds nothing. It does not
 * communicate: the values of the functions that other ranks own are kept by
 * the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param condition Condition on a face of the grid
 * @param space Space of the fields
 * @param data Values that the condition imposes at the points of a face,
 *        with a column per imposed field in the order the condition was
 *        given them
 * @param vector Vector of the space
 *
 * @throws std::invalid_argument If the vector has no block for a field of
 *         a vector of the condition, which every rank finds alike
 * @throws std::invalid_argument If a block of the vector has not the size
 *         of its field
 *
 * @pre @p condition and @p vector were built on @p space: the sizes do not
 *      tell two spaces of equal sizes apart
 * @pre @p data does not throw
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const MixedNitscheCondition<d>& condition,
              const MixedFunctionSpace<d>& space,
              const ConditionData& data,
              Vector& vector);

} // namespace iguanax

#endif // IGUANAX_ASSEMBLY_ASSEMBLE_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_ASSEMBLY_ASSEMBLE_HPP
#define IGUANAX_ASSEMBLY_ASSEMBLE_HPP

#include <functional>

#include <Eigen/Core>

#include "iguanax/dofs/dof_map.hpp"
#include "iguanax/dofs/function_partition.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/forms/separable_bilinear_form.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/linalg/matrix.hpp"
#include "iguanax/linalg/vector.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Sources of a linear form at the points of an element
 *
 * It is called once per element with the coordinates of all its points, of
 * size (d,num_points) with one column per point, and fills the values of
 * the sources there, of size (num_points,num_terms) with one column per
 * term, which the caller has already sized
 */
using Source =
    std::function<void(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)>;

/**
 * @brief Adds to a matrix the element matrices of a form, on the elements
 *        of the calling rank
 *
 * Every rank adds the matrix of each element it owns to the rows and the
 * columns of the unknowns of that element. It does not communicate: the
 * rows of the unknowns that other ranks own are kept by the matrix, and
 * Matrix::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param elements Partition of the elements among the ranks
 * @param test_dofs Unknowns of the test space on the elements of the rank
 * @param trial_dofs Unknowns of the trial space on the elements of the rank
 * @param matrix Matrix of the two spaces, with the test functions as rows
 *
 * @pre The maps and the matrix were built on @p elements, from the knot
 *      vectors of the two spaces of @p form
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const CartesianPartition<d>& elements,
              const DofMap<d>& test_dofs,
              const DofMap<d>& trial_dofs,
              Matrix& matrix);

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
 * @param test_functions Partition of the functions of the test space
 * @param matrix Matrix of the two spaces, with the test functions as rows
 *
 * @pre The partition and the matrix were built on the same partition of
 *      the elements, from the knot vectors of the two spaces of @p form
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionPartition<d>& test_functions,
              Matrix& matrix);

/**
 * @brief Adds to a vector the element vectors of a form, on the elements of
 *        the calling rank
 *
 * Every rank evaluates the sources at the points of each element it owns
 * and adds the vector of the element to the unknowns of that element. It
 * does not communicate: the values of the unknowns that other ranks own are
 * kept by the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param elements Partition of the elements among the ranks
 * @param test_dofs Unknowns of the test space on the elements of the rank
 * @param source Sources of the terms of the form at the points of an element
 * @param vector Vector of the test space
 *
 * @pre The map and the vector were built on @p elements, from the knot
 *      vectors of the space of @p form
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const LinearForm<d>& form,
              const CartesianPartition<d>& elements,
              const DofMap<d>& test_dofs,
              const Source& source,
              Vector& vector);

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
 * @param matrix Matrix of the two spaces
 *
 * @throws std::invalid_argument If the matrix has not the sizes of the two
 *         spaces
 *
 * @pre @p form and @p matrix were built on @p test and @p trial
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              Matrix& matrix);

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
 * @param matrix Matrix of the test space and the trial space of the form
 *
 * @throws std::invalid_argument If the matrix has not the rows of the test
 *         space
 *
 * @pre @p form and @p matrix were built on @p test and on one trial space
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              Matrix& matrix);

/**
 * @brief Adds to a vector the element vectors of a form, on the elements of
 *        the calling rank
 *
 * Every rank evaluates the sources at the points of each element it owns
 * and adds the vector of the element to the functions active on it. It
 * does not communicate: the values of the functions that other ranks own
 * are kept by the vector, and Vector::finalize() then sends them
 *
 * @tparam d Number of parametric directions, from 1 to 3
 *
 * @param form Form, built on a box that holds the elements of the rank
 * @param test Space of the test functions
 * @param source Sources of the terms of the form at the points of an element
 * @param vector Vector of the index map of the test space
 *
 * @throws std::invalid_argument If the vector has not the size of the test
 *         space
 *
 * @pre @p form was built on @p test, and @p vector on its index map
 *
 * @note Collective
 */
template<int d> requires(d >= 1 && d <= 3)
void assemble(const LinearForm<d>& form,
              const FunctionSpace<d>& test,
              const Source& source,
              Vector& vector);

} // namespace iguanax

#endif // IGUANAX_ASSEMBLY_ASSEMBLE_HPP

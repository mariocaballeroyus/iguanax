/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_DOFS_PATTERN_HPP
#define IGUANAX_DOFS_PATTERN_HPP

namespace iguanax
{

/**
 * @brief Pairs of functions that a matrix has a nonzero for
 *
 * A term integrated on the elements pairs the functions active on one
 * element. A term on the face between two elements, such as a jump of
 * normal derivatives, also pairs a function of one element with a function
 * of the other, which may share no element
 */
enum class Pattern
{
    /// @brief Two functions active on the same element
    elements,

    /// @brief Also two functions active on two elements that share a face
    faces
};

} // namespace iguanax

#endif // IGUANAX_DOFS_PATTERN_HPP

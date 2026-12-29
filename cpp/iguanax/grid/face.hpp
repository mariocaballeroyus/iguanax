/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GRID_FACE_HPP
#define IGUANAX_GRID_FACE_HPP

namespace iguanax
{

/// @brief Side of a box along a direction, or of the face between two
///        elements along its normal
enum class Side
{
    /// @brief Where the direction starts, with the outward normal -e_k. Of
    ///        a face between two elements, the side of the element before it
    lower,

    /// @brief Where the direction ends, with the outward normal +e_k. Of a
    ///        face between two elements, the side of the element after it
    upper
};

/**
 * @brief Face of a box, such as an element or the whole grid: the direction
 *        normal to it and the side of the box on which it lies
 *
 * A box of d directions has 2d faces, and in one direction a face is a
 * point. The face of an element is taken from inside it: functions have
 * there their limits from the element
 *
 * Replicated: every rank names a face with the same values
 */
struct Face
{
    /// @brief Direction k normal to the face
    int direction;

    /// @brief Side of the box along that direction
    Side side;
};

} // namespace iguanax

#endif // IGUANAX_GRID_FACE_HPP

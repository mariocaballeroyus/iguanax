/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GEOMETRY_VOLUME_FRACTIONS_HPP
#define IGUANAX_GEOMETRY_VOLUME_FRACTIONS_HPP

#include <array>
#include <vector>

#include "iguanax/geometry/faceted_boundary.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Volume fraction of each element of the calling rank: the part of
 *        its measure that lies in the domain of a boundary
 *
 * The fractions are exact for the faceted domain, up to round-off, and need
 * no quadrature. Along a direction k, the elements form rows. For an
 * element C that spans [x0, x1] along k, the field that points along k with
 * the size clamp(x_k, x0, x1) - x0 has the divergence one in C and zero in
 * the rest of its row. So, by the divergence theorem on the part of the
 * domain in the row, the measure of the domain in C is
 *
 *     V(C) = sum_{P in C} m_P (c_P - x0) + (x1 - x0) sum_{P after C} m_P
 *
 * over the pieces P into which the elements cut the facets: those in C, and
 * those in the rest of its row after it, as far as the boundary goes. m_P
 * is the measure of the piece seen along k, with the sign of the component
 * k of its normal, and c_P the coordinate k of its centre. The fraction is
 * V(C) over the measure of C, plus one where the domain is not bounded,
 * since the boundary then encloses what the domain leaves out
 *
 * The rows run along the direction that the fewest ranks cut. A rank cuts
 * the facets that meet its rows, from its own elements on: the pieces after
 * its last element in a row, which lie in elements of other ranks or
 * beyond the grid, add up to one number per row, so nothing is
 * communicated and the boundary may stick out of the grid
 *
 * An element that no facet meets lies wholly in the domain or out of it,
 * and its fraction is rounded to one or zero. The fraction of any other
 * element is set to zero or one where round-off alone separates it from
 * them, so that a facet that runs along the faces of the grid leaves no
 * element with a fraction that differs from that of its neighbour by
 * round-off
 *
 * Where parts of the boundary cross one another, the measures of what they
 * enclose add up, and the fractions are those of no domain
 *
 * @tparam d Number of directions of the grid, 2 or 3
 *
 * @param boundary Boundary of the domain
 * @param knot_vectors Knot vector of each direction, whose elements are
 *        those of the grid
 * @param elements Partition of the elements among the ranks
 * @return Fraction, in [0, 1], of each element of the calling rank, in the
 *         order of their global indices, as ElementWeights takes them
 *
 * @pre Every rank gives the same boundary and the same knot vectors
 * @pre The boundary does not cross itself
 *
 * @throws std::invalid_argument If a knot vector has not the elements of
 *         its direction of the partition, which every rank finds alike
 *
 * @note Collective
 */
template<int d> requires(d == 2 || d == 3)
std::vector<double> volume_fractions(
    const FacetedBoundary<d>& boundary,
    const std::array<KnotVector, d>& knot_vectors,
    const CartesianPartition<d>& elements);

} // namespace iguanax

#endif // IGUANAX_GEOMETRY_VOLUME_FRACTIONS_HPP

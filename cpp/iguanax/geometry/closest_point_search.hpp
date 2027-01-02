/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GEOMETRY_CLOSEST_POINT_SEARCH_HPP
#define IGUANAX_GEOMETRY_CLOSEST_POINT_SEARCH_HPP

#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

#include "iguanax/geometry/faceted_boundary.hpp"

namespace iguanax
{

/**
 * @brief Search of the closest point of a faceted boundary to any point
 *
 * The facets are kept in a binary tree of boxes. A node holds the box of
 * its facets, and either a few facets or two nodes with half of its facets
 * each: those whose centres come first along the longest side of the box of
 * the centres, and the others. The closest point to a point is searched
 * from the root, the nearer of the two nodes of a node first, and a node
 * whose box lies no nearer than the closest point found so far is left
 * out. So the search for a point near the boundary visits a number of nodes
 * that grows with the logarithm of the number of facets, and not with that
 * number. A point about as far from many facets as from the nearest one,
 * such as the centre of a sphere, has them all tried
 *
 * The closest point of a segment is the foot of the perpendicular to it, or
 * its nearer end. That of a triangle is the foot of the perpendicular to
 * its plane, or the closest point of its nearest edge, and a triangle
 * without area is taken by its edges
 *
 * Rank-local: a rank builds the search from the boundary, which is
 * replicated, and asks it without communicating. It keeps a copy of the
 * corners of the facets, and nothing else of the boundary
 *
 * @tparam d Number of directions of the space, 2 or 3
 */
template<int d> requires(d == 2 || d == 3)
class ClosestPointSearch
{
public:
    /**
     * @brief Builds the tree of the facets of a boundary
     *
     * @param boundary Boundary whose closest points are searched
     */
    explicit ClosestPointSearch(const FacetedBoundary<d>& boundary);

    /**
     * @brief Closest point of the boundary to each of some points
     *
     * Where several points of the boundary are the closest, it gives one
     * of them
     *
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point
     * @param closest Coordinates of the closest point of the boundary to
     *        each of them, of the same size. It is resized when needed
     *
     * @pre @p points has d rows, and its coordinates are finite
     * @pre @p points and @p closest share no storage
     */
    void closest_to(const Eigen::MatrixXd& points,
                    Eigen::MatrixXd& closest) const;

private:
    /// @brief Node of the tree
    struct Node
    {
        /// @brief Lower corner of the box of its facets
        std::array<double, d> lower;

        /// @brief Upper corner of the box of its facets
        std::array<double, d> upper;

        /// @brief First of its facets, in the order of the tree
        std::int32_t first;

        /// @brief Number of its facets
        std::int32_t count;

        /// @brief Its two nodes, or -1 for a node that holds facets
        std::array<std::int32_t, 2> nodes;
    };

    /// @brief Nodes of the tree, the root first
    std::vector<Node> nodes_;

    /// @brief Corners of the facets in the order of the tree: the d
    ///        coordinates of each of the d corners of a facet, facet after
    ///        facet
    std::vector<double> corners_;
};

extern template class ClosestPointSearch<2>;
extern template class ClosestPointSearch<3>;

} // namespace iguanax

#endif // IGUANAX_GEOMETRY_CLOSEST_POINT_SEARCH_HPP

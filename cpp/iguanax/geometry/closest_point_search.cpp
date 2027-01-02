/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/geometry/closest_point_search.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

namespace
{

// Largest number of facets of a node that is not split
constexpr std::int32_t max_in_node = 4;

// Part of the sizes of its terms below which the square of twice the area
// of a triangle, a sum of products, is round-off
constexpr double no_area = 64.0 * std::numeric_limits<double>::epsilon();

// Largest number of nodes that a search leaves for later. Every level of
// the tree halves the facets, so it has fewer than 32 levels, and a search
// leaves one node of each
constexpr std::size_t max_pending = 64;

} // namespace

template<int d> requires(d == 2 || d == 3)
ClosestPointSearch<d>::ClosestPointSearch(const FacetedBoundary<d>& boundary)
{
    const std::int32_t num_facets = boundary.num_facets();
    const std::size_t num_corners = static_cast<std::size_t>(d);
    const std::size_t per_facet = num_corners * num_corners;

    // Corners and centre of each facet, in the order of the boundary, and
    // the facets in the order of the tree, which starts as that of the
    // boundary
    std::vector<double> corners(static_cast<std::size_t>(num_facets)
                                * per_facet);
    std::vector<std::array<double, d>> centres(
        static_cast<std::size_t>(num_facets));
    std::vector<std::int32_t> order(static_cast<std::size_t>(num_facets));

    // Loop over the facets f
    for (std::int32_t f = 0; f < num_facets; ++f) {
        const std::size_t index = static_cast<std::size_t>(f);
        const typename FacetedBoundary<d>::Corners of_facet =
            boundary.corners_of(f);

        std::copy_n(of_facet.data(), per_facet,
                    corners.begin()
                        + static_cast<std::ptrdiff_t>(index * per_facet));
        order[index] = f;

        // Loop over the directions l
        for (std::size_t l = 0; l < centres[index].size(); ++l) {
            centres[index][l] =
                of_facet.row(static_cast<Eigen::Index>(l)).mean();
        }
    }

    // The root holds every facet. A node is split after its box is found,
    // and its two nodes wait in turn
    std::vector<std::int32_t> pending{0};

    nodes_.push_back({{}, {}, 0, num_facets, {-1, -1}});

    // Centre along the side of the split, and facet, of each facet of the
    // node that is split
    std::vector<std::pair<double, std::int32_t>> keys;

    // Loop over the nodes that wait, the last one first
    while (!pending.empty()) {
        const std::size_t n = static_cast<std::size_t>(pending.back());
        const std::size_t first = static_cast<std::size_t>(nodes_[n].first);
        const std::size_t count = static_cast<std::size_t>(nodes_[n].count);

        pending.pop_back();

        // Box of the corners of the facets of the node, and box of their
        // centres
        std::array<double, d> lower;
        std::array<double, d> upper;
        std::array<double, d> lowest_centre;
        std::array<double, d> highest_centre;

        lower.fill(std::numeric_limits<double>::infinity());
        upper.fill(-std::numeric_limits<double>::infinity());
        lowest_centre = lower;
        highest_centre = upper;

        // Loop over the facets p of the node, in the order of the tree
        for (std::size_t p = first; p < first + count; ++p) {
            const std::size_t f = static_cast<std::size_t>(order[p]);

            // Loop over the directions l
            for (std::size_t l = 0; l < lower.size(); ++l) {
                lowest_centre[l] = std::min(lowest_centre[l], centres[f][l]);
                highest_centre[l] = std::max(highest_centre[l], centres[f][l]);

                // Loop over the corners v of the facet
                for (std::size_t v = 0; v < num_corners; ++v) {
                    const double x =
                        corners[f * per_facet + v * num_corners + l];

                    lower[l] = std::min(lower[l], x);
                    upper[l] = std::max(upper[l], x);
                }
            }
        }

        nodes_[n].lower = lower;
        nodes_[n].upper = upper;

        if (nodes_[n].count <= max_in_node) {
            continue;
        }

        // Longest side of the box of the centres
        std::size_t side = 0;

        // Loop over the directions l after the first
        for (std::size_t l = 1; l < lower.size(); ++l) {
            if (highest_centre[l] - lowest_centre[l]
                > highest_centre[side] - lowest_centre[side]) {
                side = l;
            }
        }

        // The half of the facets whose centres come first along that side
        // go to one node, and the others to the other
        const std::size_t half = count / 2;

        keys.clear();

        // Loop over the facets p of the node
        for (std::size_t p = first; p < first + count; ++p) {
            keys.emplace_back(centres[static_cast<std::size_t>(order[p])][side],
                              order[p]);
        }

        std::nth_element(keys.begin(),
                         keys.begin() + static_cast<std::ptrdiff_t>(half),
                         keys.end());

        // Loop over the facets p of the node, in their new order
        for (std::size_t p = 0; p < count; ++p) {
            order[first + p] = keys[p].second;
        }

        const std::int32_t next = static_cast<std::int32_t>(nodes_.size());

        nodes_[n].nodes = {next, next + 1};
        nodes_.push_back({{},
                          {},
                          static_cast<std::int32_t>(first),
                          static_cast<std::int32_t>(half),
                          {-1, -1}});
        nodes_.push_back({{},
                          {},
                          static_cast<std::int32_t>(first + half),
                          static_cast<std::int32_t>(count - half),
                          {-1, -1}});
        pending.push_back(next);
        pending.push_back(next + 1);
    }

    // Corners of the facets in the order of the tree
    corners_.resize(corners.size());

    for (std::size_t p = 0; p < order.size(); ++p) {
        std::copy_n(corners.begin()
                        + static_cast<std::ptrdiff_t>(
                            static_cast<std::size_t>(order[p]) * per_facet),
                    per_facet,
                    corners_.begin()
                        + static_cast<std::ptrdiff_t>(p * per_facet));
    }
}

template<int d> requires(d == 2 || d == 3)
void ClosestPointSearch<d>::closest_to(const Eigen::MatrixXd& points,
                                       Eigen::MatrixXd& closest) const
{
    assert(points.rows() == d);

    using Point = Eigen::Vector<double, d>;

    closest.resize(points.rows(), points.cols());

    // Nodes left for later, each with the square of the distance from the
    // point to its box
    std::array<std::pair<double, std::int32_t>, max_pending> pending;

    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        const Point x = points.col(q);

        // Closest point found so far, and the square of its distance
        Point found = x;
        double nearest = std::numeric_limits<double>::infinity();
        std::size_t num_pending = 0;

        pending[num_pending++] = {0.0, 0};

        // Loop over the nodes left for later, the last one first
        while (num_pending > 0) {
            const std::pair<double, std::int32_t> next = pending[--num_pending];

            // The whole node lies no nearer than the closest point found
            if (next.first >= nearest) {
                continue;
            }

            const Node& node = nodes_[static_cast<std::size_t>(next.second)];

            if (node.nodes[0] < 0) {
                const std::int32_t end = node.first + node.count;

                // Loop over the facets p of the node
                for (std::int32_t p = node.first; p < end; ++p) {
                    const double* const corners =
                        corners_.data() + static_cast<std::size_t>(p) * d * d;
                    Point on_facet;

                    if constexpr (d == 2) {
                        const Eigen::Map<const Eigen::Vector2d> a(corners);
                        const Eigen::Map<const Eigen::Vector2d> b(corners + 2);
                        const Eigen::Vector2d ab = b - a;
                        const double length = ab.dot(ab);

                        // Foot of the perpendicular along the segment, from
                        // zero at a to one at b, kept between its ends. A
                        // segment without length is the point a
                        const double t =
                            length > 0.0
                                ? std::clamp((x - a).dot(ab) / length, 0.0, 1.0)
                                : 0.0;

                        on_facet = a + t * ab;
                    }
                    else {
                        const Eigen::Map<const Eigen::Vector3d> a(corners);
                        const Eigen::Map<const Eigen::Vector3d> b(corners + 3);
                        const Eigen::Map<const Eigen::Vector3d> c(corners + 6);
                        const Eigen::Vector3d ab = b - a;
                        const Eigen::Vector3d ac = c - a;

                        // Products of the two edges from a with the vectors
                        // from each corner to the point
                        const double d_1 = ab.dot(x - a);
                        const double d_2 = ac.dot(x - a);
                        const double d_3 = ab.dot(x - b);
                        const double d_4 = ac.dot(x - b);
                        const double d_5 = ab.dot(x - c);
                        const double d_6 = ac.dot(x - c);

                        // Weights of a, b and c at the foot of the
                        // perpendicular to the plane, not yet divided by
                        // their sum, which is the square of twice the area
                        const double v_a = d_3 * d_6 - d_5 * d_4;
                        const double v_b = d_5 * d_2 - d_1 * d_6;
                        const double v_c = d_1 * d_4 - d_3 * d_2;

                        // Round-off of that sum, from the sizes of its
                        // terms: a sum no larger is that of a triangle
                        // without an area that the point can tell
                        const double round_off =
                            no_area
                            * (std::abs(d_3 * d_6) + std::abs(d_5 * d_4)
                               + std::abs(d_5 * d_2) + std::abs(d_1 * d_6)
                               + std::abs(d_1 * d_4) + std::abs(d_3 * d_2));

                        if (!(v_a + v_b + v_c > round_off)) {
                            // A triangle without area: the closest point of
                            // its three edges
                            const std::array<Eigen::Vector3d, 3> of_triangle{
                                a, b, c};
                            double nearest_edge =
                                std::numeric_limits<double>::infinity();

                            on_facet = a;

                            // Loop over the corners v, each with the edge
                            // to the next one
                            for (std::size_t v = 0; v < 3; ++v) {
                                const Eigen::Vector3d& from = of_triangle[v];
                                const Eigen::Vector3d edge =
                                    of_triangle[(v + 1) % 3] - from;
                                const double length = edge.dot(edge);
                                const double t =
                                    length > 0.0
                                        ? std::clamp((x - from).dot(edge)
                                                         / length,
                                                     0.0, 1.0)
                                        : 0.0;
                                const Eigen::Vector3d on_edge = from + t * edge;
                                const double distance =
                                    (on_edge - x).squaredNorm();

                                if (distance < nearest_edge) {
                                    nearest_edge = distance;
                                    on_facet = on_edge;
                                }
                            }
                        }
                        else if (d_1 <= 0.0 && d_2 <= 0.0) {
                            // Nearest to the corner a
                            on_facet = a;
                        }
                        else if (d_3 >= 0.0 && d_4 <= d_3) {
                            // Nearest to the corner b
                            on_facet = b;
                        }
                        else if (v_c <= 0.0 && d_1 >= 0.0 && d_3 <= 0.0) {
                            // Nearest to the edge from a to b
                            on_facet = a + d_1 / (d_1 - d_3) * ab;
                        }
                        else if (d_6 >= 0.0 && d_5 <= d_6) {
                            // Nearest to the corner c
                            on_facet = c;
                        }
                        else if (v_b <= 0.0 && d_2 >= 0.0 && d_6 <= 0.0) {
                            // Nearest to the edge from a to c
                            on_facet = a + d_2 / (d_2 - d_6) * ac;
                        }
                        else if (v_a <= 0.0 && d_4 >= d_3 && d_5 >= d_6) {
                            // Nearest to the edge from b to c
                            on_facet = b
                                       + (d_4 - d_3)
                                             / ((d_4 - d_3) + (d_5 - d_6))
                                             * (c - b);
                        }
                        else {
                            // The foot of the perpendicular lies in the
                            // triangle
                            on_facet =
                                a + (v_b * ab + v_c * ac) / (v_a + v_b + v_c);
                        }
                    }

                    const double distance = (on_facet - x).squaredNorm();

                    if (distance < nearest) {
                        nearest = distance;
                        found = on_facet;
                    }
                }

                continue;
            }

            // Squares of the distances from the point to the boxes of the
            // two nodes of the node
            std::array<double, 2> to_box{0.0, 0.0};

            // Loop over the two nodes c
            for (std::size_t c = 0; c < 2; ++c) {
                const Node& of_node =
                    nodes_[static_cast<std::size_t>(node.nodes[c])];

                // Loop over the directions l
                for (std::size_t l = 0; l < of_node.lower.size(); ++l) {
                    const double x_l = x[static_cast<Eigen::Index>(l)];
                    const double outside = std::max(
                        {of_node.lower[l] - x_l, x_l - of_node.upper[l], 0.0});

                    to_box[c] += outside * outside;
                }
            }

            // The farther node waits below the nearer one, which is
            // searched first
            const std::size_t nearer = to_box[1] < to_box[0] ? 1 : 0;

            pending[num_pending++] = {to_box[1 - nearer],
                                      node.nodes[1 - nearer]};
            pending[num_pending++] = {to_box[nearer], node.nodes[nearer]};
        }

        closest.col(q) = found;
    }
}

template class ClosestPointSearch<2>;
template class ClosestPointSearch<3>;

} // namespace iguanax

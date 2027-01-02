/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/geometry/volume_fractions.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

namespace
{

// Distance to zero or to one below which a fraction is set to them: the
// round-off of the sums that give it
constexpr double tolerance = 4096.0 * std::numeric_limits<double>::epsilon();

// Largest number of corners of the piece of a triangle in an element. Each
// of the six cuts adds one corner at most, which gives nine. Round-off may
// put corners that lie on a plane on either side of it, but a cut of n
// corners leaves n + n / 2 at most whatever sides they fall on: those on the
// side that is kept, and one more for every edge from one side to the
// other. Six cuts of three corners then leave 28 at most
constexpr std::size_t max_corners = 28;

} // namespace

template<int d> requires(d == 2 || d == 3)
std::vector<double> volume_fractions(
    const FacetedBoundary<d>& boundary,
    const std::array<KnotVector, d>& knot_vectors,
    const CartesianPartition<d>& elements)
{
    // The knot vectors and the partition are the same on every rank, so that
    // all of them throw alike
    for (int l = 0; l < d; ++l) {
        const KnotVector& knot_vector =
            knot_vectors[static_cast<std::size_t>(l)];

        if (knot_vector.num_elements() != elements.num_elements(l)) {
            throw std::invalid_argument(
                "volume_fractions: "
                "the knot vectors must have the elements of the partition");
        }
    }

    // Ends of the elements of each direction: where each one starts, and
    // where the last one ends
    std::array<std::vector<double>, d> ends;

    // Loop over the directions l
    for (std::size_t l = 0; l < ends.size(); ++l) {
        const KnotVector& knot_vector = knot_vectors[l];
        const std::span<const double> knots = knot_vector.knots();
        const int num_elements = knot_vector.num_elements();

        ends[l].reserve(static_cast<std::size_t>(num_elements) + 1);

        // Loop over the elements e_l of direction l
        for (int e_l = 0; e_l < num_elements; ++e_l) {
            ends[l].push_back(
                knots[static_cast<std::size_t>(knot_vector.element_span(e_l))]);
        }

        ends[l].push_back(knots[static_cast<std::size_t>(
                                    knot_vector.element_span(num_elements - 1))
                                + 1]);
    }

    // Direction k of the rows: the one that the fewest ranks cut, so that
    // the least of the boundary is cut by more than one rank
    int fewest = 0;

    for (int l = 1; l < d; ++l) {
        if (elements.num_ranks(l) < elements.num_ranks(fewest)) {
            fewest = l;
        }
    }

    const std::size_t k = static_cast<std::size_t>(fewest);

    // Elements of the rank, which it numbers as their box with direction 0
    // fastest
    const auto [begin, end] = elements.owned_box();
    std::array<std::int32_t, d> width;
    std::array<std::int32_t, d> stride;
    std::int32_t num_owned = 1;

    for (std::size_t l = 0; l < width.size(); ++l) {
        width[l] = end[l] - begin[l];
        stride[l] = num_owned;
        num_owned *= width[l];
    }

    std::vector<double> fractions(static_cast<std::size_t>(num_owned));

    // The partition leaves no rank without elements today. One without any
    // has no rows
    if (num_owned == 0) {
        return fractions;
    }

    // For each element of the rank: the sum of m (c - x0) over its pieces,
    // that of m, whether a facet meets it, and the sum of m over the pieces
    // after it in its row. The last one starts, at the last element of the
    // rank in each row, as the sum over the pieces after that element
    std::vector<double> moments(fractions.size(), 0.0);
    std::vector<double> measures(fractions.size(), 0.0);
    std::vector<double> after(fractions.size(), 0.0);
    std::vector<bool> met(fractions.size(), false);

    // Loop over the facets f
    for (std::int32_t f = 0; f < boundary.num_facets(); ++f) {
        const typename FacetedBoundary<d>::Corners corners =
            boundary.corners_of(f);

        // Elements that the facet may meet in each direction: from the one
        // that holds the lowest of its coordinates to the one that holds
        // the highest. An element holds its start and not its end, so that
        // a facet on the plane between two elements of a row goes to one of
        // them, the one that starts there, and is counted once. Across the
        // rows they are elements of the rank. Along them they are those of
        // the rank and one more, end[k], which stands for all that lies
        // after its last element
        std::array<std::int32_t, d> first;
        std::array<std::int32_t, d> last;
        std::int32_t num_met = 1;

        // Loop over the directions l
        for (std::size_t l = 0; l < first.size(); ++l) {
            const Eigen::Index direction = static_cast<Eigen::Index>(l);
            const double lowest = corners.row(direction).minCoeff();
            const double highest = corners.row(direction).maxCoeff();
            const std::int32_t from =
                static_cast<std::int32_t>(
                    std::ranges::upper_bound(ends[l], lowest) - ends[l].begin())
                - 1;
            const std::int32_t to =
                static_cast<std::int32_t>(
                    std::ranges::upper_bound(ends[l], highest)
                    - ends[l].begin())
                - 1;

            if (l == k) {
                first[l] = std::clamp(from, begin[l], end[l]);
                last[l] = std::min(to, end[l]);
            }
            else {
                first[l] = std::max(from, begin[l]);
                last[l] = std::min(to, end[l] - 1);
            }

            num_met *= std::max(last[l] - first[l] + 1, 0);
        }

        // Loop over the elements n that the facet may meet, with direction
        // 0 fastest
        for (std::int32_t n = 0; n < num_met; ++n) {
            // Ends of the element in each direction, its place among the
            // elements of the rank, and whether it is the one that stands
            // for all that lies after the rank in the row: that one has no
            // upper end, and its place is that of the last element of the
            // rank in the row
            std::array<double, d> lower;
            std::array<double, d> upper;
            std::int32_t place = 0;
            std::int32_t rest = n;
            bool after_rank = false;

            // Loop over the directions l
            for (std::size_t l = 0; l < lower.size(); ++l) {
                const std::int32_t count = last[l] - first[l] + 1;
                const std::int32_t e_l = first[l] + rest % count;

                rest /= count;
                lower[l] = ends[l][static_cast<std::size_t>(e_l)];

                if (l == k && e_l == end[l]) {
                    after_rank = true;
                    upper[l] = std::numeric_limits<double>::infinity();
                    place += stride[l] * (width[l] - 1);
                }
                else {
                    upper[l] = ends[l][static_cast<std::size_t>(e_l) + 1];
                    place += stride[l] * (e_l - begin[l]);
                }
            }

            // Measure m of the piece of the facet in the element seen along
            // the rows, with the sign of the component k of its normal, and
            // m times the coordinate k of the centre of the piece
            double m = 0.0;
            double moment = 0.0;

            if constexpr (d == 2) {
                // The piece of a segment is a range of its parameter, from
                // zero at its first vertex to one at its second, narrowed
                // direction by direction
                const Eigen::Vector2d start = corners.col(0);
                const Eigen::Vector2d step = corners.col(1) - start;
                double enter = 0.0;
                double leave = 1.0;
                bool missed = false;

                // Loop over the directions l
                for (std::size_t l = 0; l < lower.size(); ++l) {
                    const Eigen::Index direction = static_cast<Eigen::Index>(l);

                    if (step[direction] == 0.0) {
                        // Along the sides of this direction: between them,
                        // or not in the element at all
                        missed = missed || start[direction] < lower[l]
                                 || start[direction] > upper[l];
                    }
                    else {
                        const double to_lower =
                            (lower[l] - start[direction]) / step[direction];
                        const double to_upper =
                            (upper[l] - start[direction]) / step[direction];

                        enter = std::max(enter, std::min(to_lower, to_upper));
                        leave = std::min(leave, std::max(to_lower, to_upper));
                    }
                }

                // The segment misses the element, or only touches it
                if (missed || enter >= leave) {
                    continue;
                }

                const Eigen::Vector2d a = start + enter * step;
                const Eigen::Vector2d b = start + leave * step;

                // The normal (t_1, -t_0) of the piece from a to b, with
                // t = b - a, is not of unit length: it is the unit normal
                // by the length of the piece
                const Eigen::Index along = static_cast<Eigen::Index>(k);

                m = k == 0 ? b[1] - a[1] : a[0] - b[0];
                moment = 0.5 * (a[along] + b[along]) * m;
            }
            else {
                // The piece of a triangle is a convex polygon, cut by the
                // two planes of each direction in turn: each cut reads one
                // polygon and writes what is left of it to the other
                std::array<std::array<std::array<double, 3>, max_corners>, 2>
                    polygons;
                std::size_t left = 0;
                int num_corners = 3;

                // Loop over the vertices v of the triangle
                for (int v = 0; v < 3; ++v) {
                    polygons[left][static_cast<std::size_t>(v)] = {
                        corners(0, v), corners(1, v), corners(2, v)};
                }

                // Loop over the directions l
                for (std::size_t l = 0; l < lower.size(); ++l) {
                    // Loop over the two planes of direction l: the lower
                    // one keeps x_l >= lower, and the upper one x_l <= upper
                    for (const double sense : {1.0, -1.0}) {
                        const double bound = sense > 0.0 ? lower[l] : upper[l];
                        const std::array<std::array<double, 3>, max_corners>&
                            whole = polygons[left];
                        std::array<std::array<double, 3>, max_corners>& cut =
                            polygons[1 - left];
                        const int num_whole = num_corners;

                        num_corners = 0;

                        // Loop over the corners v of the polygon, each
                        // with the edge to the next one
                        for (int v = 0; v < num_whole; ++v) {
                            const std::array<double, 3>& from =
                                whole[static_cast<std::size_t>(v)];
                            const std::array<double, 3>& to =
                                whole[static_cast<std::size_t>((v + 1)
                                                               % num_whole)];

                            // Distances to the plane, positive on the side
                            // that is kept
                            const double from_plane = sense * (from[l] - bound);
                            const double to_plane = sense * (to[l] - bound);

                            if (from_plane >= 0.0) {
                                cut[static_cast<std::size_t>(num_corners++)] =
                                    from;
                            }

                            // The edge crosses the plane: the point where
                            // it does is a corner
                            if ((from_plane >= 0.0) != (to_plane >= 0.0)) {
                                const double t =
                                    from_plane / (from_plane - to_plane);

                                cut[static_cast<std::size_t>(num_corners++)] = {
                                    from[0] + t * (to[0] - from[0]),
                                    from[1] + t * (to[1] - from[1]),
                                    from[2] + t * (to[2] - from[2])};
                            }
                        }

                        left = 1 - left;
                    }
                }

                const std::array<std::array<double, 3>, max_corners>& polygon =
                    polygons[left];

                // The triangle misses the element. Where it only touches
                // it, a polygon without area may be left, which adds nothing
                if (num_corners < 3) {
                    continue;
                }

                // The polygon is the triangles of its first corner a with
                // every two corners b and c that follow one another. Each
                // adds half the component k of (b - a) x (c - a), taken
                // with the two directions l_1 and l_2 after k in turn, and
                // that by the coordinate k of its centre
                const std::size_t l_1 = (k + 1) % 3;
                const std::size_t l_2 = (k + 2) % 3;
                const std::array<double, 3>& a = polygon[0];

                // Loop over the corners v, each the b of a triangle whose c
                // is the next one
                for (int v = 1; v + 1 < num_corners; ++v) {
                    const std::array<double, 3>& b =
                        polygon[static_cast<std::size_t>(v)];
                    const std::array<double, 3>& c =
                        polygon[static_cast<std::size_t>(v) + 1];
                    const double m_v =
                        0.5
                        * ((b[l_1] - a[l_1]) * (c[l_2] - a[l_2])
                           - (b[l_2] - a[l_2]) * (c[l_1] - a[l_1]));

                    m += m_v;
                    moment += m_v * (a[k] + b[k] + c[k]) / 3.0;
                }
            }

            if (after_rank) {
                after[static_cast<std::size_t>(place)] += m;
            }
            else {
                const std::size_t e = static_cast<std::size_t>(place);

                moments[e] += moment - m * lower[k];
                measures[e] += m;
                met[e] = true;
            }
        }
    }

    // The boundary of a domain that is not bounded encloses what the domain
    // leaves out
    const double unbounded = boundary.bounded() ? 0.0 : 1.0;

    // Loop over the elements e of the rank, the last one first, so that the
    // element after each one along its row comes before it
    for (std::int32_t e = num_owned - 1; e >= 0; --e) {
        const std::size_t index = static_cast<std::size_t>(e);
        const std::size_t next = static_cast<std::size_t>(e + stride[k]);

        // The pieces after an element are those of the next one and those
        // after it
        if ((e / stride[k]) % width[k] + 1 < width[k]) {
            after[index] = after[next] + measures[next];
        }

        // Measure of the element, and its length along the row
        double measure = 1.0;
        double length = 0.0;

        // Loop over the directions l
        for (std::size_t l = 0; l < width.size(); ++l) {
            const std::size_t e_l =
                static_cast<std::size_t>(begin[l] + (e / stride[l]) % width[l]);
            const double length_l = ends[l][e_l + 1] - ends[l][e_l];

            measure *= length_l;

            if (l == k) {
                length = length_l;
            }
        }

        double fraction = std::clamp(
            unbounded + (moments[index] + length * after[index]) / measure, 0.0,
            1.0);

        if (!met[index]) {
            // No facet meets the element: it lies wholly in the domain, or
            // wholly out of it
            fraction = std::round(fraction);
        }
        else if (fraction < tolerance) {
            fraction = 0.0;
        }
        else if (fraction > 1.0 - tolerance) {
            fraction = 1.0;
        }

        fractions[index] = fraction;
    }

    return fractions;
}

template std::vector<double> volume_fractions<2>(
    const FacetedBoundary<2>&,
    const std::array<KnotVector, 2>&,
    const CartesianPartition<2>&);
template std::vector<double> volume_fractions<3>(
    const FacetedBoundary<3>&,
    const std::array<KnotVector, 3>&,
    const CartesianPartition<3>&);

} // namespace iguanax

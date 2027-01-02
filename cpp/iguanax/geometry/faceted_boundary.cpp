/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/geometry/faceted_boundary.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

template<int d> requires(d == 2 || d == 3)
FacetedBoundary<d>::FacetedBoundary(Eigen::MatrixXd vertices,
                                    std::vector<Facet> facets)
    : vertices_(std::move(vertices)), facets_(std::move(facets))
{
    if (facets_.empty()) {
        throw std::invalid_argument("FacetedBoundary: "
                                    "the boundary must have a facet");
    }

    if (vertices_.rows() != d) {
        throw std::invalid_argument(
            "FacetedBoundary: "
            "the vertices must have a row per direction");
    }

    if (!vertices_.allFinite()) {
        throw std::invalid_argument(
            "FacetedBoundary: "
            "the coordinates of the vertices must be finite");
    }

    const std::int64_t num_vertices = vertices_.cols();

    // Loop over the facets
    for (const Facet& facet : facets_) {
        // Loop over the vertices v of the facet, each against the next one
        for (std::size_t v = 0; v < facet.size(); ++v) {
            const std::int32_t next = facet[(v + 1) % facet.size()];

            if (facet[v] < 0 || facet[v] >= num_vertices || facet[v] == next) {
                throw std::invalid_argument(
                    "FacetedBoundary: "
                    "the vertices of a facet must exist and differ");
            }
        }
    }

    bool closed = true;

    if constexpr (d == 2) {
        // Facets that each vertex starts, less those that it ends
        std::vector<std::int32_t> balance(
            static_cast<std::size_t>(num_vertices), 0);

        for (const Facet& facet : facets_) {
            ++balance[static_cast<std::size_t>(facet[0])];
            --balance[static_cast<std::size_t>(facet[1])];
        }

        for (const std::int32_t left : balance) {
            closed = closed && left == 0;
        }
    }
    else {
        // Every time that a facet runs an edge: the edge, as its two
        // vertices with the lower one first, and one where the facet runs
        // it from the lower vertex to the higher one, or minus one
        std::vector<std::pair<std::array<std::int32_t, 2>, std::int32_t>> runs;

        runs.reserve(3 * facets_.size());

        // Loop over the facets
        for (const Facet& facet : facets_) {
            // Loop over the vertices v of the facet, each with the edge to
            // the next one
            for (std::size_t v = 0; v < facet.size(); ++v) {
                const std::int32_t from = facet[v];
                const std::int32_t to = facet[(v + 1) % facet.size()];

                runs.push_back({{std::min(from, to), std::max(from, to)},
                                from < to ? 1 : -1});
            }
        }

        std::ranges::sort(runs);

        // Runs of one edge, which follow one another, one way less the
        // other
        std::int32_t sum = 0;

        for (std::size_t r = 0; r < runs.size(); ++r) {
            sum += runs[r].second;

            if (r + 1 == runs.size() || runs[r + 1].first != runs[r].first) {
                closed = closed && sum == 0;
                sum = 0;
            }
        }
    }

    if (!closed) {
        throw std::invalid_argument("FacetedBoundary: "
                                    "the boundary must be closed");
    }

    // Measure that the boundary encloses, by the divergence theorem: each
    // facet adds that of the simplex that it forms with a point, here a
    // vertex of the boundary, with the sign of its normal
    const Eigen::Vector<double, d> origin = vertices_.col(facets_[0][0]);
    double enclosed = 0.0;

    for (const Facet& facet : facets_) {
        if constexpr (d == 2) {
            const Eigen::Vector2d a = vertices_.col(facet[0]) - origin;
            const Eigen::Vector2d b = vertices_.col(facet[1]) - origin;

            // Twice the area of the triangle of the origin, a and b
            enclosed += a[0] * b[1] - a[1] * b[0];
        }
        else {
            const Eigen::Vector3d a = vertices_.col(facet[0]) - origin;
            const Eigen::Vector3d b = vertices_.col(facet[1]) - origin;
            const Eigen::Vector3d c = vertices_.col(facet[2]) - origin;

            // Six times the volume of the tetrahedron of the origin, a, b
            // and c: a . (b x c)
            enclosed += a[0] * (b[1] * c[2] - b[2] * c[1])
                        + a[1] * (b[2] * c[0] - b[0] * c[2])
                        + a[2] * (b[0] * c[1] - b[1] * c[0]);
        }
    }

    bounded_ = enclosed >= 0.0;
}

template<int d> requires(d == 2 || d == 3)
typename FacetedBoundary<d>::Corners FacetedBoundary<d>::corners_of(
    std::int32_t facet) const noexcept
{
    const Facet& vertices = facets_[static_cast<std::size_t>(facet)];
    Corners corners;

    for (std::size_t v = 0; v < vertices.size(); ++v) {
        corners.col(static_cast<Eigen::Index>(v)) = vertices_.col(vertices[v]);
    }

    return corners;
}

template class FacetedBoundary<2>;
template class FacetedBoundary<3>;

} // namespace iguanax

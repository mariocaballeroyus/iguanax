/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GEOMETRY_FACETED_BOUNDARY_HPP
#define IGUANAX_GEOMETRY_FACETED_BOUNDARY_HPP

#include <array>
#include <cstdint>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

/**
 * @brief Boundary of a domain made of flat facets: segments in the plane
 *        and triangles in space
 *
 * A facet is given by its d vertices, and their order gives its normal: for
 * the segment from a to b, with the tangent t = b - a, it is (t_1, -t_0),
 * to the right of the way from a to b, and for the triangle of a, b and c
 * it is (b - a) x (c - a). The normals point out of the domain. So a
 * polygon whose vertices run counterclockwise bounds its inside, and the
 * same polygon run clockwise bounds everything but its inside: the domain
 * around a body, whose facets point into the body
 *
 * The boundary is closed: every vertex of a boundary in the plane starts as
 * many facets as it ends, and every edge of one in space is run one way as
 * often as the other. Facets meet where they name the same vertices: two
 * vertices at one place are two vertices, so facets that are each given
 * with vertices of their own, as some files list them, form no closed
 * boundary. It may have several parts, such as several bodies, or a body
 * with a hole. The measure that it encloses, with the sign of its normals,
 * tells whether the domain is bounded: where that measure is negative it is
 * not, and the domain is the whole space but for what the boundary encloses
 *
 * Replicated: every rank that uses the boundary builds it from the same
 * arguments, without communicating. Its size grows with the surface of the
 * domain, not with its volume
 *
 * @tparam d Number of directions of the space, 2 or 3
 */
template<int d> requires(d == 2 || d == 3)
class FacetedBoundary
{
public:
    /// @brief Vertices of a facet, in the order that gives its normal
    using Facet = std::array<std::int32_t, d>;

    /// @brief Coordinates of the vertices of a facet, one per column, of
    ///        size (d,d)
    using Corners = Eigen::Matrix<double, d, d>;

    /**
     * @brief Takes the vertices and the facets of a closed boundary
     *
     * @param vertices Coordinates of the vertices, of size
     *        (d,num_vertices), with one column per vertex. A vertex may
     *        belong to no facet
     * @param facets Vertices of each facet, in the order that gives its
     *        normal
     *
     * @pre There are fewer than 2^31 vertices and facets
     * @pre The boundary does not cross itself, so that it is that of a
     *      domain: closed parts that cross one another are not refused
     *
     * @throws std::invalid_argument If there is no facet
     * @throws std::invalid_argument If @p vertices has other than d rows,
     *         or a coordinate that is not finite
     * @throws std::invalid_argument If a vertex of a facet does not exist,
     *         or is another vertex of the same facet
     * @throws std::invalid_argument If the boundary is not closed
     */
    FacetedBoundary(Eigen::MatrixXd vertices, std::vector<Facet> facets);

    /// @brief Number of facets
    std::int32_t num_facets() const noexcept
    {
        return static_cast<std::int32_t>(facets_.size());
    }

    /**
     * @brief Coordinates of the vertices of a facet, in the order that
     *        gives its normal
     *
     * @param facet Facet
     *
     * @pre @p facet lies in [0, num_facets())
     */
    Corners corners_of(std::int32_t facet) const noexcept;

    /// @brief Whether the domain is bounded: the measure that the boundary
    ///        encloses is not negative
    bool bounded() const noexcept { return bounded_; }

private:
    /// @brief Coordinates of the vertices, of size (d,num_vertices)
    Eigen::MatrixXd vertices_;

    /// @brief Vertices of each facet
    std::vector<Facet> facets_;

    /// @brief Whether the domain is bounded
    bool bounded_;
};

extern template class FacetedBoundary<2>;
extern template class FacetedBoundary<3>;

} // namespace iguanax

#endif // IGUANAX_GEOMETRY_FACETED_BOUNDARY_HPP

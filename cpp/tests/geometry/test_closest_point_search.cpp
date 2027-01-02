/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/geometry/closest_point_search.hpp>
#include <iguanax/geometry/faceted_boundary.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

using iguanax::ClosestPointSearch;
using iguanax::FacetedBoundary;

namespace
{

/// @brief What a distance may differ by from the least one: round-off, for
///        bodies and points of a size of about one
constexpr double tolerance = 1e-13;

/// @brief A closed boundary as its vertices and its facets
template<int d> struct Body
{
    Eigen::MatrixXd vertices;
    std::vector<typename FacetedBoundary<d>::Facet> facets;
};

/// @brief Two bodies as one boundary
template<int d> Body<d> joined(const Body<d>& one, const Body<d>& other)
{
    Body<d> both{
        Eigen::MatrixXd(d, one.vertices.cols() + other.vertices.cols()),
        one.facets};
    const std::int32_t shift = static_cast<std::int32_t>(one.vertices.cols());

    both.vertices << one.vertices, other.vertices;

    // Loop over the facets of the other body, whose vertices come after
    // those of the first one
    for (typename FacetedBoundary<d>::Facet facet : other.facets) {
        // Loop over the vertices of the facet
        for (std::int32_t& vertex : facet) {
            vertex += shift;
        }

        both.facets.push_back(facet);
    }

    return both;
}

/// @brief A star of some points, counterclockwise: its corners lie in turn
///        at an outer and at an inner distance from its centre. With equal
///        distances it is a regular polygon of twice as many sides
Body<2> star(int num_points,
             double outer,
             double inner,
             const std::array<double, 2>& centre)
{
    const std::int32_t num_corners = 2 * num_points;
    Body<2> body{Eigen::MatrixXd(2, num_corners), {}};

    for (std::int32_t v = 0; v < num_corners; ++v) {
        const double distance = v % 2 == 0 ? outer : inner;
        const double angle = 0.3 + std::numbers::pi * v / num_points;

        body.vertices(0, v) = centre[0] + distance * std::cos(angle);
        body.vertices(1, v) = centre[1] + distance * std::sin(angle);
        body.facets.push_back({v, (v + 1) % num_corners});
    }

    return body;
}

/// @brief The prism of a polygon of the plane along direction 2, between
///        two of its coordinates
Body<3> prism(const Body<2>& polygon, double from, double to)
{
    const std::int32_t num_corners =
        static_cast<std::int32_t>(polygon.vertices.cols());
    Body<3> body{Eigen::MatrixXd(3, 2 * num_corners), {}};

    // Loop over the corners v of the polygon: one vertex at each end of
    // the prism, the two triangles of the side to the next corner, and a
    // triangle of each end, which share the first corner
    for (std::int32_t v = 0; v < num_corners; ++v) {
        const std::int32_t next = (v + 1) % num_corners;

        body.vertices.col(v) << polygon.vertices.col(v), from;
        body.vertices.col(v + num_corners) << polygon.vertices.col(v), to;
        body.facets.push_back({v, next, next + num_corners});
        body.facets.push_back({v, next + num_corners, v + num_corners});

        if (v >= 1 && next != 0) {
            body.facets.push_back({0, next, v});
            body.facets.push_back(
                {num_corners, v + num_corners, next + num_corners});
        }
    }

    return body;
}

/// @brief A body whose vertices lie on a sphere: an icosahedron, with every
///        triangle divided into four some times, and the new vertices moved
///        onto the sphere
Body<3> faceted_sphere(double radius,
                       const Eigen::Vector3d& centre,
                       int num_divisions)
{
    const double g = std::numbers::phi;
    std::vector<Eigen::Vector3d> points{
        {-1.0, g, 0.0}, {1.0, g, 0.0}, {-1.0, -g, 0.0}, {1.0, -g, 0.0},
        {0.0, -1.0, g}, {0.0, 1.0, g}, {0.0, -1.0, -g}, {0.0, 1.0, -g},
        {g, 0.0, -1.0}, {g, 0.0, 1.0}, {-g, 0.0, -1.0}, {-g, 0.0, 1.0}};
    std::vector<FacetedBoundary<3>::Facet> facets{
        {0, 11, 5}, {0, 5, 1},  {0, 1, 7},   {0, 7, 10}, {0, 10, 11},
        {1, 5, 9},  {5, 11, 4}, {11, 10, 2}, {10, 7, 6}, {7, 1, 8},
        {3, 9, 4},  {3, 4, 2},  {3, 2, 6},   {3, 6, 8},  {3, 8, 9},
        {4, 9, 5},  {2, 4, 11}, {6, 2, 10},  {8, 6, 7},  {9, 8, 1}};

    // Loop over the divisions
    for (int division = 0; division < num_divisions; ++division) {
        // Vertex at the middle of each edge, by its two ends
        std::map<std::pair<std::int32_t, std::int32_t>, std::int32_t> middles;
        std::vector<FacetedBoundary<3>::Facet> finer;

        // Loop over the triangles, each divided into four
        for (const FacetedBoundary<3>::Facet& facet : facets) {
            FacetedBoundary<3>::Facet middle;

            // Loop over the corners v, each with the edge to the next one
            for (std::size_t v = 0; v < 3; ++v) {
                const std::int32_t from = facet[v];
                const std::int32_t to = facet[(v + 1) % 3];
                const std::pair<std::int32_t, std::int32_t> edge{
                    std::min(from, to), std::max(from, to)};

                if (!middles.contains(edge)) {
                    middles[edge] = static_cast<std::int32_t>(points.size());
                    points.push_back((points[static_cast<std::size_t>(from)]
                                      + points[static_cast<std::size_t>(to)])
                                         .normalized()
                                     * points[0].norm());
                }

                middle[v] = middles[edge];
            }

            finer.push_back({facet[0], middle[0], middle[2]});
            finer.push_back({facet[1], middle[1], middle[0]});
            finer.push_back({facet[2], middle[2], middle[1]});
            finer.push_back(middle);
        }

        facets = finer;
    }

    Body<3> body{Eigen::MatrixXd(3, points.size()), facets};

    for (std::size_t v = 0; v < points.size(); ++v) {
        body.vertices.col(static_cast<Eigen::Index>(v)) =
            centre + radius * points[v].normalized();
    }

    return body;
}

/// @brief Closest point of a segment to a point, written another way than
///        in the library: the nearer of its two ends or, where it falls
///        between them and lies nearer, the foot of the perpendicular
template<int d>
Eigen::Vector<double, d> on_segment(const Eigen::Vector<double, d>& a,
                                    const Eigen::Vector<double, d>& b,
                                    const Eigen::Vector<double, d>& x)
{
    Eigen::Vector<double, d> nearest =
        (a - x).squaredNorm() <= (b - x).squaredNorm() ? a : b;
    const Eigen::Vector<double, d> ab = b - a;

    if (ab.squaredNorm() > 0.0) {
        const double t = (x - a).dot(ab) / ab.squaredNorm();
        const Eigen::Vector<double, d> foot = a + t * ab;

        if (t > 0.0 && t < 1.0
            && (foot - x).squaredNorm() < (nearest - x).squaredNorm()) {
            nearest = foot;
        }
    }

    return nearest;
}

/// @brief Closest point of a facet to a point, written another way than in
///        the library. For a triangle: the foot of the perpendicular to its
///        plane where it falls in the triangle, from the two equations that
///        make the distance least, and else the nearest of the closest
///        points of its three edges
template<int d>
Eigen::Vector<double, d> on_facet(
    const typename FacetedBoundary<d>::Corners& corners,
    const Eigen::Vector<double, d>& x)
{
    if constexpr (d == 2) {
        return on_segment<2>(corners.col(0), corners.col(1), x);
    }
    else {
        const Eigen::Vector3d a = corners.col(0);
        const Eigen::Vector3d ab = corners.col(1) - a;
        const Eigen::Vector3d ac = corners.col(2) - a;

        // (ab . ab) v + (ab . ac) w = ab . (x - a), and the same with ac
        const double determinant =
            ab.dot(ab) * ac.dot(ac) - ab.dot(ac) * ab.dot(ac);

        if (determinant > 1e-12 * ab.dot(ab) * ac.dot(ac)) {
            const double v =
                (ac.dot(ac) * ab.dot(x - a) - ab.dot(ac) * ac.dot(x - a))
                / determinant;
            const double w =
                (ab.dot(ab) * ac.dot(x - a) - ab.dot(ac) * ab.dot(x - a))
                / determinant;

            if (v >= 0.0 && w >= 0.0 && v + w <= 1.0) {
                return a + v * ab + w * ac;
            }
        }

        Eigen::Vector3d nearest = a;
        double least = (a - x).squaredNorm();

        // Loop over the corners v, each with the edge to the next one
        for (Eigen::Index v = 0; v < 3; ++v) {
            const Eigen::Vector3d on_edge =
                on_segment<3>(corners.col(v), corners.col((v + 1) % 3), x);

            if ((on_edge - x).squaredNorm() < least) {
                least = (on_edge - x).squaredNorm();
                nearest = on_edge;
            }
        }

        return nearest;
    }
}

/// @brief Distance from a point to a boundary, with every facet tried in
///        turn
template<int d>
double distance_to(const FacetedBoundary<d>& boundary,
                   const Eigen::Vector<double, d>& x)
{
    double least = (on_facet<d>(boundary.corners_of(0), x) - x).norm();

    for (std::int32_t f = 1; f < boundary.num_facets(); ++f) {
        least = std::min(least,
                         (on_facet<d>(boundary.corners_of(f), x) - x).norm());
    }

    return least;
}

/// @brief Points of the tests around a body of a size of about one, one per
///        column: some spread over a box that holds it, some far from it,
///        and the corners and the centre of some of its facets
template<int d>
Eigen::MatrixXd points_around(const FacetedBoundary<d>& boundary)
{
    const Eigen::Index num_spread = 60;
    const Eigen::Index num_far = 8;
    const std::int32_t step = std::max(boundary.num_facets() / 12, 1);
    const Eigen::Index num_sampled = (boundary.num_facets() + step - 1) / step;
    Eigen::MatrixXd points(d, num_spread + num_far + (d + 1) * num_sampled);

    // Loop over the points q of the box and those far from it
    for (Eigen::Index q = 0; q < num_spread + num_far; ++q) {
        const double size = q < num_spread ? 1.3 : 60.0;

        // Loop over the directions l
        for (Eigen::Index l = 0; l < d; ++l) {
            points(l, q) = size
                           * std::sin(1.0 + 12.9898 * static_cast<double>(q)
                                      + 4.1 * static_cast<double>(l * (q + 1)));
        }
    }

    Eigen::Index q = num_spread + num_far;

    // Loop over some of the facets f
    for (std::int32_t f = 0; f < boundary.num_facets(); f += step) {
        const typename FacetedBoundary<d>::Corners corners =
            boundary.corners_of(f);

        points.middleCols(q, d) = corners;
        points.col(q + d) = corners.rowwise().mean();
        q += d + 1;
    }

    return points;
}

/// @brief What the search of the closest points of a boundary gives for
///        some points, against every facet tried in turn: the largest
///        difference between the distance to the point found and the least
///        distance, and the largest distance from a point found to the
///        boundary
template<int d>
std::array<double, 2> largest_differences(const FacetedBoundary<d>& boundary,
                                          const Eigen::MatrixXd& points)
{
    const ClosestPointSearch<d> search(boundary);
    Eigen::MatrixXd closest;
    std::array<double, 2> largest{0.0, 0.0};

    search.closest_to(points, closest);

    if (closest.rows() != points.rows() || closest.cols() != points.cols()) {
        return {1.0, 1.0};
    }

    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        const Eigen::Vector<double, d> x = points.col(q);
        const Eigen::Vector<double, d> found = closest.col(q);
        const double least = distance_to<d>(boundary, x);

        // Relative to the distance where the point lies far
        largest[0] = std::max(largest[0], std::abs((found - x).norm() - least)
                                              / std::max(1.0, least));
        largest[1] = std::max(largest[1], distance_to<d>(boundary, found));
    }

    return largest;
}

/// @brief A facet as a closed boundary: the facet and the same one run the
///        other way. A triangle is turned over by exchanging two of its
///        corners, and the third one, which is kept, is then the same corner
///        of both: so is the edge across it. A mistake about a corner or an
///        edge shows with the turn that keeps it, since with the others the
///        triangle turned over finds the closest point by another way
template<int d>
FacetedBoundary<d> both_ways(const Eigen::MatrixXd& corners,
                             std::size_t kept = 0)
{
    if constexpr (d == 2) {
        return FacetedBoundary<2>(corners, {{0, 1}, {1, 0}});
    }
    else {
        FacetedBoundary<3>::Facet turned{0, 1, 2};

        std::swap(turned[(kept + 1) % 3], turned[(kept + 2) % 3]);

        return FacetedBoundary<3>(corners, {{0, 1, 2}, turned});
    }
}

/// @brief Closest point of a boundary to one point
template<int d>
Eigen::Vector<double, d> closest_of(const FacetedBoundary<d>& boundary,
                                    const Eigen::Vector<double, d>& x)
{
    const ClosestPointSearch<d> search(boundary);
    const Eigen::MatrixXd points = x;
    Eigen::MatrixXd closest;

    search.closest_to(points, closest);

    return closest;
}

} // namespace

TEST_CASE("The closest point of a boundary to a point is at the least "
          "distance that any of its facets has, and lies on the boundary",
          "[closest_point_search]")
{
    SECTION("In the plane")
    {
        // Two stars, a polygon of two hundred sides, and that polygon with
        // two smaller stars away from it: few facets, which one node
        // holds, and many
        const Body<2> few = star(2, 0.8, 0.35, {0.1, -0.05});
        const Body<2> pointed = star(7, 0.9, 0.3, {0.1, -0.05});
        const Body<2> round = star(100, 0.6, 0.6, {-0.2, 0.15});
        const Body<2> several =
            joined(joined(round, star(7, 0.25, 0.1, {0.9, -0.8})),
                   star(3, 0.2, 0.1, {1.0, 0.9}));

        for (const Body<2>* body : {&few, &pointed, &round, &several}) {
            const FacetedBoundary<2> boundary(body->vertices, body->facets);
            const std::array<double, 2> largest =
                largest_differences<2>(boundary, points_around<2>(boundary));

            CAPTURE(boundary.num_facets(), largest[0], largest[1]);
            REQUIRE(largest[0] <= tolerance);
            REQUIRE(largest[1] <= tolerance);
        }
    }

    SECTION("In space")
    {
        // An icosahedron, a sphere of 320 facets, the prism of a star, and
        // three bodies away from one another: a coarser sphere, the prism
        // of a smaller star and a smaller icosahedron
        const Body<3> few = faceted_sphere(0.7, {0.05, -0.1, 0.0}, 0);
        const Body<3> round = faceted_sphere(0.6, {-0.2, 0.15, 0.1}, 2);
        const Body<3> pointed =
            prism(star(7, 0.9, 0.3, {0.1, -0.05}), -0.4, 0.5);
        const Body<3> several =
            joined(joined(faceted_sphere(0.6, {-0.2, 0.15, 0.1}, 1),
                          prism(star(3, 0.25, 0.1, {0.9, -0.8}), 0.2, 0.6)),
                   faceted_sphere(0.2, {1.0, 0.9, -0.8}, 0));

        for (const Body<3>* body : {&few, &round, &pointed, &several}) {
            const FacetedBoundary<3> boundary(body->vertices, body->facets);
            const std::array<double, 2> largest =
                largest_differences<3>(boundary, points_around<3>(boundary));

            CAPTURE(boundary.num_facets(), largest[0], largest[1]);
            REQUIRE(largest[0] <= tolerance);
            REQUIRE(largest[1] <= tolerance);
        }
    }
}

TEST_CASE("The closest point of a triangle is the foot of the perpendicular "
          "to its plane, that to its nearest edge, or its nearest corner",
          "[closest_point_search]")
{
    // The triangle of a = (0, 0), b = (2, 0) and c = (0, 1) in a plane, and
    // points at some height over it: above its inside, and over the part of
    // the plane nearest to each corner and to each edge. Each point with
    // its closest point, in the coordinates of that plane
    const std::array<std::array<double, 5>, 9> cases{
        {{0.5, 0.25, 3.0, 0.5, 0.25},
         {-1.0, -1.0, 2.0, 0.0, 0.0},
         {3.0, -1.0, 0.5, 2.0, 0.0},
         {-1.0, 2.0, 1.0, 0.0, 1.0},
         {1.0, -2.0, 1.0, 1.0, 0.0},
         {-3.0, 0.5, 2.0, 0.0, 0.5},
         {2.0, 2.5, 1.0, 1.0, 0.5},
         {0.7, 0.3, 0.0, 0.7, 0.3},
         {1.0, 0.5, -2.0, 1.0, 0.5}}};

    // The plane as it is, and turned and moved off the directions of space:
    // its origin, and its two directions and its normal as columns
    Eigen::Matrix3d turned;

    turned << 0.36, 0.48, -0.8, -0.8, 0.6, 0.0, 0.48, 0.64, 0.6;

    const std::array<std::pair<Eigen::Vector3d, Eigen::Matrix3d>, 2> frames{
        {{Eigen::Vector3d::Zero(), Eigen::Matrix3d::Identity()},
         {Eigen::Vector3d(0.3, -1.2, 0.7), turned}}};

    // Loop over the frames
    for (const auto& [origin, directions] : frames) {
        Eigen::MatrixXd corners(3, 3);

        corners.col(0) = origin;
        corners.col(1) = origin + 2.0 * directions.col(0);
        corners.col(2) = origin + directions.col(1);

        // Loop over the corners kept where the triangle is turned over
        for (std::size_t kept = 0; kept < 3; ++kept) {
            const FacetedBoundary<3> boundary = both_ways<3>(corners, kept);

            // Loop over the points
            for (const std::array<double, 5>& point : cases) {
                const Eigen::Vector3d x =
                    origin
                    + directions
                          * Eigen::Vector3d(point[0], point[1], point[2]);
                const Eigen::Vector3d expected =
                    origin
                    + directions * Eigen::Vector3d(point[3], point[4], 0.0);
                const Eigen::Vector3d found = closest_of<3>(boundary, x);

                CAPTURE(kept, point[0], point[1], point[2]);
                REQUIRE((found - expected).norm() <= tolerance);
            }
        }
    }
}

TEST_CASE("A facet without measure is taken by its edges: a triangle whose "
          "corners lie on a line is the segment that holds them, and a "
          "segment without length is a point",
          "[closest_point_search]")
{
    SECTION("Triangles on a line")
    {
        // Lines along many directions, each with three corners at the
        // places 0, t_1 and t_2 along it, in each order, and a point across
        // a place s of the line: its closest point is at s, kept between the
        // first and the last corner. The corners lie on the line up to
        // round-off, so the area that they give is zero or a little more
        double largest = 0.0;

        // Loop over the lines n
        for (int n = 0; n < 40; ++n) {
            const Eigen::Vector3d origin(0.2 + 0.03 * n, -0.4, 0.1 * (n % 7));
            const Eigen::Vector3d along =
                Eigen::Vector3d(std::sin(1.0 + n), std::cos(0.3 + 2.0 * n),
                                std::sin(1.0 + 0.7 * n))
                    .normalized();

            // A direction across the line: across it and the direction of
            // space along which it runs least
            Eigen::Index least = 0;

            along.cwiseAbs().minCoeff(&least);

            const Eigen::Vector3d across =
                (Eigen::Vector3d::Unit(least) - along[least] * along)
                    .normalized();
            const double t_1 = 0.3 + 0.1 * (n % 5);
            const double t_2 = 1.0 + 0.37 * (n % 6);
            const std::array<std::array<double, 3>, 3> orders{
                {{0.0, t_1, t_2}, {t_1, t_2, 0.0}, {t_2, 0.0, t_1}}};

            // Places of the line across which the points lie: before it, on
            // it and after it
            const std::array<double, 4> across_places{
                -0.8, 0.1 * t_1, 0.5 * (t_1 + t_2), t_2 + 0.6};

            // Loop over the orders of the corners
            for (const std::array<double, 3>& places : orders) {
                Eigen::MatrixXd corners(3, 3);

                // Loop over the corners v
                for (Eigen::Index v = 0; v < 3; ++v) {
                    corners.col(v) =
                        origin + places[static_cast<std::size_t>(v)] * along;
                }

                // Loop over the corners kept where the triangle is turned
                // over
                for (std::size_t kept = 0; kept < 3; ++kept) {
                    const FacetedBoundary<3> boundary =
                        both_ways<3>(corners, kept);

                    // Loop over the places s of the line across which the
                    // points lie
                    for (const double s : across_places) {
                        const Eigen::Vector3d x =
                            origin + s * along + (0.2 + 0.5 * t_1) * across;
                        const Eigen::Vector3d expected =
                            origin + std::clamp(s, 0.0, t_2) * along;

                        largest = std::max(
                            largest,
                            (closest_of<3>(boundary, x) - expected).norm());
                    }
                }
            }
        }

        CAPTURE(largest);
        REQUIRE(largest <= tolerance);
    }

    SECTION("A triangle with two corners at one place, and with all three")
    {
        // The corners at one place are the first two, the last two, and the
        // first and the last
        const std::array<std::array<double, 3>, 3> orders{
            {{0.0, 0.0, 1.0}, {1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}}};
        Eigen::MatrixXd three(3, 3);

        three << 0.5, 0.5, 0.5, -0.2, -0.2, -0.2, 0.3, 0.3, 0.3;

        // Loop over the corners kept where the triangle is turned over
        for (std::size_t kept = 0; kept < 3; ++kept) {
            // Loop over the orders of the corners, at 0 or at 1 along
            // direction 0
            for (const std::array<double, 3>& places : orders) {
                Eigen::MatrixXd two = Eigen::MatrixXd::Zero(3, 3);

                two.row(0) << places[0], places[1], places[2];

                const Eigen::Vector3d on_two = closest_of<3>(
                    both_ways<3>(two, kept), Eigen::Vector3d(0.4, 1.0, -2.0));

                CAPTURE(kept, places[0], places[1], places[2]);
                REQUIRE((on_two - Eigen::Vector3d(0.4, 0.0, 0.0)).norm()
                        <= tolerance);
            }

            const Eigen::Vector3d on_three = closest_of<3>(
                both_ways<3>(three, kept), Eigen::Vector3d(0.4, 1.0, -2.0));

            CAPTURE(kept);
            REQUIRE((on_three - Eigen::Vector3d(0.5, -0.2, 0.3)).norm()
                    <= tolerance);
        }
    }

    SECTION("A segment without length")
    {
        Eigen::MatrixXd corners(2, 2);

        corners << 0.5, 0.5, -0.2, -0.2;

        const Eigen::Vector2d found =
            closest_of<2>(both_ways<2>(corners), Eigen::Vector2d(3.0, 1.0));

        REQUIRE((found - Eigen::Vector2d(0.5, -0.2)).norm() <= tolerance);
    }
}

TEST_CASE("The closest points are as many as the points, which may be none",
          "[closest_point_search]")
{
    const Body<2> body = star(3, 0.5, 0.2, {0.0, 0.0});
    const ClosestPointSearch<2> search(
        FacetedBoundary<2>(body.vertices, body.facets));

    // What the closest points held before is of another size
    Eigen::MatrixXd closest = Eigen::MatrixXd::Constant(5, 3, 7.0);

    search.closest_to(Eigen::MatrixXd(2, 0), closest);

    REQUIRE(closest.rows() == 2);
    REQUIRE(closest.cols() == 0);

    search.closest_to(Eigen::MatrixXd::Constant(2, 4, 0.1), closest);

    REQUIRE(closest.rows() == 2);
    REQUIRE(closest.cols() == 4);
}

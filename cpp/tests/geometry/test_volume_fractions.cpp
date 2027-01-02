/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/geometry/faceted_boundary.hpp>
#include <iguanax/geometry/volume_fractions.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>

using iguanax::CartesianPartition;
using iguanax::FacetedBoundary;
using iguanax::KnotVector;
using iguanax::volume_fractions;

namespace
{

/// @brief What a fraction may differ by from its closed form: the round-off
///        of the sums along a row
constexpr double tolerance = 1e-12;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Ends of the elements of the tests in each direction: 6, 5 and 4
///        elements of unequal lengths, from -1 to 1
const std::array<std::vector<double>, 3> test_ends{
    {{-1.0, -0.6, -0.1, 0.15, 0.5, 0.8, 1.0},
     {-1.0, -0.5, -0.2, 0.3, 0.45, 1.0},
     {-1.0, -0.25, 0.35, 0.7, 1.0}}};

/// @brief Knot vector of degree one whose elements have the given ends
KnotVector knots_at(const std::vector<double>& ends)
{
    std::vector<double> knots{ends.front()};

    knots.insert(knots.end(), ends.begin(), ends.end());
    knots.push_back(ends.back());

    return KnotVector(1, knots);
}

/// @brief Knot vectors of the first d directions of the tests
template<int d> std::array<KnotVector, d> test_knots()
{
    if constexpr (d == 2) {
        return {knots_at(test_ends[0]), knots_at(test_ends[1])};
    }
    else {
        return {knots_at(test_ends[0]), knots_at(test_ends[1]),
                knots_at(test_ends[2])};
    }
}

/// @brief Some grids of ranks
template<int d>
using Grids = std::vector<typename CartesianPartition<d>::MultiIndex>;

/// @brief Grids of ranks of the tests for a number of ranks: those that cut
///        one direction alone, and some that cut several where the number
///        allows it, so that the rows run along every direction. None has
///        more ranks than elements in a direction
template<int d> Grids<d> grids_of(int size)
{
    Grids<d> grids;

    // Loop over the directions l that all the ranks cut. One rank cuts none
    for (int l = 0; l < (size == 1 ? 1 : d); ++l) {
        typename CartesianPartition<d>::MultiIndex grid;

        grid.fill(1);
        grid[l] = size;

        if (size < static_cast<int>(test_ends[l].size())) {
            grids.push_back(grid);
        }
    }

    if constexpr (d == 2) {
        if (size == 4) {
            grids.push_back({2, 2});
        }
        else if (size == 8) {
            grids.push_back({4, 2});
            grids.push_back({2, 4});
        }
    }
    else {
        if (size == 4) {
            grids.push_back({2, 2, 1});
            grids.push_back({1, 2, 2});
        }
        else if (size == 8) {
            grids.push_back({2, 2, 2});
            grids.push_back({4, 2, 1});
        }
    }

    return grids;
}

/// @brief A closed boundary as its vertices and its facets
template<int d> struct Body
{
    Eigen::MatrixXd vertices;
    std::vector<typename FacetedBoundary<d>::Facet> facets;
};

/// @brief Boundary of the domain that a body fills, whose facets point out
///        of it
template<int d> FacetedBoundary<d> inside(const Body<d>& body)
{
    return FacetedBoundary<d>(body.vertices, body.facets);
}

/// @brief Boundary of the domain around a body: its facets run the other
///        way, and point into it
template<int d> FacetedBoundary<d> around(Body<d> body)
{
    for (typename FacetedBoundary<d>::Facet& facet : body.facets) {
        std::swap(facet[0], facet[1]);
    }

    return FacetedBoundary<d>(body.vertices, body.facets);
}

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

/// @brief A polygon given by its corners, counterclockwise
Body<2> polygon(const std::vector<std::array<double, 2>>& corners)
{
    const std::int32_t num_corners = static_cast<std::int32_t>(corners.size());
    Body<2> body{Eigen::MatrixXd(2, num_corners), {}};

    for (std::int32_t v = 0; v < num_corners; ++v) {
        body.vertices(0, v) = corners[static_cast<std::size_t>(v)][0];
        body.vertices(1, v) = corners[static_cast<std::size_t>(v)][1];
        body.facets.push_back({v, (v + 1) % num_corners});
    }

    return body;
}

/// @brief Corners of a star of some points, counterclockwise: they lie in
///        turn at an outer and at an inner distance from its centre. With
///        equal distances it is a regular polygon of twice as many sides
std::vector<std::array<double, 2>> star(int num_points,
                                        double outer,
                                        double inner,
                                        const std::array<double, 2>& centre,
                                        double turn)
{
    std::vector<std::array<double, 2>> corners;

    for (int v = 0; v < 2 * num_points; ++v) {
        const double distance = v % 2 == 0 ? outer : inner;
        const double angle = turn + std::numbers::pi * v / num_points;

        corners.push_back({centre[0] + distance * std::cos(angle),
                           centre[1] + distance * std::sin(angle)});
    }

    return corners;
}

/// @brief The prism of a polygon along a direction, between two of its
///        coordinates. The corners of the polygon are given counterclockwise
///        in the two directions that follow that one in turn
Body<3> prism(const std::vector<std::array<double, 2>>& corners,
              int axis,
              double from,
              double to)
{
    const std::int32_t num_corners = static_cast<std::int32_t>(corners.size());
    Body<3> body{Eigen::MatrixXd(3, 2 * num_corners), {}};

    // Loop over the corners v of the polygon: one vertex at each end of
    // the prism, and the two triangles of the side to the next corner
    for (std::int32_t v = 0; v < num_corners; ++v) {
        const std::int32_t next = (v + 1) % num_corners;

        // Loop over the two ends of the prism
        for (std::int32_t top = 0; top < 2; ++top) {
            const std::int32_t vertex = v + top * num_corners;

            body.vertices(axis, vertex) = top == 0 ? from : to;
            body.vertices((axis + 1) % 3, vertex) =
                corners[static_cast<std::size_t>(v)][0];
            body.vertices((axis + 2) % 3, vertex) =
                corners[static_cast<std::size_t>(v)][1];
        }

        body.facets.push_back({v, next, next + num_corners});
        body.facets.push_back({v, next + num_corners, v + num_corners});

        // The triangles of the two ends, which share the first corner: the
        // lower one runs the other way
        if (v >= 1 && next != 0) {
            body.facets.push_back({0, next, v});
            body.facets.push_back(
                {num_corners, v + num_corners, next + num_corners});
        }
    }

    return body;
}

/// @brief A triangle or a tetrahedron so large that, on the grid of the
///        tests, it is the half of the plane or of space where a point x
///        has normal . x <= offset: one of its facets lies on that line or
///        plane, and the others far from the grid
template<int d>
Body<d> below(const std::array<double, d>& normal, double offset)
{
    using Point = Eigen::Vector<double, d>;

    const Eigen::Map<const Point> n(normal.data());
    const Point unit = n.normalized();

    // A point of the line or the plane, and the vertex on the side of the
    // body, far from it
    const Point on_plane = offset / n.squaredNorm() * n;
    Body<d> body{Eigen::MatrixXd(d, d + 1), {}};

    body.vertices.col(d) = on_plane - 60.0 * unit;

    if constexpr (d == 2) {
        const Point along(-unit[1], unit[0]);

        body.vertices.col(0) = on_plane - 80.0 * along;
        body.vertices.col(1) = on_plane + 80.0 * along;
        body.facets = {{0, 1}, {1, 2}, {2, 0}};
    }
    else {
        // Two directions of the plane: across the normal and the direction
        // in which it is smallest, and across both
        Eigen::Index least = 0;

        unit.cwiseAbs().minCoeff(&least);

        Point first = Point::Unit(least) - unit[least] * unit;

        first.normalize();

        const Point second(unit[1] * first[2] - unit[2] * first[1],
                           unit[2] * first[0] - unit[0] * first[2],
                           unit[0] * first[1] - unit[1] * first[0]);

        body.vertices.col(0) = on_plane + 90.0 * first;
        body.vertices.col(1) = on_plane - 45.0 * first + 80.0 * second;
        body.vertices.col(2) = on_plane - 45.0 * first - 80.0 * second;
        body.facets = {{0, 1, 2}, {0, 3, 1}, {1, 3, 2}, {2, 3, 0}};
    }

    // The facets run one way all of them: the way that points out of the
    // body
    if (!inside(body).bounded()) {
        for (typename FacetedBoundary<d>::Facet& facet : body.facets) {
            std::swap(facet[0], facet[1]);
        }
    }

    return body;
}

/// @brief An octahedron whose six corners lie at a distance from its centre,
///        along three directions that are none of the grid
Body<3> octahedron(double distance, const Eigen::Vector3d& centre)
{
    // Three directions across one another, turned about every direction
    // of the grid
    Eigen::Matrix3d about_0;
    Eigen::Matrix3d about_1;
    Eigen::Matrix3d about_2;

    about_0 << 1.0, 0.0, 0.0, 0.0, std::cos(0.4), -std::sin(0.4), 0.0,
        std::sin(0.4), std::cos(0.4);
    about_1 << std::cos(0.7), 0.0, std::sin(0.7), 0.0, 1.0, 0.0, -std::sin(0.7),
        0.0, std::cos(0.7);
    about_2 << std::cos(0.2), -std::sin(0.2), 0.0, std::sin(0.2), std::cos(0.2),
        0.0, 0.0, 0.0, 1.0;

    const Eigen::Matrix3d directions = about_2 * about_1 * about_0;
    Body<3> body{Eigen::MatrixXd(3, 6), {}};

    // Loop over the three directions l: a corner on each side of the centre
    for (int l = 0; l < 3; ++l) {
        body.vertices.col(2 * l) = centre + distance * directions.col(l);
        body.vertices.col(2 * l + 1) = centre - distance * directions.col(l);
    }

    // Loop over the eight faces, each with a corner of each direction: the
    // bits of its number are the sides s_0, s_1 and s_2 of the centre on
    // which those corners lie
    for (std::int32_t face = 0; face < 8; ++face) {
        const std::int32_t s_0 = face % 2;
        const std::int32_t s_1 = face / 2 % 2;
        const std::int32_t s_2 = face / 4;

        // The order of the corners that points out of the body turns with
        // every corner taken on the other side
        if ((s_0 + s_1 + s_2) % 2 == 0) {
            body.facets.push_back({s_0, 2 + s_1, 4 + s_2});
        }
        else {
            body.facets.push_back({s_0, 4 + s_2, 2 + s_1});
        }
    }

    return body;
}

/// @brief Index in each direction of an element of the calling rank, from
///        its number among them, which follow the order of their global
///        indices: the box of the rank with direction 0 fastest
template<int d>
std::array<int, d> owned_element(const CartesianPartition<d>& elements,
                                 std::int32_t e)
{
    const auto [begin, end] = elements.owned_box();
    std::array<int, d> element;
    std::int32_t rest = e;

    for (int l = 0; l < d; ++l) {
        const int width = end[l] - begin[l];

        element[l] = begin[l] + rest % width;
        rest /= width;
    }

    return element;
}

/// @brief The two ends of an element of the tests in each direction
template<int d>
std::array<std::array<double, 2>, d> ends_of(const std::array<int, d>& element)
{
    std::array<std::array<double, 2>, d> ends;

    for (int l = 0; l < d; ++l) {
        const std::size_t e_l = static_cast<std::size_t>(element[l]);

        ends[l] = {test_ends[l][e_l], test_ends[l][e_l + 1]};
    }

    return ends;
}

/// @brief Part of the length of an element, between two ends, that lies in
///        a range
double overlap(const std::array<double, 2>& ends, double from, double to)
{
    return std::max(0.0, std::min(ends[1], to) - std::max(ends[0], from))
           / (ends[1] - ends[0]);
}

/// @brief Part of the area of a rectangle, given by its two ends in each
///        direction, that lies in a convex polygon whose corners run
///        counterclockwise: the rectangle is cut by each side of the
///        polygon in turn, and what is left is measured by its corners
double part_in_polygon(const std::array<std::array<double, 2>, 2>& ends,
                       const std::vector<std::array<double, 2>>& corners)
{
    std::vector<std::array<double, 2>> left{{ends[0][0], ends[1][0]},
                                            {ends[0][1], ends[1][0]},
                                            {ends[0][1], ends[1][1]},
                                            {ends[0][0], ends[1][1]}};

    // Loop over the sides s of the polygon, each from a corner to the next
    for (std::size_t s = 0; s < corners.size(); ++s) {
        const std::array<double, 2>& a = corners[s];
        const std::array<double, 2>& b = corners[(s + 1) % corners.size()];
        const std::vector<std::array<double, 2>> whole = left;

        left.clear();

        // Loop over the corners v of what is left, each with the edge to
        // the next one: what lies to the left of the side is kept
        for (std::size_t v = 0; v < whole.size(); ++v) {
            const std::array<double, 2>& from = whole[v];
            const std::array<double, 2>& to = whole[(v + 1) % whole.size()];
            const double from_side = (b[0] - a[0]) * (from[1] - a[1])
                                     - (b[1] - a[1]) * (from[0] - a[0]);
            const double to_side =
                (b[0] - a[0]) * (to[1] - a[1]) - (b[1] - a[1]) * (to[0] - a[0]);

            if (from_side >= 0.0) {
                left.push_back(from);
            }

            if ((from_side >= 0.0) != (to_side >= 0.0)) {
                const double t = from_side / (from_side - to_side);

                left.push_back({from[0] + t * (to[0] - from[0]),
                                from[1] + t * (to[1] - from[1])});
            }
        }
    }

    double twice_area = 0.0;

    for (std::size_t v = 0; v < left.size(); ++v) {
        const std::array<double, 2>& from = left[v];
        const std::array<double, 2>& to = left[(v + 1) % left.size()];

        twice_area += from[0] * to[1] - from[1] * to[0];
    }

    return 0.5 * twice_area
           / ((ends[0][1] - ends[0][0]) * (ends[1][1] - ends[1][0]));
}

/// @brief Part of the measure of a box, given by its two ends in each
///        direction, where a point x has normal . x <= offset, in closed
///        form. With the coordinates of the box scaled to [0, 1] and turned
///        so that the normal has no negative component, a_l, the part is
///        that of the unit box where a . u <= s, which is the sum, over the
///        sets S of directions, of (-1)^|S| max(s - sum_{l in S} a_l, 0)^d
///        over d! a_0 ... a_{d-1}
///
/// @pre No component of the normal is zero
template<int d>
double part_below(const std::array<std::array<double, 2>, d>& ends,
                  const std::array<double, d>& normal,
                  double offset)
{
    std::array<double, d> a;
    double s = offset;
    double divisor = 1.0;
    double all = 0.0;

    for (int l = 0; l < d; ++l) {
        // The end of the box where normal . x is least
        s -= normal[l] * (normal[l] > 0.0 ? ends[l][0] : ends[l][1]);
        a[l] = std::abs(normal[l]) * (ends[l][1] - ends[l][0]);
        divisor *= (l + 1) * a[l];
        all += a[l];
    }

    // The whole box, or none of it
    if (s >= all) {
        return 1.0;
    }

    if (s <= 0.0) {
        return 0.0;
    }

    double sum = 0.0;

    // Loop over the sets S of directions, as the bits of a number
    for (unsigned set = 0; set < (1u << d); ++set) {
        double left = s;
        double sign = 1.0;

        // Loop over the directions l of the set
        for (int l = 0; l < d; ++l) {
            if ((set >> l) & 1u) {
                left -= a[l];
                sign = -sign;
            }
        }

        sum += sign * std::pow(std::max(left, 0.0), d);
    }

    return sum / divisor;
}

/// @brief Largest difference, over the elements of the calling rank,
///        between the fractions of a domain and those that a function gives
///        from the ends of an element, and whether every fraction that the
///        function gives as zero or one is exactly that
template<int d, typename Expected>
std::pair<double, bool> differences(const FacetedBoundary<d>& boundary,
                                    const CartesianPartition<d>& elements,
                                    const Expected& expected)
{
    const std::vector<double> fractions =
        volume_fractions<d>(boundary, test_knots<d>(), elements);
    double largest =
        static_cast<std::int32_t>(fractions.size()) == elements.num_owned()
            ? 0.0
            : 1.0;
    bool exact = true;

    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        const double fraction = fractions[static_cast<std::size_t>(e)];
        const double reference =
            expected(ends_of<d>(owned_element<d>(elements, e)));

        largest = std::max(largest, std::abs(fraction - reference));

        if (reference == 0.0 || reference == 1.0) {
            exact = exact && fraction == reference;
        }
    }

    return {largest, exact};
}

/// @brief Measure of a domain on the grid of the tests: the sum, over the
///        elements of every rank, of their fractions by their measures
template<int d>
double measure_of(const FacetedBoundary<d>& boundary,
                  const CartesianPartition<d>& elements)
{
    const std::vector<double> fractions =
        volume_fractions<d>(boundary, test_knots<d>(), elements);
    double measure = 0.0;

    // Loop over the elements e of the calling rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        const std::array<std::array<double, 2>, d> ends =
            ends_of<d>(owned_element<d>(elements, e));
        double of_element = fractions[static_cast<std::size_t>(e)];

        // Loop over the directions l
        for (int l = 0; l < d; ++l) {
            of_element *= ends[l][1] - ends[l][0];
        }

        measure += of_element;
    }

    MPI_Allreduce(MPI_IN_PLACE, &measure, 1, MPI_DOUBLE, MPI_SUM,
                  MPI_COMM_WORLD);

    return measure;
}

} // namespace

TEST_CASE("The fraction of an element in a box is the product of the parts "
          "of its lengths in the box, and is exactly zero or one where the "
          "box leaves it out or holds it whole",
          "[volume_fractions]")
{
    const Grids<2> grids_2d = grids_of<2>(num_ranks());
    const Grids<3> grids_3d = grids_of<3>(num_ranks());

    if (grids_2d.empty() || grids_3d.empty()) {
        SKIP("Written for 1 to 6 and for 8 ranks");
    }

    SECTION("In the plane")
    {
        // A rectangle with two sides and a half on the ends of elements,
        // and the rest inside them
        const std::array<double, 4> sides{-0.6, 0.5, -0.35, 0.45};
        const Body<2> body = polygon({{sides[0], sides[2]},
                                      {sides[1], sides[2]},
                                      {sides[1], sides[3]},
                                      {sides[0], sides[3]}});
        const auto part =
            [&sides](const std::array<std::array<double, 2>, 2>& ends) {
                return overlap(ends[0], sides[0], sides[1])
                       * overlap(ends[1], sides[2], sides[3]);
            };
        const auto rest =
            [&part](const std::array<std::array<double, 2>, 2>& ends) {
                return 1.0 - part(ends);
            };

        // Loop over the grids of ranks
        for (const CartesianPartition<2>::MultiIndex& grid : grids_2d) {
            const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5}, grid);
            const std::pair<double, bool> in_body =
                differences<2>(inside(body), elements, part);
            const std::pair<double, bool> around_body =
                differences<2>(around(body), elements, rest);

            CAPTURE(grid[0], grid[1], in_body.first, around_body.first);
            REQUIRE(on_every_rank(in_body.first <= tolerance));
            REQUIRE(on_every_rank(in_body.second));
            REQUIRE(on_every_rank(around_body.first <= tolerance));
            REQUIRE(on_every_rank(around_body.second));
        }
    }

    SECTION("In space")
    {
        // The prism of that rectangle along direction 2, from an end of an
        // element to the inside of another
        const std::array<double, 6> sides{-0.6, 0.5, -0.35, 0.45, -0.25, 0.5};
        const Body<3> body = prism({{sides[0], sides[2]},
                                    {sides[1], sides[2]},
                                    {sides[1], sides[3]},
                                    {sides[0], sides[3]}},
                                   2, sides[4], sides[5]);
        const auto part =
            [&sides](const std::array<std::array<double, 2>, 3>& ends) {
                return overlap(ends[0], sides[0], sides[1])
                       * overlap(ends[1], sides[2], sides[3])
                       * overlap(ends[2], sides[4], sides[5]);
            };
        const auto rest =
            [&part](const std::array<std::array<double, 2>, 3>& ends) {
                return 1.0 - part(ends);
            };

        // Loop over the grids of ranks
        for (const CartesianPartition<3>::MultiIndex& grid : grids_3d) {
            const CartesianPartition<3> elements(MPI_COMM_WORLD, {6, 5, 4},
                                                 grid);
            const std::pair<double, bool> in_body =
                differences<3>(inside(body), elements, part);
            const std::pair<double, bool> around_body =
                differences<3>(around(body), elements, rest);

            CAPTURE(grid[0], grid[1], grid[2], in_body.first,
                    around_body.first);
            REQUIRE(on_every_rank(in_body.first <= tolerance));
            REQUIRE(on_every_rank(in_body.second));
            REQUIRE(on_every_rank(around_body.first <= tolerance));
            REQUIRE(on_every_rank(around_body.second));
        }
    }
}

TEST_CASE("The fraction of an element in a convex polygon is the area of the "
          "element cut by the sides of the polygon, and in its prism along a "
          "direction, that by the part of its length in the prism",
          "[volume_fractions]")
{
    const Grids<2> grids_2d = grids_of<2>(num_ranks());
    const Grids<3> grids_3d = grids_of<3>(num_ranks());

    if (grids_2d.empty() || grids_3d.empty()) {
        SKIP("Written for 1 to 6 and for 8 ranks");
    }

    // A polygon of seven sides, none along the grid, with a corner on a
    // corner of an element, and a triangle
    const std::array<std::vector<std::array<double, 2>>, 2> polygons{
        {{{-0.6, -0.5},
          {0.1, -0.78},
          {0.62, -0.31},
          {0.71, 0.22},
          {0.33, 0.68},
          {-0.27, 0.74},
          {-0.77, 0.12}},
         {{-0.83, -0.41}, {0.77, -0.09}, {-0.12, 0.86}}}};

    SECTION("In the plane")
    {
        // Loop over the polygons
        for (const std::vector<std::array<double, 2>>& corners : polygons) {
            const Body<2> body = polygon(corners);
            const auto part =
                [&corners](const std::array<std::array<double, 2>, 2>& ends) {
                    return part_in_polygon(ends, corners);
                };
            const auto rest =
                [&part](const std::array<std::array<double, 2>, 2>& ends) {
                    return 1.0 - part(ends);
                };

            // Loop over the grids of ranks
            for (const CartesianPartition<2>::MultiIndex& grid : grids_2d) {
                const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5},
                                                     grid);
                const double in_body =
                    differences<2>(inside(body), elements, part).first;
                const double around_body =
                    differences<2>(around(body), elements, rest).first;

                CAPTURE(corners.size(), grid[0], grid[1], in_body, around_body);
                REQUIRE(on_every_rank(in_body <= tolerance));
                REQUIRE(on_every_rank(around_body <= tolerance));
            }
        }
    }

    SECTION("In space")
    {
        // The prism along each direction: the polygon then lies in the two
        // directions that follow it in turn, and the ends of the prism
        // inside elements
        const int axis = GENERATE(0, 1, 2);
        const std::vector<std::array<double, 2>>& corners = polygons[0];
        const Body<3> body = prism(corners, axis, -0.42, 0.61);
        const auto part =
            [&corners, axis](const std::array<std::array<double, 2>, 3>& ends) {
                return part_in_polygon(
                           {ends[static_cast<std::size_t>(axis + 1) % 3],
                            ends[static_cast<std::size_t>(axis + 2) % 3]},
                           corners)
                       * overlap(ends[static_cast<std::size_t>(axis)], -0.42,
                                 0.61);
            };
        const auto rest =
            [&part](const std::array<std::array<double, 2>, 3>& ends) {
                return 1.0 - part(ends);
            };

        // Loop over the grids of ranks
        for (const CartesianPartition<3>::MultiIndex& grid : grids_3d) {
            const CartesianPartition<3> elements(MPI_COMM_WORLD, {6, 5, 4},
                                                 grid);
            const double in_body =
                differences<3>(inside(body), elements, part).first;
            const double around_body =
                differences<3>(around(body), elements, rest).first;

            CAPTURE(axis, grid[0], grid[1], grid[2], in_body, around_body);
            REQUIRE(on_every_rank(in_body <= tolerance));
            REQUIRE(on_every_rank(around_body <= tolerance));
        }
    }
}

TEST_CASE("The fraction of an element in a half of the plane or of space is "
          "the closed form of a box cut by a plane, for a body that sticks "
          "out of every end of the grid",
          "[volume_fractions]")
{
    const Grids<2> grids_2d = grids_of<2>(num_ranks());
    const Grids<3> grids_3d = grids_of<3>(num_ranks());

    if (grids_2d.empty() || grids_3d.empty()) {
        SKIP("Written for 1 to 6 and for 8 ranks");
    }

    SECTION("In the plane")
    {
        // Normals towards each quarter of the plane, and lines through
        // the grid
        const std::array<std::array<double, 3>, 4> halves{{{0.8, 0.6, 0.1},
                                                           {-0.5, 0.9, -0.2},
                                                           {0.3, -1.0, 0.25},
                                                           {-0.7, -0.4, 0.3}}};

        // Loop over the halves of the plane
        for (const std::array<double, 3>& half : halves) {
            const std::array<double, 2> normal{half[0], half[1]};
            const Body<2> body = below<2>(normal, half[2]);
            const auto part =
                [&normal,
                 &half](const std::array<std::array<double, 2>, 2>& ends) {
                    return part_below<2>(ends, normal, half[2]);
                };
            const auto rest =
                [&part](const std::array<std::array<double, 2>, 2>& ends) {
                    return 1.0 - part(ends);
                };

            // Loop over the grids of ranks
            for (const CartesianPartition<2>::MultiIndex& grid : grids_2d) {
                const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5},
                                                     grid);
                const std::pair<double, bool> in_body =
                    differences<2>(inside(body), elements, part);
                const std::pair<double, bool> around_body =
                    differences<2>(around(body), elements, rest);

                CAPTURE(half[0], half[1], grid[0], grid[1], in_body.first,
                        around_body.first);
                REQUIRE(on_every_rank(in_body.first <= tolerance));
                REQUIRE(on_every_rank(in_body.second));
                REQUIRE(on_every_rank(around_body.first <= tolerance));
                REQUIRE(on_every_rank(around_body.second));
            }
        }
    }

    SECTION("In space")
    {
        // Normals towards several eighths of space, and planes through
        // the grid
        const std::array<std::array<double, 4>, 4> halves{
            {{0.8, 0.6, 0.5, 0.1},
             {-0.5, 0.9, 0.4, -0.2},
             {0.3, -1.0, -0.6, 0.25},
             {-0.7, -0.4, 0.9, 0.3}}};

        // Loop over the halves of space
        for (const std::array<double, 4>& half : halves) {
            const std::array<double, 3> normal{half[0], half[1], half[2]};
            const Body<3> body = below<3>(normal, half[3]);
            const auto part =
                [&normal,
                 &half](const std::array<std::array<double, 2>, 3>& ends) {
                    return part_below<3>(ends, normal, half[3]);
                };
            const auto rest =
                [&part](const std::array<std::array<double, 2>, 3>& ends) {
                    return 1.0 - part(ends);
                };

            // Loop over the grids of ranks
            for (const CartesianPartition<3>::MultiIndex& grid : grids_3d) {
                const CartesianPartition<3> elements(MPI_COMM_WORLD, {6, 5, 4},
                                                     grid);
                const std::pair<double, bool> in_body =
                    differences<3>(inside(body), elements, part);
                const std::pair<double, bool> around_body =
                    differences<3>(around(body), elements, rest);

                CAPTURE(half[0], half[1], half[2], grid[0], grid[1], grid[2],
                        in_body.first, around_body.first);
                REQUIRE(on_every_rank(in_body.first <= tolerance));
                REQUIRE(on_every_rank(in_body.second));
                REQUIRE(on_every_rank(around_body.first <= tolerance));
                REQUIRE(on_every_rank(around_body.second));
            }
        }
    }
}

TEST_CASE("The fractions of a domain by the measures of the elements add up "
          "to its measure, for bodies that are not convex, are several or "
          "have a hole",
          "[volume_fractions]")
{
    const Grids<2> grids_2d = grids_of<2>(num_ranks());
    const Grids<3> grids_3d = grids_of<3>(num_ranks());

    if (grids_2d.empty() || grids_3d.empty()) {
        SKIP("Written for 1 to 6 and for 8 ranks");
    }

    const double whole_2d = 4.0;
    const double whole_3d = 8.0;

    // A star of five points, a smaller one inside it, and a triangle away
    // from both
    const std::vector<std::array<double, 2>> large =
        star(5, 0.62, 0.27, {-0.18, 0.09}, 0.3);
    const std::vector<std::array<double, 2>> small =
        star(5, 0.2, 0.09, {-0.2, 0.1}, 1.1);
    const std::vector<std::array<double, 2>> triangle{
        {0.55, -0.9}, {0.95, -0.7}, {0.6, -0.45}};

    // Area of a star of n points: 2 n triangles from its centre, each of
    // half the product of the two distances by sin(pi / n)
    const double area_large =
        5.0 * 0.62 * 0.27 * std::sin(std::numbers::pi / 5.0);
    const double area_small =
        5.0 * 0.2 * 0.09 * std::sin(std::numbers::pi / 5.0);
    const double area_triangle = 0.5 * (0.4 * 0.45 - 0.2 * 0.05);

    SECTION("In the plane")
    {
        // The larger star with the smaller one as a hole, and the triangle:
        // the facets of the hole point into it
        Body<2> hole = polygon(small);

        for (FacetedBoundary<2>::Facet& facet : hole.facets) {
            std::swap(facet[0], facet[1]);
        }

        const Body<2> bodies =
            joined(joined(polygon(large), hole), polygon(triangle));
        const double area = area_large - area_small + area_triangle;

        // Loop over the grids of ranks
        for (const CartesianPartition<2>::MultiIndex& grid : grids_2d) {
            const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5}, grid);
            const double in_bodies = measure_of<2>(inside(bodies), elements);
            const double around_bodies =
                measure_of<2>(around(bodies), elements);

            CAPTURE(grid[0], grid[1], in_bodies, around_bodies, area);
            REQUIRE(std::abs(in_bodies - area) <= tolerance);
            REQUIRE(std::abs(around_bodies - (whole_2d - area)) <= tolerance);
        }
    }

    SECTION("In space")
    {
        // The prism of the larger star along direction 1 with that of the
        // smaller one as a hole through it, and an octahedron away from it
        Body<3> hole = prism(small, 1, -0.31, 0.44);

        for (FacetedBoundary<3>::Facet& facet : hole.facets) {
            std::swap(facet[0], facet[1]);
        }

        const Body<3> bodies =
            joined(joined(prism(large, 1, -0.31, 0.44), hole),
                   octahedron(0.23, {0.68, 0.7, -0.66}));
        const double volume =
            (area_large - area_small) * 0.75 + 4.0 / 3.0 * 0.23 * 0.23 * 0.23;

        // Loop over the grids of ranks
        for (const CartesianPartition<3>::MultiIndex& grid : grids_3d) {
            const CartesianPartition<3> elements(MPI_COMM_WORLD, {6, 5, 4},
                                                 grid);
            const double in_bodies = measure_of<3>(inside(bodies), elements);
            const double around_bodies =
                measure_of<3>(around(bodies), elements);

            CAPTURE(grid[0], grid[1], grid[2], in_bodies, around_bodies,
                    volume);
            REQUIRE(std::abs(in_bodies - volume) <= tolerance);
            REQUIRE(std::abs(around_bodies - (whole_3d - volume)) <= tolerance);
        }
    }
}

TEST_CASE("Each rank finds for its elements the fractions that one rank "
          "finds for the whole grid, whatever direction the rows run along",
          "[volume_fractions]")
{
    const Grids<2> grids_2d = grids_of<2>(num_ranks());
    const Grids<3> grids_3d = grids_of<3>(num_ranks());

    if (grids_2d.empty() || grids_3d.empty()) {
        SKIP("Written for 1 to 6 and for 8 ranks");
    }

    SECTION("In the plane")
    {
        const FacetedBoundary<2> boundary =
            around(polygon(star(5, 0.62, 0.27, {-0.18, 0.09}, 0.3)));

        // The whole grid on this rank alone, in the order of its elements
        // with direction 0 fastest
        const CartesianPartition<2> whole(MPI_COMM_SELF, {6, 5}, {1, 1});
        const std::vector<double> of_whole =
            volume_fractions<2>(boundary, test_knots<2>(), whole);

        // Loop over the grids of ranks
        for (const CartesianPartition<2>::MultiIndex& grid : grids_2d) {
            const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5}, grid);
            const std::vector<double> fractions =
                volume_fractions<2>(boundary, test_knots<2>(), elements);
            double largest = 0.0;
            bool cut = false;

            // Loop over the elements e of the calling rank
            for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
                const std::array<int, 2> element =
                    owned_element<2>(elements, e);
                const double fraction = fractions[static_cast<std::size_t>(e)];
                const double expected = of_whole[static_cast<std::size_t>(
                    element[0] + 6 * element[1])];

                largest = std::max(largest, std::abs(fraction - expected));
                cut = cut || (fraction > 0.0 && fraction < 1.0);
            }

            int some_cut = cut ? 1 : 0;

            MPI_Allreduce(MPI_IN_PLACE, &some_cut, 1, MPI_INT, MPI_LOR,
                          MPI_COMM_WORLD);

            CAPTURE(grid[0], grid[1], largest);
            REQUIRE(some_cut == 1);
            REQUIRE(on_every_rank(largest <= tolerance));
        }
    }

    SECTION("In space")
    {
        const FacetedBoundary<3> boundary =
            around(octahedron(0.71, {0.04, -0.07, 0.03}));
        const CartesianPartition<3> whole(MPI_COMM_SELF, {6, 5, 4}, {1, 1, 1});
        const std::vector<double> of_whole =
            volume_fractions<3>(boundary, test_knots<3>(), whole);

        // Loop over the grids of ranks
        for (const CartesianPartition<3>::MultiIndex& grid : grids_3d) {
            const CartesianPartition<3> elements(MPI_COMM_WORLD, {6, 5, 4},
                                                 grid);
            const std::vector<double> fractions =
                volume_fractions<3>(boundary, test_knots<3>(), elements);
            double largest = 0.0;
            bool cut = false;

            // Loop over the elements e of the calling rank
            for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
                const std::array<int, 3> element =
                    owned_element<3>(elements, e);
                const double fraction = fractions[static_cast<std::size_t>(e)];
                const double expected = of_whole[static_cast<std::size_t>(
                    element[0] + 6 * (element[1] + 5 * element[2]))];

                largest = std::max(largest, std::abs(fraction - expected));
                cut = cut || (fraction > 0.0 && fraction < 1.0);
            }

            int some_cut = cut ? 1 : 0;

            MPI_Allreduce(MPI_IN_PLACE, &some_cut, 1, MPI_INT, MPI_LOR,
                          MPI_COMM_WORLD);

            CAPTURE(grid[0], grid[1], grid[2], largest);
            REQUIRE(some_cut == 1);
            REQUIRE(on_every_rank(largest <= tolerance));
        }
    }
}

TEST_CASE("The fractions are refused for knot vectors with other elements "
          "than the partition",
          "[volume_fractions]")
{
    const int size = num_ranks();

    if (size > 5) {
        SKIP("Written for at most 5 ranks");
    }

    const FacetedBoundary<2> boundary =
        inside(polygon({{-0.5, -0.5}, {0.5, -0.5}, {0.0, 0.5}}));

    // The knot vectors and the partitions are the same on every rank, so
    // that all of them throw alike. One element more along direction 0,
    // and one fewer along direction 1
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {6, 5}, {size, 1});
    const CartesianPartition<2> longer(MPI_COMM_WORLD, {7, 5}, {size, 1});
    const CartesianPartition<2> shorter(MPI_COMM_WORLD, {6, 4}, {size, 1});

    REQUIRE_NOTHROW(volume_fractions<2>(boundary, test_knots<2>(), elements));
    REQUIRE_THROWS_AS(volume_fractions<2>(boundary, test_knots<2>(), longer),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(volume_fractions<2>(boundary, test_knots<2>(), shorter),
                      std::invalid_argument);
}

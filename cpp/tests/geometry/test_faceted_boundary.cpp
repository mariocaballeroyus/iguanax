/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/geometry/faceted_boundary.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

using iguanax::FacetedBoundary;

namespace
{

/// @brief Facets of a boundary in the plane and of one in space
using Segments = std::vector<FacetedBoundary<2>::Facet>;
using Triangles = std::vector<FacetedBoundary<3>::Facet>;

/// @brief Vertices of a square of side two, counterclockwise from its lower
///        left corner, moved along both directions
Eigen::MatrixXd square_vertices(double shift)
{
    Eigen::MatrixXd vertices(2, 4);

    vertices << 0.0, 2.0, 2.0, 0.0, 0.0, 0.0, 2.0, 2.0;
    vertices.array() += shift;

    return vertices;
}

/// @brief The sides of that square, counterclockwise: their normals point
///        out of it
Segments square_facets()
{
    return {{0, 1}, {1, 2}, {2, 3}, {3, 0}};
}

/// @brief Vertices of a tetrahedron: a corner and the three points at a
///        distance of one from it along the directions, moved along all
///        three
Eigen::MatrixXd tetrahedron_vertices(double shift)
{
    Eigen::MatrixXd vertices(3, 4);

    vertices << 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0;
    vertices.array() += shift;

    return vertices;
}

/// @brief The faces of that tetrahedron, with their normals out of it
Triangles tetrahedron_facets()
{
    return {{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
}

/// @brief The same facets, each run the other way: the first two vertices
///        of each exchanged
template<std::size_t n>
std::vector<std::array<std::int32_t, n>> reversed(
    std::vector<std::array<std::int32_t, n>> facets)
{
    for (std::array<std::int32_t, n>& facet : facets) {
        std::swap(facet[0], facet[1]);
    }

    return facets;
}

} // namespace

TEST_CASE("The corners of a facet are its vertices, in the order that gives "
          "its normal",
          "[faceted_boundary]")
{
    SECTION("In the plane")
    {
        const FacetedBoundary<2> boundary(square_vertices(0.5),
                                          square_facets());

        REQUIRE(boundary.num_facets() == 4);

        // The side from the lower right corner to the upper right one
        const Eigen::Matrix2d corners = boundary.corners_of(1);
        Eigen::Matrix2d expected;

        expected << 2.5, 2.5, 0.5, 2.5;

        REQUIRE(corners == expected);
    }

    SECTION("In space")
    {
        const FacetedBoundary<3> boundary(tetrahedron_vertices(-1.0),
                                          tetrahedron_facets());

        REQUIRE(boundary.num_facets() == 4);

        // The face across the first corner
        const Eigen::Matrix3d corners = boundary.corners_of(3);
        Eigen::Matrix3d expected;

        expected << 0.0, -1.0, -1.0, -1.0, 0.0, -1.0, -1.0, -1.0, 0.0;

        REQUIRE(corners == expected);
    }
}

TEST_CASE("A boundary whose normals point out of what it encloses bounds a "
          "domain, and one whose normals point into it bounds all the rest",
          "[faceted_boundary]")
{
    SECTION("In the plane")
    {
        // Far from the origin too, where the enclosed measure is a small
        // difference of large numbers
        for (const double shift : {0.0, -3.0, 1e6}) {
            const FacetedBoundary<2> inside(square_vertices(shift),
                                            square_facets());
            const FacetedBoundary<2> around(square_vertices(shift),
                                            reversed(square_facets()));

            CAPTURE(shift);
            REQUIRE(inside.bounded());
            REQUIRE_FALSE(around.bounded());
        }
    }

    SECTION("In space")
    {
        for (const double shift : {0.0, -3.0, 1e6}) {
            const FacetedBoundary<3> inside(tetrahedron_vertices(shift),
                                            tetrahedron_facets());
            const FacetedBoundary<3> around(tetrahedron_vertices(shift),
                                            reversed(tetrahedron_facets()));

            CAPTURE(shift);
            REQUIRE(inside.bounded());
            REQUIRE_FALSE(around.bounded());
        }
    }

    SECTION("With several parts")
    {
        // Two squares, a larger one from 0 to 2 and a smaller one from 0.5
        // to 1.5 inside it, and a vertex of no facet
        Eigen::MatrixXd vertices(2, 9);

        vertices << 0.0, 2.0, 2.0, 0.0, 0.5, 1.5, 1.5, 0.5, 7.0, 0.0, 0.0, 2.0,
            2.0, 0.5, 0.5, 1.5, 1.5, 7.0;

        const Segments outer = square_facets();
        const Segments inner{{4, 5}, {5, 6}, {6, 7}, {7, 4}};

        // The larger square with the smaller one as a hole: a bounded
        // domain, whose boundary points out of the larger and into the
        // smaller
        Segments with_hole = outer;
        const Segments hole = reversed(inner);

        with_hole.insert(with_hole.end(), hole.begin(), hole.end());

        // All but the larger square, and the smaller one too: the domain
        // around a body that has a cavity
        Segments around = reversed(outer);

        around.insert(around.end(), inner.begin(), inner.end());

        REQUIRE(FacetedBoundary<2>(vertices, with_hole).bounded());
        REQUIRE_FALSE(FacetedBoundary<2>(vertices, around).bounded());
    }
}

TEST_CASE("A boundary refuses vertices and facets that describe none, and a "
          "boundary that is not closed",
          "[faceted_boundary]")
{
    // The vertices and the facets are the same on every rank, so that all
    // of them throw alike
    SECTION("In the plane")
    {
        const Eigen::MatrixXd vertices = square_vertices(0.0);
        const Segments facets = square_facets();

        REQUIRE_NOTHROW(FacetedBoundary<2>(vertices, facets));

        // No facet
        REQUIRE_THROWS_AS(FacetedBoundary<2>(vertices, Segments{}),
                          std::invalid_argument);

        // Vertices of space, and a coordinate that is not a number
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(Eigen::MatrixXd::Zero(3, 4), facets),
            std::invalid_argument);

        Eigen::MatrixXd infinite = vertices;
        Eigen::MatrixXd not_a_number = vertices;

        infinite(1, 2) = std::numeric_limits<double>::infinity();
        not_a_number(0, 3) = std::numeric_limits<double>::quiet_NaN();

        REQUIRE_THROWS_AS(FacetedBoundary<2>(infinite, facets),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(FacetedBoundary<2>(not_a_number, facets),
                          std::invalid_argument);

        // A vertex that does not exist, below the first and past the last,
        // and a facet from a vertex to itself
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(vertices,
                               Segments{{0, 1}, {1, 2}, {2, 4}, {4, 0}}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(vertices,
                               Segments{{0, 1}, {1, 2}, {2, -1}, {-1, 0}}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(
                vertices, Segments{{0, 1}, {1, 2}, {2, 3}, {3, 0}, {2, 2}}),
            std::invalid_argument);

        // A side left out, and a side run the other way, which leaves two
        // vertices that start other than as many facets as they end
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(vertices, Segments{{0, 1}, {1, 2}, {2, 3}}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            FacetedBoundary<2>(vertices,
                               Segments{{0, 1}, {2, 1}, {2, 3}, {3, 0}}),
            std::invalid_argument);

        // Closed boundaries that no polygon is: a side run both ways, and
        // two loops through one vertex
        REQUIRE_NOTHROW(FacetedBoundary<2>(vertices, Segments{{0, 1}, {1, 0}}));
        REQUIRE_NOTHROW(FacetedBoundary<2>(
            vertices,
            Segments{{0, 1}, {1, 2}, {2, 0}, {0, 2}, {2, 3}, {3, 0}}));
    }

    SECTION("In space")
    {
        const Eigen::MatrixXd vertices = tetrahedron_vertices(0.0);
        const Triangles facets = tetrahedron_facets();

        REQUIRE_NOTHROW(FacetedBoundary<3>(vertices, facets));

        // No facet
        REQUIRE_THROWS_AS(FacetedBoundary<3>(vertices, Triangles{}),
                          std::invalid_argument);

        // Vertices of the plane, and a coordinate that is not a number
        REQUIRE_THROWS_AS(
            FacetedBoundary<3>(Eigen::MatrixXd::Zero(2, 4), facets),
            std::invalid_argument);

        Eigen::MatrixXd not_a_number = vertices;

        not_a_number(2, 0) = std::numeric_limits<double>::quiet_NaN();

        REQUIRE_THROWS_AS(FacetedBoundary<3>(not_a_number, facets),
                          std::invalid_argument);

        // A vertex that does not exist, and a facet with a vertex twice:
        // its first and second, its second and third, its third and first
        REQUIRE_THROWS_AS(
            FacetedBoundary<3>(
                vertices,
                Triangles{{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 4}}),
            std::invalid_argument);

        const Triangles repeated{{1, 1, 3}, {3, 1, 1}, {1, 3, 1}};

        for (const FacetedBoundary<3>::Facet& twice : repeated) {
            Triangles with_twice = facets;

            with_twice.push_back(twice);

            REQUIRE_THROWS_AS(FacetedBoundary<3>(vertices, with_twice),
                              std::invalid_argument);
        }

        // A face left out, and a face turned over, whose edges are then
        // run the same way by two faces
        REQUIRE_THROWS_AS(
            FacetedBoundary<3>(vertices,
                               Triangles{{0, 2, 1}, {0, 1, 3}, {0, 3, 2}}),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            FacetedBoundary<3>(
                vertices,
                Triangles{{0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 3, 2}}),
            std::invalid_argument);

        // A closed boundary that no body has: a face and the same face
        // turned over
        REQUIRE_NOTHROW(
            FacetedBoundary<3>(vertices, Triangles{{0, 1, 2}, {0, 2, 1}}));
    }
}

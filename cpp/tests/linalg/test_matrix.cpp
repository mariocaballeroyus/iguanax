/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>
#include <petscmat.h>

using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::FunctionPartition;
using iguanax::KnotVector;
using iguanax::Matrix;

namespace
{

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Stops every rank when a PETSc call fails
void check(PetscErrorCode code)
{
    PetscCallAbort(MPI_COMM_WORLD, code);
}

/// @brief Indices as PETSc takes them, which may be narrower
template<typename Index>
std::vector<PetscInt> to_petsc(std::span<const Index> indices)
{
    std::vector<PetscInt> converted(indices.size());

    for (std::size_t n = 0; n < indices.size(); ++n) {
        check(PetscIntCast(indices[n], &converted[n]));
    }

    return converted;
}

/// @brief Knot vectors of one of three spaces on the same 5 x 3 elements of
///        different lengths, of degree 1 in direction 1. In direction 0:
///        degree 2 with a double knot (space 0); degree 3 with the same
///        knots, as a velocity component next to the pressure space 0
///        (space 1); degree 2 with other repeated knots, so that the ranks
///        cut its functions elsewhere (space 2)
std::array<KnotVector, 2> space(int which)
{
    const int degree_0 = (which == 1) ? 3 : 2;

    std::vector<double> knots_0(degree_0 + 1, 0.0);

    if (which == 2) {
        knots_0.insert(knots_0.end(), {1.0, 1.0, 1.5, 3.0, 3.0, 4.0});
    }
    else {
        knots_0.insert(knots_0.end(), {1.0, 1.5, 3.0, 3.0, 4.0});
    }

    knots_0.insert(knots_0.end(), degree_0 + 1, 5.0);

    return {KnotVector(degree_0, knots_0),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
}

/// @brief A grid of ranks on 5 x 3 elements for 1 to 4 ranks
const std::vector<CartesianPartition<2>::MultiIndex> grids{
    {1, 1}, {2, 1}, {3, 1}, {2, 2}};

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Whether the matrix of two spaces on the same elements has a nonzero
///        in every pair of functions that share an element, and in no other:
///        one is added in every pair that an element couples, through the
///        lists of the degree-of-freedom maps. A pair without a nonzero
///        aborts, and a nonzero without a pair stays at zero
template<int d>
bool pattern_is_exact(const std::array<KnotVector, d>& row_knots,
                      const std::array<KnotVector, d>& column_knots,
                      const CartesianPartition<d>& elements)
{
    const Matrix matrix(FunctionPartition<d>(row_knots, elements),
                        FunctionPartition<d>(column_knots, elements));
    const DofMap<d> row_map(row_knots, elements);
    const DofMap<d> column_map(column_knots, elements);

    // No nonzero is allocated beyond those the matrix has
    MatInfo info;
    check(MatGetInfo(matrix.mat(), MAT_GLOBAL_SUM, &info));

    bool exact = info.nz_allocated == info.nz_used;

    std::vector<PetscScalar> ones;

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        const std::vector<PetscInt> rows = to_petsc(row_map.dofs_on(e));
        const std::vector<PetscInt> columns = to_petsc(column_map.dofs_on(e));

        ones.assign(rows.size() * columns.size(), 1.0);

        check(MatSetValuesLocal(matrix.mat(), std::ssize(rows), rows.data(),
                                std::ssize(columns), columns.data(),
                                ones.data(), ADD_VALUES));
    }

    check(MatAssemblyBegin(matrix.mat(), MAT_FINAL_ASSEMBLY));
    check(MatAssemblyEnd(matrix.mat(), MAT_FINAL_ASSEMBLY));

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        PetscInt num_columns = 0;
        const PetscScalar* values = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_columns, nullptr, &values));

        // Loop over the nonzeros c of the row
        for (PetscInt c = 0; c < num_columns; ++c) {
            exact = exact && values[c] >= 1.0;
        }

        check(MatRestoreRow(matrix.mat(), row, &num_columns, nullptr, &values));
    }

    return on_every_rank(exact);
}

} // namespace

TEST_CASE("A row has a nonzero for every function that shares an element "
          "with its own, and no other",
          "[matrix]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degrees 3 and 2 on the same 8 elements, the second with a double
        // knot
        const KnotVector cubic(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
        const KnotVector quadratic(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0,
                                       5.0, 6.0, 7.0, 8.0, 8.0, 8.0});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(pattern_is_exact<1>({cubic}, {cubic}, elements));
        REQUIRE(pattern_is_exact<1>({cubic}, {quadratic}, elements));
    }

    SECTION("In two directions")
    {
        if (size > 4) {
            SKIP("Written for 1 to 4 ranks");
        }

        // A space with itself, a velocity component with the pressure, and
        // two spaces of different continuity, whose functions the ranks cut
        // at different places
        const auto [row_space, column_space] =
            GENERATE(std::pair<int, int>{0, 0}, std::pair<int, int>{1, 0},
                     std::pair<int, int>{1, 2});
        CAPTURE(row_space, column_space);

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids[size - 1]);

        REQUIRE(pattern_is_exact<2>(space(row_space), space(column_space),
                                    elements));
    }

    SECTION("In three directions")
    {
        if (size > 4) {
            SKIP("Written for 1 to 4 ranks");
        }

        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and
        // degree 1 in every direction on the same elements
        const std::array<KnotVector, 3> mixed{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::array<KnotVector, 3> linear{
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 2.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::vector<CartesianPartition<3>::MultiIndex> grids_3d{
            {1, 1, 1}, {1, 2, 1}, {3, 1, 1}, {2, 1, 2}};

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d[size - 1]);

        REQUIRE(pattern_is_exact<3>(mixed, mixed, elements));
        REQUIRE(pattern_is_exact<3>(mixed, linear, elements));
    }
}

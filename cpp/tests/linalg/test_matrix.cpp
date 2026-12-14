/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>
#include <petscmat.h>
#include <petscvec.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::FunctionPartition;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::Matrix;
using iguanax::Quadrature;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in a value or an integral
constexpr double tolerance = 1e-13;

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

/// @brief Integral of every function of a knot vector of degree p,
///        (t_{i+p+1} - t_i) / (p + 1)
std::vector<double> integrals(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> values(knot_vector.num_functions());

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        values[i] = (knots[i + degree + 1] - knots[i]) / (degree + 1);
    }

    return values;
}

/// @brief Functions that the calling rank owns: in each direction, from
///        the first one active on its first element to the first one of
///        the next range of elements
template<int d>
typename CartesianPartition<d>::Box owned_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        const bool last_range = end[k] == knots[k].num_elements();
        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = last_range ? knots[k].num_functions()
                                : knots[k].first_active(end[k]);
    }

    return box;
}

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

TEST_CASE("Matrices are assembled into the pattern", "[matrix]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // The mass matrix of a space, the coupling block of a velocity component
    // with the pressure, and that of two spaces of different continuity,
    // whose functions the ranks cut at different places
    const auto [row_space, column_space] =
        GENERATE(std::pair<int, int>{0, 0}, std::pair<int, int>{1, 0},
                 std::pair<int, int>{1, 2});
    CAPTURE(row_space, column_space);

    const auto [row_knots_0, row_knots_1] = space(row_space);
    const auto [column_knots_0, column_knots_1] = space(column_space);

    const TensorBSpline<2> row_basis(
        {BSpline(row_knots_0), BSpline(row_knots_1)});
    const TensorBSpline<2> column_basis(
        {BSpline(column_knots_0), BSpline(column_knots_1)});

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids[size - 1]);
    const DofMap<2> row_map({row_knots_0, row_knots_1}, elements);
    const DofMap<2> column_map({column_knots_0, column_knots_1}, elements);

    // Functions that the rank owns in each space, in global order
    const CartesianPartition<2>::Box owned_rows =
        owned_functions<2>({row_knots_0, row_knots_1}, elements);
    const CartesianPartition<2>::Box owned_columns =
        owned_functions<2>({column_knots_0, column_knots_1}, elements);

    // The matrix takes values only in the nonzeros of its pattern: any
    // other would abort
    const Matrix matrix(
        FunctionPartition<2>({row_knots_0, row_knots_1}, elements),
        FunctionPartition<2>({column_knots_0, column_knots_1}, elements));
    const Mat mat = matrix.mat();

    // 3 and 2 points integrate the products of the two bases exactly
    const Quadrature<2> quadrature({GaussLegendre(3), GaussLegendre(2)});
    const Quadrature<1> quadrature_0({quadrature.rule(0)});
    const Quadrature<1> quadrature_1({quadrature.rule(1)});

    const std::span<const double> t_0 = row_knots_0.knots();
    const std::span<const double> t_1 = row_knots_1.knots();
    const auto [first, last] = elements.owned_box();

    Eigen::MatrixXd points_0, points_1, points;
    Eigen::VectorXd weights_0, weights_1, weights;
    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd row_values, column_values, scaled, block;
    std::int32_t element = 0;

    // Every rank integrates its own elements. Loop over the elements e_1
    for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
        const double a_1 = t_1[row_knots_1.element_span(e_1)];
        const double b_1 = t_1[row_knots_1.element_span(e_1) + 1];

        // Loop over the elements e_0 of direction 0
        for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
            const double a_0 = t_0[row_knots_0.element_span(e_0)];
            const double b_0 = t_0[row_knots_0.element_span(e_0) + 1];

            quadrature_0.map_to({a_0}, {b_0}, points_0, weights_0);
            quadrature_1.map_to({a_1}, {b_1}, points_1, weights_1);
            quadrature.map_to({a_0, a_1}, {b_0, b_1}, points, weights);

            const std::span<const double> u_0(points_0.data(), 3);
            const std::span<const double> u_1(points_1.data(), 2);

            row_basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors, row_values);
            column_basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors,
                                     column_values);

            // Block of the element, column by column: PETSc reads it row
            // by row, so this is its transpose
            scaled.noalias() = column_values * weights.asDiagonal();
            block.noalias() = scaled * row_values.transpose();

            // The elements of the rank are numbered in this order
            const std::span<const std::int32_t> row_dofs =
                row_map.dofs_on(element);
            const std::span<const std::int32_t> column_dofs =
                column_map.dofs_on(element);
            ++element;

            check(MatSetValuesLocal(
                mat, std::ssize(row_dofs), to_petsc(row_dofs).data(),
                std::ssize(column_dofs), to_petsc(column_dofs).data(),
                block.data(), ADD_VALUES));
        }
    }

    check(MatAssemblyBegin(mat, MAT_FINAL_ASSEMBLY));
    check(MatAssemblyEnd(mat, MAT_FINAL_ASSEMBLY));

    // The matrix times a vector of ones integrates every row function,
    // since the column functions add up to one, and its transpose every
    // column function
    Vec row_sums = nullptr;
    Vec column_sums = nullptr;
    Vec row_ones = nullptr;
    Vec column_ones = nullptr;
    check(MatCreateVecs(mat, &column_ones, &row_ones));
    check(VecDuplicate(row_ones, &row_sums));
    check(VecDuplicate(column_ones, &column_sums));
    check(VecSet(row_ones, 1.0));
    check(VecSet(column_ones, 1.0));
    check(MatMult(mat, column_ones, row_sums));
    check(MatMultTranspose(mat, row_ones, column_sums));

    double error = 0.0;

    // Loop over the two sums, each against the integrals of its functions
    for (int side = 0; side < 2; ++side) {
        const CartesianPartition<2>::Box& box =
            (side == 0) ? owned_rows : owned_columns;
        const std::vector<double> integrals_0 =
            integrals((side == 0) ? row_knots_0 : column_knots_0);
        const std::vector<double> integrals_1 =
            integrals((side == 0) ? row_knots_1 : column_knots_1);
        const Vec sums = (side == 0) ? row_sums : column_sums;

        const PetscScalar* owned = nullptr;
        check(VecGetArrayRead(sums, &owned));

        const auto [begin, end] = box;
        std::size_t n = 0;

        // Loop over the functions the rank owns, in global order
        for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
            for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                const double exact = integrals_0[i_0] * integrals_1[i_1];
                error = std::max(error, std::abs(owned[n] - exact));
                ++n;
            }
        }

        check(VecRestoreArrayRead(sums, &owned));
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    // Destroying PETSc objects is collective: every rank does it here, and
    // the matrix destroys its own at the end of the test
    check(VecDestroy(&row_sums));
    check(VecDestroy(&column_sums));
    check(VecDestroy(&row_ones));
    check(VecDestroy(&column_ones));

    REQUIRE(error < tolerance);
}

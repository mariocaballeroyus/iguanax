/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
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
#include <petscsf.h>
#include <petscvec.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::DofMap;
using iguanax::GaussLegendre;
using iguanax::IndexMap;
using iguanax::KnotVector;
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

/// @brief Greville abscissae of a knot vector of degree p >= 1: with them
///        as coefficients, the functions add up to the parameter
std::vector<double> greville(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> abscissae(knot_vector.num_functions(), 0.0);

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        for (int j = 1; j <= degree; ++j) {
            abscissae[i] += knots[i + j] / degree;
        }
    }

    return abscissae;
}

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

/// @brief Values of the local indices of the calling rank, owned and ghost,
///        from the values that every rank owns: a ghost update
std::vector<PetscScalar> update_ghosts(const IndexMap& map,
                                       const std::vector<PetscScalar>& owned)
{
    PetscInt num_owned = 0;
    PetscInt num_global = 0;
    PetscInt num_local = 0;
    check(PetscIntCast(map.num_owned(), &num_owned));
    check(PetscIntCast(map.num_global(), &num_global));
    check(PetscIntCast(map.num_local(), &num_local));

    // The owners, one block of global indices per rank
    PetscLayout layout = nullptr;
    check(PetscLayoutCreate(map.comm(), &layout));
    check(PetscLayoutSetLocalSize(layout, num_owned));
    check(PetscLayoutSetSize(layout, num_global));
    check(PetscLayoutSetUp(layout));

    // Every local index points at its owner through its global index
    const std::span<const std::int64_t> global = map.local_to_global();
    const std::vector<PetscInt> remote = to_petsc(global);

    PetscSF star_forest = nullptr;
    check(PetscSFCreate(map.comm(), &star_forest));
    check(PetscSFSetGraphLayout(star_forest, layout, num_local, nullptr,
                                PETSC_COPY_VALUES, remote.data()));

    std::vector<PetscScalar> local(map.num_local(), -1.0);
    check(PetscSFBcastBegin(star_forest, MPIU_SCALAR, owned.data(),
                            local.data(), MPI_REPLACE));
    check(PetscSFBcastEnd(star_forest, MPIU_SCALAR, owned.data(), local.data(),
                          MPI_REPLACE));

    check(PetscSFDestroy(&star_forest));
    check(PetscLayoutDestroy(&layout));

    return local;
}

/// @brief First element on which a function of a knot vector is active
int first_element(const KnotVector& knots, int function)
{
    int element = 0;

    // Skip the elements whose last active function comes before it
    while (knots.first_active(element) + knots.degree() < function) {
        ++element;
    }

    return element;
}

/// @brief Last element on which a function of a knot vector is active
int last_element(const KnotVector& knots, int function)
{
    int element = knots.num_elements() - 1;

    // Skip the elements whose first active function comes after it
    while (knots.first_active(element) > function) {
        --element;
    }

    return element;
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

/// @brief Functions that the calling rank holds, owned and ghost: those
///        active on its elements
template<int d>
typename CartesianPartition<d>::Box local_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = knots[k].element_span(end[k] - 1) + 1;
    }

    return box;
}

/// @brief Box of functions in two directions
using Box = CartesianPartition<2>::Box;

/// @brief Nonzeros of every row that the calling rank owns, in a matrix
///        between two spaces on the same elements: those in the columns
///        the rank owns, and those in the other columns, as PETSc takes
///        them to preallocate. A row couples with the columns whose
///        function shares an element with its own
void count_nonzeros(const Box& rows,
                    const std::array<KnotVector, 2>& row_knots,
                    const Box& columns,
                    const std::array<KnotVector, 2>& column_knots,
                    std::vector<PetscInt>& diagonal,
                    std::vector<PetscInt>& off_diagonal)
{
    diagonal.clear();
    off_diagonal.clear();

    // Loop over the owned rows, in the order of their global indices
    for (int i_1 = rows.begin[1]; i_1 < rows.end[1]; ++i_1) {
        for (int i_0 = rows.begin[0]; i_0 < rows.end[0]; ++i_0) {
            const std::array<int, 2> row{i_0, i_1};
            PetscInt all = 1;
            PetscInt own = 1;

            // Loop over the directions k: the columns active on the elements
            // of the support of the row are contiguous, and so is their
            // part in the columns of the rank
            for (int k = 0; k < 2; ++k) {
                const int first = column_knots[k].first_active(
                    first_element(row_knots[k], row[k]));
                const int last = column_knots[k].element_span(
                    last_element(row_knots[k], row[k]));
                const int own_first = std::max(first, columns.begin[k]);
                const int own_last = std::min(last, columns.end[k] - 1);

                all *= last - first + 1;
                own *= std::max(0, own_last - own_first + 1);
            }

            diagonal.push_back(own);
            off_diagonal.push_back(all - own);
        }
    }
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

} // namespace

TEST_CASE("Each element lists its functions by their place in the local box",
          "[dof_map]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and a
    // grid of ranks for 1 to 4 ranks
    const std::array<KnotVector, 3> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
        KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
        KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
    const std::vector<CartesianPartition<3>::MultiIndex> grids_3d{
        {1, 1, 1}, {1, 2, 1}, {3, 1, 1}, {2, 1, 2}};

    const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                         grids_3d[size - 1]);
    const DofMap<3> dof_map(knots, elements);

    // The functions that the rank holds, those active on its elements
    const auto [begin, end] = local_functions<3>(knots, elements);
    const int width_0 = end[0] - begin[0];
    const int width_1 = end[1] - begin[1];

    // The elements of a rank follow their global indices, and the
    // functions of each are found by their place in the local box, in the
    // order of the rows of the basis: direction 0 fastest
    const auto [first, last] = elements.owned_box();
    const std::int64_t first_element = elements.owned_range()[0];
    bool found = true;

    // Loop over the elements of the rank
    for (int e_2 = first[2]; e_2 < last[2]; ++e_2) {
        for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
            for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
                const std::int64_t element =
                    elements.global_index({e_0, e_1, e_2}) - first_element;
                const std::span<const std::int32_t> dofs =
                    dof_map.dofs_on(static_cast<std::int32_t>(element));

                found = found && std::ssize(dofs) == 3 * 2 * 2;
                std::size_t r = 0;

                // Loop over the active functions r_2, r_1 and r_0
                for (int r_2 = 0; found && r_2 < 2; ++r_2) {
                    for (int r_1 = 0; found && r_1 < 2; ++r_1) {
                        for (int r_0 = 0; found && r_0 < 3; ++r_0) {
                            const int i_0 = knots[0].first_active(e_0) + r_0;
                            const int i_1 = knots[1].first_active(e_1) + r_1;
                            const int i_2 = knots[2].first_active(e_2) + r_2;
                            const int place =
                                (i_0 - begin[0])
                                + width_0
                                      * ((i_1 - begin[1])
                                         + width_1 * (i_2 - begin[2]));

                            found = dofs[r] == place;
                            ++r;
                        }
                    }
                }
            }
        }
    }

    REQUIRE(on_every_rank(found));
}

TEST_CASE("In one direction, each element lists four functions in a row",
          "[dof_map]")
{
    const int size = num_ranks();

    if (size > 8) {
        SKIP("Written for at most 8 ranks");
    }

    // Degree 3 on 8 elements, so that 8 ranks have one each
    const KnotVector knots(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                               7.0, 8.0, 8.0, 8.0, 8.0});
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
    const DofMap<1> dof_map({knots}, elements);

    // In one direction the global index of a function is its own index,
    // so every element lists four functions in a row from its first one
    const std::span<const std::int64_t> global =
        dof_map.index_map().local_to_global();
    const auto [first, last] = elements.owned_box();
    bool listed = true;

    // Loop over the elements e_0 of the rank
    for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
        const std::span<const std::int32_t> dofs =
            dof_map.dofs_on(e_0 - first[0]);

        listed = listed && std::ssize(dofs) == 4;

        // Loop over the active functions r_0
        for (int r_0 = 0; listed && r_0 < 4; ++r_0) {
            listed = global[dofs[r_0]] == knots.first_active(e_0) + r_0;
        }
    }

    REQUIRE(on_every_rank(listed));
}

TEST_CASE("A spline is evaluated on every element from local values",
          "[dof_map]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    const auto [knots_0, knots_1] = space(0);
    const TensorBSpline<2> basis({BSpline(knots_0), BSpline(knots_1)});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids[size - 1]);
    const DofMap<2> dof_map({knots_0, knots_1}, elements);

    // The spline u_0 + 2 u_1 has the Greville abscissae as coefficients.
    // Every rank sets those of the functions it owns, in the order of
    // their global indices
    const std::vector<double> greville_0 = greville(knots_0);
    const std::vector<double> greville_1 = greville(knots_1);
    std::vector<PetscScalar> owned;

    const auto [begin, end] = owned_functions<2>({knots_0, knots_1}, elements);

    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            owned.push_back(greville_0[i_0] + 2.0 * greville_1[i_1]);
        }
    }

    const std::vector<PetscScalar> local =
        update_ghosts(dof_map.index_map(), owned);

    // Every rank evaluates the spline on its own elements, at two points
    // per direction, from its local values alone
    const std::span<const double> t_0 = knots_0.knots();
    const std::span<const double> t_1 = knots_1.knots();
    const auto [first, last] = elements.owned_box();

    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd values;
    std::int32_t element = 0;
    double error = 0.0;

    // Loop over the elements e_1 of direction 1
    for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
        const double a_1 = t_1[knots_1.element_span(e_1)];
        const double h_1 = t_1[knots_1.element_span(e_1) + 1] - a_1;
        const std::array<double, 2> u_1{a_1 + 0.25 * h_1, a_1 + 0.75 * h_1};

        // Loop over the elements e_0 of direction 0
        for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
            const double a_0 = t_0[knots_0.element_span(e_0)];
            const double h_0 = t_0[knots_0.element_span(e_0) + 1] - a_0;
            const std::array<double, 2> u_0{a_0 + 0.25 * h_0, a_0 + 0.75 * h_0};

            basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors, values);

            // The elements of the rank are numbered in this order
            const std::span<const std::int32_t> dofs = dof_map.dofs_on(element);
            ++element;

            // Loop over the points q = q_0 + 2 q_1 of the element
            for (int q = 0; q < 4; ++q) {
                double spline = 0.0;

                // Loop over the active functions r
                for (std::size_t r = 0; r < dofs.size(); ++r) {
                    spline += values(r, q) * local[dofs[r]];
                }

                const double exact = u_0[q % 2] + 2.0 * u_1[q / 2];
                error = std::max(error, std::abs(spline - exact));
            }
        }
    }

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    REQUIRE(error < tolerance);
}

TEST_CASE("Matrices are assembled with exact preallocation", "[dof_map]")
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
    const IndexMap& rows = row_map.index_map();
    const IndexMap& columns = column_map.index_map();

    // Functions that the rank owns in each space, in global order
    const Box owned_rows =
        owned_functions<2>({row_knots_0, row_knots_1}, elements);
    const Box owned_columns =
        owned_functions<2>({column_knots_0, column_knots_1}, elements);

    // The matrix, with one block of rows and one of columns per rank, the
    // nonzeros of every row counted by the maps, and no new ones allowed
    std::vector<PetscInt> diagonal;
    std::vector<PetscInt> off_diagonal;
    count_nonzeros(owned_rows, {row_knots_0, row_knots_1}, owned_columns,
                   {column_knots_0, column_knots_1}, diagonal, off_diagonal);

    Mat matrix = nullptr;
    check(MatCreate(MPI_COMM_WORLD, &matrix));
    check(MatSetSizes(matrix, rows.num_owned(), columns.num_owned(),
                      rows.num_global(), columns.num_global()));
    check(MatSetType(matrix, MATAIJ));
    check(MatXAIJSetPreallocation(matrix, 1, diagonal.data(),
                                  off_diagonal.data(), nullptr, nullptr));
    check(MatSetOption(matrix, MAT_NEW_NONZERO_ALLOCATION_ERR, PETSC_TRUE));

    // Local indices of rows and columns go to their global indices
    const std::span<const std::int64_t> row_global = rows.local_to_global();
    const std::span<const std::int64_t> column_global =
        columns.local_to_global();
    ISLocalToGlobalMapping row_mapping = nullptr;
    ISLocalToGlobalMapping column_mapping = nullptr;

    check(ISLocalToGlobalMappingCreate(MPI_COMM_WORLD, 1, rows.num_local(),
                                       to_petsc(row_global).data(),
                                       PETSC_COPY_VALUES, &row_mapping));
    check(ISLocalToGlobalMappingCreate(MPI_COMM_WORLD, 1, columns.num_local(),
                                       to_petsc(column_global).data(),
                                       PETSC_COPY_VALUES, &column_mapping));
    check(MatSetLocalToGlobalMapping(matrix, row_mapping, column_mapping));
    check(ISLocalToGlobalMappingDestroy(&row_mapping));
    check(ISLocalToGlobalMappingDestroy(&column_mapping));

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
                matrix, std::ssize(row_dofs), to_petsc(row_dofs).data(),
                std::ssize(column_dofs), to_petsc(column_dofs).data(),
                block.data(), ADD_VALUES));
        }
    }

    check(MatAssemblyBegin(matrix, MAT_FINAL_ASSEMBLY));
    check(MatAssemblyEnd(matrix, MAT_FINAL_ASSEMBLY));

    // Every nonzero that was counted is used, and no other
    MatInfo info;
    check(MatGetInfo(matrix, MAT_GLOBAL_SUM, &info));

    std::int64_t counted = 0;

    for (std::size_t row = 0; row < diagonal.size(); ++row) {
        counted += diagonal[row] + off_diagonal[row];
    }

    MPI_Allreduce(MPI_IN_PLACE, &counted, 1, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);

    // The matrix times a vector of ones integrates every row function,
    // since the column functions add up to one, and its transpose every
    // column function
    Vec row_sums = nullptr;
    Vec column_sums = nullptr;
    Vec row_ones = nullptr;
    Vec column_ones = nullptr;
    check(MatCreateVecs(matrix, &column_ones, &row_ones));
    check(VecDuplicate(row_ones, &row_sums));
    check(VecDuplicate(column_ones, &column_sums));
    check(VecSet(row_ones, 1.0));
    check(VecSet(column_ones, 1.0));
    check(MatMult(matrix, column_ones, row_sums));
    check(MatMultTranspose(matrix, row_ones, column_sums));

    double error = 0.0;

    // Loop over the two sums, each against the integrals of its functions
    for (int side = 0; side < 2; ++side) {
        const Box& box = (side == 0) ? owned_rows : owned_columns;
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

    // Destroying PETSc objects is collective: every rank does it here
    check(VecDestroy(&row_sums));
    check(VecDestroy(&column_sums));
    check(VecDestroy(&row_ones));
    check(VecDestroy(&column_ones));
    check(MatDestroy(&matrix));

    REQUIRE(info.nz_used == static_cast<double>(counted));
    REQUIRE(info.nz_allocated == info.nz_used);
    REQUIRE(error < tolerance);
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>
#include <iguanax/tensor/global_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <span>
#include <stdexcept>
#include <string>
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
using iguanax::divergence_conforming;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::Matrix;
using iguanax::MatrixBlock;
using iguanax::MixedFunctionSpace;
using iguanax::Pattern;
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

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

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

/// @brief First function of each range of functions of each direction,
///        followed by the number of functions of the direction: the cuts
///        that number the functions of a space, which start a range at the
///        first function active on the first element of a range of elements
template<int d>
std::array<std::vector<int>, d> function_cuts(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    std::array<std::vector<int>, d> cuts;

    // Rank of the second range of direction k: the ranks are numbered with
    // direction 0 fastest
    int stride = 1;

    for (int k = 0; k < d; ++k) {
        for (int range = 0; range < elements.num_ranks(k); ++range) {
            const int first_element = elements.box_of(range * stride).begin[k];

            cuts[k].push_back(knots[k].first_active(first_element));
        }

        cuts[k].push_back(knots[k].num_functions());
        stride *= elements.num_ranks(k);
    }

    return cuts;
}

/// @brief Index in each direction of every function of a space, by its
///        global index
template<int d>
std::vector<std::array<int, d>> functions_by_global_index(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const std::array<std::vector<int>, d> cuts =
        function_cuts<d>(knots, elements);
    std::size_t num_functions = 1;

    for (int k = 0; k < d; ++k) {
        num_functions *= knots[k].num_functions();
    }

    std::vector<std::array<int, d>> functions(num_functions);

    // Loop over the functions n in their natural order, direction 0 fastest
    for (std::size_t n = 0; n < num_functions; ++n) {
        std::array<int, d> function;
        std::size_t rest = n;

        for (int k = 0; k < d; ++k) {
            function[k] = static_cast<int>(rest % knots[k].num_functions());
            rest /= knots[k].num_functions();
        }

        functions[global_index<d>(cuts, function)] = function;
    }

    return functions;
}

/// @brief Number of elements that two functions share: in each direction,
///        from the later of their first elements to the earlier of their
///        last ones
template<int d>
int num_shared_elements(const std::array<KnotVector, d>& row_knots,
                        const std::array<int, d>& i,
                        const std::array<KnotVector, d>& column_knots,
                        const std::array<int, d>& j)
{
    int shared = 1;

    for (int k = 0; k < d; ++k) {
        const int first = std::max(row_knots[k].first_element(i[k]),
                                   column_knots[k].first_element(j[k]));
        const int last = std::min(row_knots[k].last_element(i[k]),
                                  column_knots[k].last_element(j[k]));

        shared *= std::max(0, last - first + 1);
    }

    return shared;
}

/// @brief Number of pairs of elements that share a face, the first with a
///        function active on it and the second with another: for each
///        direction, the elements of the first function with the element
///        after them, or the one before them, among those of the second, by
///        the elements that the two share in the other directions
template<int d>
int num_face_pairs(const std::array<KnotVector, d>& row_knots,
                   const std::array<int, d>& i,
                   const std::array<KnotVector, d>& column_knots,
                   const std::array<int, d>& j)
{
    std::array<int, d> shared;
    std::array<int, d> beside;

    for (int k = 0; k < d; ++k) {
        const int row_first = row_knots[k].first_element(i[k]);
        const int row_last = row_knots[k].last_element(i[k]);
        const int column_first = column_knots[k].first_element(j[k]);
        const int column_last = column_knots[k].last_element(j[k]);

        // Elements of the row among those of the column: as they are, moved
        // one element forward, and moved one element back
        const int same = std::min(row_last, column_last)
                         - std::max(row_first, column_first) + 1;
        const int after = std::min(row_last + 1, column_last)
                          - std::max(row_first + 1, column_first) + 1;
        const int before = std::min(row_last - 1, column_last)
                           - std::max(row_first - 1, column_first) + 1;

        shared[k] = std::max(0, same);
        beside[k] = std::max(0, after) + std::max(0, before);
    }

    int pairs = 0;

    // Loop over the directions k of the faces
    for (int k = 0; k < d; ++k) {
        int across = beside[k];

        for (int l = 0; l < d; ++l) {
            if (l != k) {
                across *= shared[l];
            }
        }

        pairs += across;
    }

    return pairs;
}

/// @brief Number, among the elements that the calling rank lists, of the
///        element after each of its own in each direction, or -1 where the
///        grid ends: one of its own, or one of the layer that it lists after
///        them for that direction
template<int d>
std::vector<std::array<std::int32_t, d>> elements_after(
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    const std::int32_t num_owned = elements.num_owned();

    // Elements of the rank in each direction, and first element of the layer
    // of each direction: the layers follow the elements of the rank, one
    // for each direction where the grid goes on
    std::array<std::int32_t, d> width;
    std::array<std::int32_t, d> first_of_layer;
    std::int32_t num_listed = num_owned;

    for (int k = 0; k < d; ++k) {
        width[k] = end[k] - begin[k];
        first_of_layer[k] = num_listed;

        if (end[k] < elements.num_elements(k)) {
            num_listed += num_owned / width[k];
        }
    }

    std::vector<std::array<std::int32_t, d>> after(num_owned);

    // Loop over the elements e of the rank, with direction 0 fastest
    for (std::int32_t e = 0; e < num_owned; ++e) {
        // Place of the element in the box of the rank
        std::array<std::int32_t, d> place;
        std::int32_t rest = e;

        for (int k = 0; k < d; ++k) {
            place[k] = rest % width[k];
            rest /= width[k];
        }

        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            // Place of the element among those with its index in direction
            // k, with the lowest of the other directions fastest, and
            // elements of the rank between it and the one after it along k
            std::int32_t place_across = 0;
            std::int32_t stride_across = 1;
            std::int32_t stride = 1;

            for (int l = 0; l < d; ++l) {
                if (l < k) {
                    stride *= width[l];
                }

                if (l != k) {
                    place_across += stride_across * place[l];
                    stride_across *= width[l];
                }
            }

            if (place[k] + 1 < width[k]) {
                after[e][k] = e + stride;
            }
            else if (end[k] < elements.num_elements(k)) {
                after[e][k] = first_of_layer[k] + place_across;
            }
            else {
                after[e][k] = -1;
            }
        }
    }

    return after;
}

/// @brief Whether the matrix of two spaces on the same elements has a nonzero
///        in every pair of functions that its pattern pairs, and in no
///        other: those that share an element and, across the faces, those
///        active on two elements that share a face. Every rank adds one in
///        every pair that each of its elements couples, through the lists of
///        the two spaces. Across the faces it also adds one in every pair of
///        a function of each of its elements and a function of the element
///        after it in each direction, one of its own or of the layer that it
///        lists, both ways. So every nonzero must count the pairs of
///        elements, the same one or two that share a face, on which its two
///        functions are active, at least one. A pair without a nonzero
///        aborts
template<int d>
bool pattern_is_exact(const std::array<KnotVector, d>& row_knots,
                      const std::array<KnotVector, d>& column_knots,
                      const CartesianPartition<d>& elements,
                      Pattern pattern)
{
    const FunctionSpace<d> rows(row_knots, elements);
    const FunctionSpace<d> columns(column_knots, elements);

    // A matrix keeps nothing of its spaces: this one outlives the two it is
    // built from
    Matrix matrix(FunctionSpace<d>(row_knots, elements),
                  FunctionSpace<d>(column_knots, elements), pattern);

    // No nonzero is allocated beyond those the matrix has
    MatInfo info;
    check(MatGetInfo(matrix.mat(), MAT_GLOBAL_SUM, &info));

    bool exact = info.nz_allocated == info.nz_used;

    const std::vector<std::array<std::int32_t, d>> after =
        elements_after<d>(elements);

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        const std::span<const std::int32_t> row_dofs = rows.dofs_on(e);
        const std::span<const std::int32_t> column_dofs = columns.dofs_on(e);

        const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(
            std::ssize(row_dofs), std::ssize(column_dofs));

        MatrixBlock(matrix).add(row_dofs, column_dofs, ones);

        if (pattern == Pattern::elements) {
            continue;
        }

        // Loop over the directions k: the face between the element and the
        // one after it belongs to the rank
        for (int k = 0; k < d; ++k) {
            if (after[e][k] < 0) {
                continue;
            }

            MatrixBlock(matrix).add(row_dofs, columns.dofs_on(after[e][k]),
                                    ones);
            MatrixBlock(matrix).add(rows.dofs_on(after[e][k]), column_dofs,
                                    ones);
        }
    }

    // The ones added to the rows of other ranks reach them here
    matrix.finalize();

    // Functions of the rows that the rank owns, in global order, and every
    // function of the columns
    const typename CartesianPartition<d>::Box owned_rows =
        owned_functions<d>(row_knots, elements);
    const std::vector<std::array<int, d>> column_functions =
        functions_by_global_index<d>(column_knots, elements);

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        // Index in each direction of the function of the row, from its place
        // in the box that the rank owns, with direction 0 fastest
        std::array<int, d> i;
        PetscInt rest = row - first_row;

        for (int k = 0; k < d; ++k) {
            const int width = owned_rows.end[k] - owned_rows.begin[k];

            i[k] = owned_rows.begin[k] + static_cast<int>(rest % width);
            rest /= width;
        }

        PetscInt num_held = 0;
        const PetscInt* held_columns = nullptr;
        const PetscScalar* held = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_held, &held_columns, &held));

        // Loop over the nonzeros c that PETSc holds in the row
        for (PetscInt c = 0; c < num_held; ++c) {
            const std::array<int, d>& j = column_functions[held_columns[c]];

            // Pairs of elements on which the two functions are active: the
            // elements that they share and, across the faces, the pairs
            // that share a face
            int coupled = num_shared_elements<d>(row_knots, i, column_knots, j);

            if (pattern == Pattern::faces) {
                coupled += num_face_pairs<d>(row_knots, i, column_knots, j);
            }

            exact = exact && coupled >= 1 && held[c] == coupled;
        }

        check(
            MatRestoreRow(matrix.mat(), row, &num_held, &held_columns, &held));
    }

    return on_every_rank(exact);
}

/// @brief Whether the ones that every rank adds on the elements just after
///        its own, in every pair of functions that each of them couples,
///        reach the rows of those functions: every nonzero must count the
///        times that an element shared by its two functions is such an
///        element, once for each direction along which the element before
///        it belongs to another rank
template<int d>
bool layer_reaches_rows(const std::array<KnotVector, d>& row_knots,
                        const std::array<KnotVector, d>& column_knots,
                        const CartesianPartition<d>& elements)
{
    const FunctionSpace<d> rows(row_knots, elements);
    const FunctionSpace<d> columns(column_knots, elements);

    Matrix matrix(rows, columns);

    // After the elements of the rank comes, for each direction where the
    // grid goes on, the layer of elements one past its box
    const auto [begin, end] = elements.owned_box();
    const std::int32_t num_owned = elements.num_owned();
    std::int32_t num_elements = num_owned;

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            num_elements += num_owned / (end[k] - begin[k]);
        }
    }

    // Loop over the elements e just after those of the rank
    for (std::int32_t e = num_owned; e < num_elements; ++e) {
        const std::span<const std::int32_t> row_dofs = rows.dofs_on(e);
        const std::span<const std::int32_t> column_dofs = columns.dofs_on(e);

        const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(
            std::ssize(row_dofs), std::ssize(column_dofs));

        MatrixBlock(matrix).add(row_dofs, column_dofs, ones);
    }

    // The ones reach the ranks that own the rows here
    matrix.finalize();

    // Functions of the rows that the rank owns, in global order, and every
    // function of the columns
    const typename CartesianPartition<d>::Box owned_rows =
        owned_functions<d>(row_knots, elements);
    const std::vector<std::array<int, d>> column_functions =
        functions_by_global_index<d>(column_knots, elements);

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    bool match = true;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        // Index in each direction of the function of the row, from its place
        // in the box that the rank owns, with direction 0 fastest
        std::array<int, d> i;
        PetscInt rest = row - first_row;

        for (int k = 0; k < d; ++k) {
            const int width = owned_rows.end[k] - owned_rows.begin[k];

            i[k] = owned_rows.begin[k] + static_cast<int>(rest % width);
            rest /= width;
        }

        PetscInt num_held = 0;
        const PetscInt* held_columns = nullptr;
        const PetscScalar* held = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_held, &held_columns, &held));

        // Loop over the nonzeros c that PETSc holds in the row
        for (PetscInt c = 0; c < num_held; ++c) {
            const std::array<int, d>& j = column_functions[held_columns[c]];

            // Box of the elements that the two functions share: in each
            // direction, from the later of their first elements to the
            // earlier of their last ones
            std::array<int, d> first;
            std::array<int, d> shared_in;
            int num_shared = 1;

            for (int k = 0; k < d; ++k) {
                const int last = std::min(row_knots[k].last_element(i[k]),
                                          column_knots[k].last_element(j[k]));

                first[k] = std::max(row_knots[k].first_element(i[k]),
                                    column_knots[k].first_element(j[k]));
                shared_in[k] = last - first[k] + 1;
                num_shared *= shared_in[k];
            }

            int expected = 0;

            // Loop over the elements n that the two functions share
            for (int n = 0; n < num_shared; ++n) {
                std::array<int, d> element;
                int rest_of_n = n;

                for (int k = 0; k < d; ++k) {
                    element[k] = first[k] + rest_of_n % shared_in[k];
                    rest_of_n /= shared_in[k];
                }

                const int owner = elements.owner(element);

                // Loop over the directions k: the element is just after
                // those of the rank of the element before it
                for (int k = 0; k < d; ++k) {
                    if (element[k] > 0) {
                        std::array<int, d> before = element;
                        --before[k];

                        expected += elements.owner(before) != owner ? 1 : 0;
                    }
                }
            }

            match = match && held[c] == expected;
        }

        check(
            MatRestoreRow(matrix.mat(), row, &num_held, &held_columns, &held));
    }

    return on_every_rank(match);
}

/// @brief Whether adding whole rows to a matrix of a type and a pattern is
///        the same as adding their values through PETSc, at the global
///        columns of the functions that share an element with each. Every
///        rank adds to each row it owns a value that tells the row and the
///        column, to the matrix as a whole row and to a reference through
///        PETSc: before and after blocks of ones on its elements, some in
///        rows of other ranks, and once more when the matrices are
///        finalized. The nonzeros across the faces must keep their zeros
template<int d>
bool rows_match_petsc(const std::array<KnotVector, d>& row_knots,
                      const std::array<KnotVector, d>& column_knots,
                      const CartesianPartition<d>& elements,
                      const std::string& type,
                      Pattern pattern)
{
    const FunctionSpace<d> rows(row_knots, elements);
    const FunctionSpace<d> columns(column_knots, elements);

    // A matrix reads its type from the options of PETSc when it is created
    check(PetscOptionsSetValue(nullptr, "-mat_type", type.c_str()));

    Matrix matrix(rows, columns, pattern);
    Matrix reference(rows, columns, pattern);

    check(PetscOptionsClearValue(nullptr, "-mat_type"));

    MatType created = nullptr;
    check(MatGetType(matrix.mat(), &created));

    const bool has_type = (num_ranks() == 1 ? "seq" : "mpi") + type == created;

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    std::vector<std::int64_t> stencil;
    std::vector<PetscInt> stencil_columns;
    std::vector<double> values;

    // Loop over three passes of rows
    for (int pass = 0; pass < 3; ++pass) {
        // Loop over the rows that the rank owns
        for (PetscInt row = first_row; row < last_row; ++row) {
            rows.stencil_of(row - first_row, columns, Pattern::elements, {},
                            stencil);

            const PetscInt num_columns = static_cast<PetscInt>(stencil.size());

            stencil_columns.resize(stencil.size());
            values.resize(stencil.size());

            // Loop over the columns c of the stencil
            for (std::size_t c = 0; c < stencil.size(); ++c) {
                stencil_columns[c] = static_cast<PetscInt>(stencil[c]);
                values[c] = (pass + 1.0)
                            * (1024.0 * (row + 1.0)
                               + static_cast<double>(stencil[c] + 1));
            }

            MatrixBlock(matrix).add_row(row - first_row, values);
            check(MatSetValues(reference.mat(), 1, &row, num_columns,
                               stencil_columns.data(), values.data(),
                               ADD_VALUES));
        }

        if (pass == 0) {
            // Loop over the elements e of the rank
            for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
                const std::span<const std::int32_t> row_dofs = rows.dofs_on(e);
                const std::span<const std::int32_t> column_dofs =
                    columns.dofs_on(e);
                const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(
                    std::ssize(row_dofs), std::ssize(column_dofs));

                MatrixBlock(matrix).add(row_dofs, column_dofs, ones);
                MatrixBlock(reference).add(row_dofs, column_dofs, ones);
            }
        }
        else {
            matrix.finalize();
            reference.finalize();
        }
    }

    PetscBool equal = PETSC_FALSE;
    PetscReal norm = 0.0;
    check(MatEqual(matrix.mat(), reference.mat(), &equal));
    check(MatNorm(matrix.mat(), NORM_INFINITY, &norm));

    return on_every_rank(has_type) && equal == PETSC_TRUE && norm > 0.0;
}

/// @brief Whether a matrix takes whole rows again after some of its rows
///        were zeroed through PETSc. Every rank adds to each row it owns a
///        value that tells the row and the column, zeroes every other row
///        it owns with a one on the diagonal, and adds the rows once more
///        with other values. Every row must then hold its whole stencil: in
///        a zeroed row the second values, plus one on the diagonal, and in
///        the others the sum of both, with zeros in the functions across
///        the faces, which a whole row does not write
template<int d>
bool rows_survive_zeroing(const std::array<KnotVector, d>& knots,
                          const CartesianPartition<d>& elements,
                          Pattern pattern)
{
    const FunctionSpace<d> function_space(knots, elements);

    Matrix matrix(function_space, function_space, pattern);

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    std::vector<std::int64_t> stencil;
    std::vector<double> values;

    // Loop over the two passes of rows, before and after the rows are zeroed
    for (int pass = 0; pass < 2; ++pass) {
        // Loop over the rows that the rank owns
        for (PetscInt row = first_row; row < last_row; ++row) {
            function_space.stencil_of(row - first_row, function_space,
                                      Pattern::elements, {}, stencil);
            values.resize(stencil.size());

            // Loop over the columns c of the stencil
            for (std::size_t c = 0; c < stencil.size(); ++c) {
                values[c] = (pass + 1.0)
                            * (1024.0 * (row + 1.0)
                               + static_cast<double>(stencil[c] + 1));
            }

            MatrixBlock(matrix).add_row(row - first_row, values);
        }

        matrix.finalize();

        if (pass == 0) {
            // Every other row of the rank, as a Dirichlet condition would
            std::vector<PetscInt> zeroed;

            for (PetscInt row = first_row; row < last_row; row += 2) {
                zeroed.push_back(row);
            }

            check(MatZeroRows(matrix.mat(), std::ssize(zeroed), zeroed.data(),
                              1.0, nullptr, nullptr));
        }
    }

    bool exact = true;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        // The functions that share an element with the row come first
        const std::ptrdiff_t num_shared =
            static_cast<std::ptrdiff_t>(function_space.stencil_of(
                row - first_row, function_space, pattern, {}, stencil));

        const bool was_zeroed = (row - first_row) % 2 == 0;

        PetscInt num_columns = 0;
        const PetscInt* columns = nullptr;
        const PetscScalar* held = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_columns, &columns, &held));

        exact = exact && num_columns == std::ssize(stencil);

        // Loop over the nonzeros c that PETSc holds in the row
        for (PetscInt c = 0; exact && c < num_columns; ++c) {
            const auto found = std::ranges::find(stencil, columns[c]);
            const bool is_shared = found - stencil.begin() < num_shared;
            const double first = 1024.0 * (row + 1.0) + (columns[c] + 1.0);
            const double written =
                was_zeroed ? 2.0 * first + (columns[c] == row ? 1.0 : 0.0)
                           : 3.0 * first;
            const double expected = is_shared ? written : 0.0;

            exact = found != stencil.end() && held[c] == expected;
        }

        check(MatRestoreRow(matrix.mat(), row, &num_columns, &columns, &held));
    }

    return on_every_rank(exact);
}

/// @brief Knot vectors of each field of a space of several
template<int d> using Fields = std::vector<std::array<KnotVector, d>>;

/// @brief Pairs of a field of the rows and one of the columns
using Pairs = std::vector<std::array<int, 2>>;

/// @brief A grid of ranks on 4 x 3 x 2 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief A function of a field of a space of several
template<int d> struct MixedFunction
{
    /// @brief Field of the function
    int field;

    /// @brief Index in each direction
    std::array<int, d> index;
};

/// @brief The functions of several fields as the tests number them, from the
///        knot vectors and the partition of the elements alone
template<int d> struct MixedNumbering
{
    /// @brief Function of each index among those of all the fields
    std::vector<MixedFunction<d>> functions;

    /// @brief Index among those of all the fields of each function of each
    ///        field, by its global index in the space of its field
    std::vector<std::vector<PetscInt>> of_field;
};

/// @brief Numbers the functions of several fields one by one: the ranks in
///        order, on each rank the fields in order, and in each field the
///        functions that the rank owns, those whose last element is its own,
///        with direction 0 fastest
template<int d>
MixedNumbering<d> number_one_by_one(const Fields<d>& fields,
                                    const CartesianPartition<d>& elements)
{
    MixedNumbering<d> numbering;
    numbering.of_field.resize(fields.size());

    // Loop over the ranks
    for (int rank = 0; rank < num_ranks(); ++rank) {
        // Loop over the fields f
        for (std::size_t f = 0; f < fields.size(); ++f) {
            std::size_t num_functions = 1;

            for (int k = 0; k < d; ++k) {
                num_functions *= fields[f][k].num_functions();
            }

            // Loop over the functions n of the field, direction 0 fastest
            for (std::size_t n = 0; n < num_functions; ++n) {
                std::array<int, d> index;
                std::array<int, d> last;
                std::size_t rest = n;

                for (int k = 0; k < d; ++k) {
                    const KnotVector& knots = fields[f][k];

                    index[k] = static_cast<int>(rest % knots.num_functions());
                    last[k] = knots.last_element(index[k]);
                    rest /= knots.num_functions();
                }

                if (elements.owner(last) == rank) {
                    numbering.of_field[f].push_back(
                        static_cast<PetscInt>(numbering.functions.size()));
                    numbering.functions.push_back({static_cast<int>(f), index});
                }
            }
        }
    }

    return numbering;
}

/// @brief Whether the matrix of several fields has, for every pair of
///        fields listed, a nonzero in every pair of their functions that
///        its pattern pairs, and no other: those that share an element and,
///        across the faces, those active on two elements that share a face.
///        Every rank adds one in every pair that each of its elements
///        couples, through the block of the two fields and their own lists,
///        and across the faces also in every pair of a function of each of
///        its elements and a function of the element after it in each
///        direction, both ways. So every nonzero must count the pairs of
///        elements, the same one or two that share a face, on which its two
///        functions are active, at least one. The rows are read with their
///        global columns, which are compared with the functions numbered
///        one by one. A pair without a nonzero aborts
template<int d>
bool mixed_pattern_is_exact(const Fields<d>& fields,
                            const CartesianPartition<d>& elements,
                            const Pairs& pairs,
                            Pattern pattern)
{
    const MixedFunctionSpace<d> mixed(fields, elements);

    // A matrix keeps nothing of its space: this one outlives the one it is
    // built from
    Matrix matrix(MixedFunctionSpace<d>(fields, elements), pairs, pattern);

    // No nonzero is allocated beyond those the matrix has
    MatInfo info;
    check(MatGetInfo(matrix.mat(), MAT_GLOBAL_SUM, &info));

    bool exact = info.nz_allocated == info.nz_used;

    const std::vector<std::array<std::int32_t, d>> after =
        elements_after<d>(elements);

    // Loop over the pairs of fields f and g
    for (const auto [f, g] : pairs) {
        const FunctionSpace<d>& rows = mixed.field(f);
        const FunctionSpace<d>& columns = mixed.field(g);
        MatrixBlock block = matrix.block(f, g);

        // Loop over the elements e of the rank
        for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
            const std::span<const std::int32_t> row_dofs = rows.dofs_on(e);
            const std::span<const std::int32_t> column_dofs =
                columns.dofs_on(e);

            const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(
                std::ssize(row_dofs), std::ssize(column_dofs));

            block.add(row_dofs, column_dofs, ones);

            if (pattern == Pattern::elements) {
                continue;
            }

            // Loop over the directions k: the face between the element and
            // the one after it belongs to the rank
            for (int k = 0; k < d; ++k) {
                if (after[e][k] < 0) {
                    continue;
                }

                block.add(row_dofs, columns.dofs_on(after[e][k]), ones);
                block.add(rows.dofs_on(after[e][k]), column_dofs, ones);
            }
        }
    }

    // The ones added to the rows of other ranks reach them here
    matrix.finalize();

    const MixedNumbering<d> numbering = number_one_by_one<d>(fields, elements);

    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetSize(matrix.mat(), &num_rows, &num_columns));
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    exact = exact && num_rows == std::ssize(numbering.functions)
            && num_columns == std::ssize(numbering.functions);

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; exact && row < last_row; ++row) {
        const MixedFunction<d>& i = numbering.functions[row];

        // Nonzeros that the row must have: the functions that the pattern
        // pairs with its own, in the fields paired with its field
        PetscInt num_expected = 0;

        // Loop over the functions j of all the fields
        for (const MixedFunction<d>& j : numbering.functions) {
            const bool paired =
                std::ranges::find(pairs, std::array<int, 2>{i.field, j.field})
                != pairs.end();
            int coupled = num_shared_elements<d>(fields[i.field], i.index,
                                                 fields[j.field], j.index);

            if (pattern == Pattern::faces) {
                coupled += num_face_pairs<d>(fields[i.field], i.index,
                                             fields[j.field], j.index);
            }

            if (paired && coupled >= 1) {
                ++num_expected;
            }
        }

        PetscInt num_held = 0;
        const PetscInt* held_columns = nullptr;
        const PetscScalar* held = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_held, &held_columns, &held));

        exact = num_held == num_expected;

        // Loop over the nonzeros c that PETSc holds in the row
        for (PetscInt c = 0; c < num_held; ++c) {
            const MixedFunction<d>& j = numbering.functions[held_columns[c]];
            const bool paired =
                std::ranges::find(pairs, std::array<int, 2>{i.field, j.field})
                != pairs.end();
            int coupled = num_shared_elements<d>(fields[i.field], i.index,
                                                 fields[j.field], j.index);

            if (pattern == Pattern::faces) {
                coupled += num_face_pairs<d>(fields[i.field], i.index,
                                             fields[j.field], j.index);
            }

            exact = exact && paired && coupled >= 1 && held[c] == coupled;
        }

        check(
            MatRestoreRow(matrix.mat(), row, &num_held, &held_columns, &held));
    }

    return on_every_rank(exact);
}

/// @brief Whether adding whole rows to the blocks of a matrix of several
///        fields, of a type and a pattern, is the same as adding their
///        values through PETSc at the global columns of the functions that
///        share an element with each, as the functions numbered one by one
///        give them. Every rank adds to each row it
///        owns, in each block, a value that tells the row and the column,
///        to the matrix as a whole row of the block and to a reference
///        through PETSc: before and after blocks of ones on its elements,
///        some in rows of other ranks, and once more when the matrices are
///        finalized. The rows of the two matrices are then compared with
///        their global columns
template<int d>
bool mixed_rows_match_petsc(const Fields<d>& fields,
                            const CartesianPartition<d>& elements,
                            const Pairs& pairs,
                            const std::string& type,
                            Pattern pattern)
{
    const MixedFunctionSpace<d> mixed(fields, elements);

    // A matrix reads its type from the options of PETSc when it is created
    check(PetscOptionsSetValue(nullptr, "-mat_type", type.c_str()));

    Matrix matrix(mixed, pairs, pattern);
    Matrix reference(mixed, pairs, pattern);

    check(PetscOptionsClearValue(nullptr, "-mat_type"));

    MatType created = nullptr;
    check(MatGetType(matrix.mat(), &created));

    const bool has_type = (num_ranks() == 1 ? "seq" : "mpi") + type == created;

    const MixedNumbering<d> numbering = number_one_by_one<d>(fields, elements);

    std::vector<std::int64_t> stencil;
    std::vector<PetscInt> global_rows;
    std::vector<PetscInt> global_columns;
    std::vector<double> values;

    // Loop over three passes of rows
    for (int pass = 0; pass < 3; ++pass) {
        // Loop over the pairs of fields f and g
        for (const auto [f, g] : pairs) {
            const FunctionSpace<d>& rows = mixed.field(f);
            const FunctionSpace<d>& columns = mixed.field(g);
            const std::int64_t first_owned = rows.index_map().owned_range()[0];
            MatrixBlock block = matrix.block(f, g);

            // Loop over the rows r of field f that the rank owns
            for (std::int32_t r = 0; r < rows.index_map().num_owned(); ++r) {
                rows.stencil_of(r, columns, Pattern::elements, {}, stencil);

                const PetscInt row = numbering.of_field[f][first_owned + r];
                const PetscInt num_columns =
                    static_cast<PetscInt>(stencil.size());

                global_columns.resize(stencil.size());
                values.resize(stencil.size());

                // Loop over the columns c of the stencil
                for (std::size_t c = 0; c < stencil.size(); ++c) {
                    global_columns[c] = numbering.of_field[g][stencil[c]];
                    values[c] =
                        (pass + 1.0)
                        * (1024.0 * (row + 1.0) + (global_columns[c] + 1.0));
                }

                block.add_row(r, values);
                check(MatSetValues(reference.mat(), 1, &row, num_columns,
                                   global_columns.data(), values.data(),
                                   ADD_VALUES));
            }
        }

        if (pass > 0) {
            matrix.finalize();
            reference.finalize();
            continue;
        }

        // Loop over the pairs of fields f and g
        for (const auto [f, g] : pairs) {
            const FunctionSpace<d>& rows = mixed.field(f);
            const FunctionSpace<d>& columns = mixed.field(g);
            const std::span<const std::int64_t> row_global =
                rows.index_map().local_to_global();
            const std::span<const std::int64_t> column_global =
                columns.index_map().local_to_global();
            MatrixBlock block = matrix.block(f, g);

            // Loop over the elements e of the rank
            for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
                const std::span<const std::int32_t> row_dofs = rows.dofs_on(e);
                const std::span<const std::int32_t> column_dofs =
                    columns.dofs_on(e);
                const Eigen::MatrixXd ones = Eigen::MatrixXd::Ones(
                    std::ssize(row_dofs), std::ssize(column_dofs));

                global_rows.resize(row_dofs.size());
                global_columns.resize(column_dofs.size());

                for (std::size_t r = 0; r < row_dofs.size(); ++r) {
                    global_rows[r] =
                        numbering.of_field[f][row_global[row_dofs[r]]];
                }

                for (std::size_t c = 0; c < column_dofs.size(); ++c) {
                    global_columns[c] =
                        numbering.of_field[g][column_global[column_dofs[c]]];
                }

                block.add(row_dofs, column_dofs, ones);
                check(MatSetValues(
                    reference.mat(), std::ssize(global_rows),
                    global_rows.data(), std::ssize(global_columns),
                    global_columns.data(), ones.data(), ADD_VALUES));
            }
        }
    }

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    std::vector<PetscInt> matrix_columns;
    std::vector<PetscScalar> matrix_values;
    bool match = true;
    double largest = 0.0;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        PetscInt num_held = 0;
        const PetscInt* held_columns = nullptr;
        const PetscScalar* held = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_held, &held_columns, &held));

        matrix_columns.assign(held_columns, held_columns + num_held);
        matrix_values.assign(held, held + num_held);

        check(
            MatRestoreRow(matrix.mat(), row, &num_held, &held_columns, &held));
        check(MatGetRow(reference.mat(), row, &num_held, &held_columns, &held));

        match =
            match
            && std::ranges::equal(matrix_columns, std::span<const PetscInt>(
                                                      held_columns, num_held))
            && std::ranges::equal(matrix_values,
                                  std::span<const PetscScalar>(held, num_held));

        for (const PetscScalar value : matrix_values) {
            largest = std::max(largest, std::abs(value));
        }

        check(MatRestoreRow(reference.mat(), row, &num_held, &held_columns,
                            &held));
    }

    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX,
                  MPI_COMM_WORLD);

    return on_every_rank(has_type && match) && largest > 0.0;
}

/// @brief Every pair of fields but that of the last one with itself, as a
///        velocity and a pressure are coupled when the tensor is full
Pairs all_but_last_with_itself(int num_fields)
{
    Pairs pairs;

    for (int f = 0; f < num_fields; ++f) {
        for (int g = 0; g < num_fields; ++g) {
            if (f != num_fields - 1 || g != num_fields - 1) {
                pairs.push_back({f, g});
            }
        }
    }

    return pairs;
}

/// @brief The pairs of each field but the last with itself and with the
///        last one, both ways, in an order that is not that of the blocks:
///        a velocity and a pressure when the tensor is diagonal
Pairs each_with_itself_and_last(int num_fields)
{
    Pairs pairs;

    for (int f = num_fields - 2; f >= 0; --f) {
        pairs.push_back({num_fields - 1, f});
        pairs.push_back({f, f});
        pairs.push_back({f, num_fields - 1});
    }

    return pairs;
}

/// @brief Knot vector of a degree on equal elements of length one, without
///        repeated knots inside
KnotVector uniform(int degree, int num_elements)
{
    std::vector<double> knots(degree + 1, 0.0);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back(static_cast<double>(e));
    }

    knots.insert(knots.end(), degree + 1, static_cast<double>(num_elements));

    return KnotVector(degree, knots);
}

} // namespace

TEST_CASE("A row has a nonzero for every function that the pattern pairs "
          "with its own, and no other: those that share an element with it "
          "and, across the faces, those of the elements beside its own",
          "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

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

        REQUIRE(pattern_is_exact<1>({cubic}, {cubic}, elements, pattern));
        REQUIRE(pattern_is_exact<1>({cubic}, {quadratic}, elements, pattern));

        // Degree 0, with one function on each element: across the faces, a
        // row has its own function and those of the elements beside it
        const KnotVector constant = uniform(0, 8);

        REQUIRE(pattern_is_exact<1>({constant}, {constant}, elements, pattern));
        REQUIRE(pattern_is_exact<1>({constant}, {cubic}, elements, pattern));
    }

    SECTION("In two directions")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // A space with itself, a velocity component with the pressure, and
        // two spaces of different continuity, whose functions the ranks cut
        // at different places
        const auto [row_space, column_space] =
            GENERATE(std::pair<int, int>{0, 0}, std::pair<int, int>{1, 0},
                     std::pair<int, int>{1, 2});
        CAPTURE(row_space, column_space);

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(pattern_is_exact<2>(space(row_space), space(column_space),
                                    elements, pattern));
    }

    SECTION("In three directions")
    {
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

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(pattern_is_exact<3>(mixed, mixed, elements, pattern));
        REQUIRE(pattern_is_exact<3>(mixed, linear, elements, pattern));
    }
}

TEST_CASE("Ones added on the elements just after those of a rank reach the "
          "rows of the functions of those elements",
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

        REQUIRE(layer_reaches_rows<1>({cubic}, {cubic}, elements));
        REQUIRE(layer_reaches_rows<1>({cubic}, {quadratic}, elements));
    }

    SECTION("In two directions")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // A space with itself, and two spaces of different continuity, whose
        // functions the ranks cut at different places
        const auto [row_space, column_space] =
            GENERATE(std::pair<int, int>{0, 0}, std::pair<int, int>{1, 2});
        CAPTURE(row_space, column_space);

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(layer_reaches_rows<2>(space(row_space), space(column_space),
                                      elements));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const std::array<KnotVector, 3> mixed{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(layer_reaches_rows<3>(mixed, mixed, elements));
    }
}

TEST_CASE("A row added whole gives its values to the functions that share "
          "an element with its own, whatever the pattern of the matrix",
          "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    SECTION("In one direction")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degrees 1 and 3 on the same 8 elements, the second with a double
        // knot
        const KnotVector linear(
            1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 8.0});
        const KnotVector cubic(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   5.0, 6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(
            rows_match_petsc<1>({cubic}, {cubic}, elements, "aij", pattern));
        REQUIRE(
            rows_match_petsc<1>({linear}, {cubic}, elements, "aij", pattern));
        REQUIRE(
            rows_match_petsc<1>({cubic}, {linear}, elements, "aij", pattern));
    }

    SECTION("In two directions")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // A space with itself, a velocity component with the pressure, and
        // two spaces of different continuity, whose functions the ranks cut
        // at different places
        const auto [row_space, column_space] =
            GENERATE(std::pair<int, int>{0, 0}, std::pair<int, int>{1, 0},
                     std::pair<int, int>{1, 2}, std::pair<int, int>{2, 1});
        CAPTURE(row_space, column_space);

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(rows_match_petsc<2>(space(row_space), space(column_space),
                                    elements, "aij", pattern));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 2 on 4 x 3 x 2 elements, with a double knot, and
        // degrees 1, 2 and 1 on the same elements, with another
        const std::array<KnotVector, 3> rows{
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 1.0, 2.0, 3.0, 3.0}),
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0})};
        const std::array<KnotVector, 3> columns{
            KnotVector(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0}),
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {0.0, 0.0, 1.0, 2.0, 2.0})};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(rows_match_petsc<3>(rows, rows, elements, "aij", pattern));
        REQUIRE(rows_match_petsc<3>(rows, columns, elements, "aij", pattern));
    }
}

TEST_CASE("A matrix of another type takes whole rows through PETSc", "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Two spaces of different continuity, whose functions the ranks cut at
    // different places
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));

    REQUIRE(rows_match_petsc<2>(space(1), space(2), elements, "baij", pattern));
}

TEST_CASE("A matrix whose rows were zeroed takes whole rows in the same "
          "nonzeros",
          "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    SECTION("In two directions")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // Degrees 2 and 1 on 5 x 3 elements, with a double knot
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(rows_survive_zeroing<2>(space(0), elements, pattern));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 2 on 4 x 3 x 2 elements, with a double knot
        const std::array<KnotVector, 3> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 1.0, 2.0, 3.0, 3.0}),
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 2.0, 2.0})};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(rows_survive_zeroing<3>(knots, elements, pattern));
    }
}

TEST_CASE("A matrix of several fields has, in each block listed, a nonzero "
          "for every pair of functions that the pattern pairs, and no other",
          "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("A velocity and a pressure in two directions")
    {
        const Fields<2> fields = divergence_conforming<2>(space(0));
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(mixed_pattern_is_exact<2>(
            fields, elements, all_but_last_with_itself(3), pattern));
        REQUIRE(mixed_pattern_is_exact<2>(
            fields, elements, each_with_itself_and_last(3), pattern));
    }

    SECTION("A velocity and a pressure in three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const Fields<3> fields = divergence_conforming<3>(
            {KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
             KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
             KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})});
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(mixed_pattern_is_exact<3>(
            fields, elements, each_with_itself_and_last(4), pattern));
    }

    SECTION("Fields whose functions the ranks cut at different places")
    {
        // A pair one way only, a field alone in its rows, and a field that
        // no row is paired with but its own
        const Fields<2> fields{space(0), space(2), space(1)};
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(mixed_pattern_is_exact<2>(
            fields, elements, {{1, 2}, {0, 1}, {2, 2}, {1, 0}}, pattern));

        // A field without a pair has rows without nonzeros
        REQUIRE(mixed_pattern_is_exact<2>(fields, elements, {{0, 2}, {0, 0}},
                                          pattern));
    }

    SECTION("One element per rank in one direction")
    {
        // Degrees 3 and 2, whose functions span several ranks
        const Fields<1> fields = divergence_conforming<1>({uniform(2, size)});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(mixed_pattern_is_exact<1>(
            fields, elements, {{0, 0}, {0, 1}, {1, 0}, {1, 1}}, pattern));
    }
}

TEST_CASE("A row added whole to a block of a matrix of several fields gives "
          "its values to the functions of that block that share an element "
          "with its own, whatever the pattern of the matrix",
          "[matrix]")
{
    const int size = num_ranks();
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("A velocity and a pressure in two directions")
    {
        const Fields<2> fields = divergence_conforming<2>(space(0));
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(mixed_rows_match_petsc<2>(
            fields, elements, all_but_last_with_itself(3), "aij", pattern));
        REQUIRE(mixed_rows_match_petsc<2>(
            fields, elements, each_with_itself_and_last(3), "aij", pattern));
    }

    SECTION("A velocity and a pressure in three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const Fields<3> fields = divergence_conforming<3>(
            {KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
             KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
             KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})});
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(mixed_rows_match_petsc<3>(
            fields, elements, each_with_itself_and_last(4), "aij", pattern));
    }

    SECTION("Fields whose functions the ranks cut at different places")
    {
        const Fields<2> fields{space(0), space(2), space(1)};
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(mixed_rows_match_petsc<2>(fields, elements,
                                          {{1, 2}, {0, 1}, {2, 2}, {1, 0}},
                                          "aij", pattern));

        // A field without a pair, between two that have some: its rows
        // have no piece
        REQUIRE(mixed_rows_match_petsc<2>(
            fields, elements, {{0, 0}, {2, 0}, {2, 2}}, "aij", pattern));
    }

    SECTION("One element per rank in one direction")
    {
        // Degrees 3 and 2, whose functions span several ranks
        const Fields<1> fields = divergence_conforming<1>({uniform(2, size)});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(mixed_rows_match_petsc<1>(fields, elements,
                                          {{0, 0}, {0, 1}, {1, 0}, {1, 1}},
                                          "aij", pattern));
    }

    SECTION("In a matrix of another type, through PETSc")
    {
        const Fields<2> fields{space(0), space(2), space(1)};
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(mixed_rows_match_petsc<2>(fields, elements,
                                          {{1, 2}, {0, 1}, {2, 2}, {1, 0}},
                                          "baij", pattern));
    }
}

TEST_CASE("A matrix gives the blocks that it has, and refuses the others",
          "[matrix]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The pairs and the blocks are replicated data, so every rank throws
    // alike
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const MixedFunctionSpace<2> mixed({space(0), space(2), space(1)}, elements);

    SECTION("Pairs that a space of three fields cannot have")
    {
        REQUIRE_THROWS_AS(Matrix(mixed, Pairs{{0, 0}, {0, 3}}),
                          std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(mixed, Pairs{{3, 0}}), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(mixed, Pairs{{-1, 0}}), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(mixed, Pairs{{1, 1}, {0, -1}}),
                          std::invalid_argument);
    }

    SECTION("A pair listed twice")
    {
        REQUIRE_THROWS_AS(Matrix(mixed, Pairs{{0, 1}, {1, 0}, {0, 1}}),
                          std::invalid_argument);
    }

    SECTION("The blocks of a matrix of several fields")
    {
        Matrix matrix(mixed, Pairs{{2, 2}, {0, 1}});

        // A block has the sizes of its two fields
        REQUIRE(matrix.block(0, 1).num_rows()
                == mixed.field(0).index_map().num_global());
        REQUIRE(matrix.block(0, 1).num_columns()
                == mixed.field(1).index_map().num_global());
        REQUIRE(matrix.block(2, 2).num_rows()
                == mixed.field(2).index_map().num_global());

        // A pair gives no block to the same fields the other way
        REQUIRE_THROWS_AS(matrix.block(1, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(matrix.block(0, 0), std::invalid_argument);
        REQUIRE_THROWS_AS(matrix.block(0, 3), std::invalid_argument);
        REQUIRE_THROWS_AS(matrix.block(-1, 1), std::invalid_argument);

        // A matrix of several blocks is not taken for one of them
        REQUIRE_THROWS_AS(MatrixBlock(matrix), std::invalid_argument);
    }

    SECTION("A matrix of several fields with one block, or with none")
    {
        Matrix single(mixed, Pairs{{1, 2}});
        Matrix empty(mixed, Pairs{});

        REQUIRE(MatrixBlock(single).num_rows()
                == mixed.field(1).index_map().num_global());
        REQUIRE(MatrixBlock(single).num_columns()
                == mixed.field(2).index_map().num_global());
        REQUIRE_THROWS_AS(MatrixBlock(empty), std::invalid_argument);
        REQUIRE_THROWS_AS(empty.block(0, 0), std::invalid_argument);
    }

    SECTION("The block of a matrix of two spaces")
    {
        const FunctionSpace<2> rows(space(1), elements);
        const FunctionSpace<2> columns(space(0), elements);

        Matrix matrix(rows, columns);

        REQUIRE(matrix.block(0, 0).num_rows() == rows.index_map().num_global());
        REQUIRE(MatrixBlock(matrix).num_columns()
                == columns.index_map().num_global());
        REQUIRE_THROWS_AS(matrix.block(0, 1), std::invalid_argument);
        REQUIRE_THROWS_AS(matrix.block(1, 0), std::invalid_argument);
    }
}

TEST_CASE("The matrix of two spaces on other elements is refused", "[matrix]")
{
    const int size = num_ranks();

    // The spaces are compared through replicated data, so every rank throws
    // alike, before anything of PETSc is created

    SECTION("With other breakpoints")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // Degrees 2 and 1 on 5 x 3 elements, and the same number of elements
        // and of functions with a breakpoint moved in one direction: 1.5 to
        // 2.0 in direction 0, or 0.25 to 0.5 in direction 1
        const auto [knots_0, knots_1] = space(0);
        const KnotVector moved_0(
            2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0});
        const KnotVector moved_1(1, {-1.0, -1.0, 0.0, 0.5, 2.0, 2.0});

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));
        const FunctionSpace<2> rows({knots_0, knots_1}, elements);
        const FunctionSpace<2> moved_in_0({moved_0, knots_1}, elements);
        const FunctionSpace<2> moved_in_1({knots_0, moved_1}, elements);

        REQUIRE_THROWS_AS(Matrix(rows, moved_in_0), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(rows, moved_in_1), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(moved_in_0, rows), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(moved_in_1, rows), std::invalid_argument);
    }

    SECTION("With another grid of ranks")
    {
        // Two grids of ranks on the same 5 x 4 elements, for each number of
        // ranks that has more than one
        using RankGrid = CartesianPartition<2>::MultiIndex;
        const std::map<int, std::pair<RankGrid, RankGrid>> grid_pairs{
            {2, {RankGrid{2, 1}, RankGrid{1, 2}}},
            {3, {RankGrid{3, 1}, RankGrid{1, 3}}},
            {4, {RankGrid{2, 2}, RankGrid{4, 1}}},
            {8, {RankGrid{4, 2}, RankGrid{2, 4}}}};

        if (!grid_pairs.contains(size)) {
            SKIP("Written for 2 to 4 and for 8 ranks");
        }

        // Degrees 2 and 1, the same in both spaces
        const std::array<KnotVector, 2> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0})};

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 4},
                                             grid_pairs.at(size).first);
        const CartesianPartition<2> other_elements(MPI_COMM_WORLD, {5, 4},
                                                   grid_pairs.at(size).second);
        const FunctionSpace<2> rows(knots, elements);
        const FunctionSpace<2> columns(knots, other_elements);

        REQUIRE_THROWS_AS(Matrix(rows, columns), std::invalid_argument);
        REQUIRE_THROWS_AS(Matrix(columns, rows), std::invalid_argument);
    }
}

TEST_CASE("Matrices are assembled into the pattern", "[matrix]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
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
                                         grids.at(size));
    const FunctionSpace<2> rows({row_knots_0, row_knots_1}, elements);
    const FunctionSpace<2> columns({column_knots_0, column_knots_1}, elements);

    // Functions that the rank owns in each space, in global order
    const CartesianPartition<2>::Box owned_rows =
        owned_functions<2>({row_knots_0, row_knots_1}, elements);
    const CartesianPartition<2>::Box owned_columns =
        owned_functions<2>({column_knots_0, column_knots_1}, elements);

    // The matrix takes values only in the nonzeros of its pattern: any
    // other would abort
    Matrix matrix(rows, columns);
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

            // Block of the element, with a row per function of the rows
            // and a column per function of the columns
            scaled.noalias() = row_values * weights.asDiagonal();
            block.noalias() = scaled * column_values.transpose();

            // The elements of the rank are numbered in this order
            const std::span<const std::int32_t> row_dofs =
                rows.dofs_on(element);
            const std::span<const std::int32_t> column_dofs =
                columns.dofs_on(element);
            ++element;

            MatrixBlock(matrix).add(row_dofs, column_dofs, block);
        }
    }

    // The values added to the rows of other ranks reach them here
    matrix.finalize();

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

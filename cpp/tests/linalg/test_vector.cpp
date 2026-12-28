/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/dof_map.hpp>
#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscvec.h>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::divergence_conforming;
using iguanax::DofMap;
using iguanax::FunctionPartition;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::MixedFunctionSpace;
using iguanax::Quadrature;
using iguanax::TensorBSpline;
using iguanax::Vector;
using iguanax::VectorBlock;

namespace
{

/// @brief Round-off allowed in an integral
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

/// @brief Knot vectors of a space on 5 x 3 elements of different lengths:
///        degree 2 with a double knot in direction 0, and degree 1 in
///        direction 1
std::array<KnotVector, 2> space()
{
    return {
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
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

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Whether every local index of the calling rank holds the value
///        scale g + shift of its global index g
bool local_values_match(const Vector& vector,
                        const IndexMap& map,
                        double scale,
                        double shift)
{
    const std::span<const std::int64_t> global = map.local_to_global();
    const std::span<const double> local = vector.local_values();

    bool match = local.size() == global.size();

    for (std::size_t l = 0; match && l < global.size(); ++l) {
        match = local[l] == scale * static_cast<double>(global[l]) + shift;
    }

    return match;
}

/// @brief Whether every local index of the calling rank holds the value of
///        its global index, after the owners set the value
///        scale g + shift at every global index g and the ghosts are updated
bool ghosts_match_owners(Vector& vector,
                         const IndexMap& map,
                         double scale,
                         double shift)
{
    const std::array<std::int64_t, 2> range = map.owned_range();

    PetscScalar* owned = nullptr;
    check(VecGetArray(vector.vec(), &owned));

    for (std::int32_t n = 0; n < map.num_owned(); ++n) {
        owned[n] = scale * static_cast<double>(range[0] + n) + shift;
    }

    check(VecRestoreArray(vector.vec(), &owned));

    vector.update_ghosts();

    return local_values_match(vector, map, scale, shift);
}

/// @brief Whether every function that the calling rank owns holds a
///        multiple of the number of elements of its support, the product of
///        those of its directions
bool counts_elements(const Vector& vector,
                     const FunctionPartition<2>& functions,
                     const std::array<KnotVector, 2>& knots,
                     double multiple)
{
    const auto [begin, end] = functions.owned_box();

    const PetscScalar* owned = nullptr;
    check(VecGetArrayRead(vector.vec(), &owned));

    bool match = true;
    std::size_t n = 0;

    // Loop over the functions i_1 of direction 1 that the rank owns
    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        const int num_1 =
            knots[1].last_element(i_1) - knots[1].first_element(i_1) + 1;

        // Loop over the functions i_0 of direction 0 that the rank owns
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            const int num_0 =
                knots[0].last_element(i_0) - knots[0].first_element(i_0) + 1;

            match = match && owned[n] == multiple * (num_0 * num_1);
            ++n;
        }
    }

    check(VecRestoreArrayRead(vector.vec(), &owned));

    return match;
}

/// @brief Whether every function that the calling rank owns holds the
///        number of times that an element of its support is the one just
///        after those of a rank across a face: once for each direction along
///        which the element before it belongs to another rank
bool counts_layers(const Vector& vector,
                   const FunctionPartition<2>& functions,
                   const std::array<KnotVector, 2>& knots,
                   const CartesianPartition<2>& elements)
{
    const auto [begin, end] = functions.owned_box();

    const PetscScalar* owned = nullptr;
    check(VecGetArrayRead(vector.vec(), &owned));

    bool match = true;
    std::size_t n = 0;

    // Loop over the functions i_1 of direction 1 that the rank owns
    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        const int first_1 = knots[1].first_element(i_1);
        const int last_1 = knots[1].last_element(i_1);

        // Loop over the functions i_0 of direction 0 that the rank owns
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            const int first_0 = knots[0].first_element(i_0);
            const int last_0 = knots[0].last_element(i_0);
            int expected = 0;

            // Loop over the elements e_1 of the support along direction 1
            for (int e_1 = first_1; e_1 <= last_1; ++e_1) {
                // Loop over the elements e_0 of the support along direction 0
                for (int e_0 = first_0; e_0 <= last_0; ++e_0) {
                    const int owner = elements.owner({e_0, e_1});

                    if (e_0 > 0 && elements.owner({e_0 - 1, e_1}) != owner) {
                        ++expected;
                    }

                    if (e_1 > 0 && elements.owner({e_0, e_1 - 1}) != owner) {
                        ++expected;
                    }
                }
            }

            match = match && owned[n] == expected;
            ++n;
        }
    }

    check(VecRestoreArrayRead(vector.vec(), &owned));

    return match;
}

/// @brief Whether the values added to the block of each field of the vector
///        of a space of several land at the functions of that field, and
///        nowhere else. For each field, every rank adds a value that tells
///        the field to each function of each of its elements, some of which
///        belong to other ranks: to the block of the field in a vector of
///        the space, in a duplicate of it, and to the vector of the field
///        alone. The values that a rank owns of the field are those of the
///        field alone, where the space puts its functions: after those that
///        the rank owns of the fields before. The values of the other
///        fields stay zero
template<int d>
bool blocks_match_fields(const std::vector<std::array<KnotVector, d>>& fields,
                         const CartesianPartition<d>& elements)
{
    const MixedFunctionSpace<d> mixed(fields, elements);
    const int num_fields = mixed.num_fields();

    bool match = true;

    // Loop over the fields f
    for (int f = 0; f < num_fields; ++f) {
        const FunctionSpace<d>& field = mixed.field(f);

        Vector of_all(mixed);
        Vector duplicate = of_all.duplicate();
        Vector alone(field.index_map());

        Eigen::VectorXd values;

        // Loop over the elements e of the rank
        for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
            const std::span<const std::int32_t> dofs = field.dofs_on(e);

            values.setConstant(std::ssize(dofs), f + 1.0);

            of_all.block(f).add(dofs, values);
            duplicate.block(f).add(dofs, values);
            VectorBlock(alone).add(dofs, values);
        }

        of_all.finalize();
        duplicate.finalize();
        alone.finalize();

        match =
            match
            && of_all.block(f).num_global() == field.index_map().num_global()
            && duplicate.block(f).num_global()
                   == field.index_map().num_global();

        const PetscScalar* held = nullptr;
        const PetscScalar* held_by_duplicate = nullptr;
        const PetscScalar* expected = nullptr;
        check(VecGetArrayRead(of_all.vec(), &held));
        check(VecGetArrayRead(duplicate.vec(), &held_by_duplicate));
        check(VecGetArrayRead(alone.vec(), &expected));

        // Place of the values that the rank owns of each field
        std::int32_t first_owned = 0;

        // Loop over the fields g
        for (int g = 0; g < num_fields; ++g) {
            const std::int32_t num_owned =
                mixed.field(g).index_map().num_owned();

            // Loop over the functions r of field g that the rank owns
            for (std::int32_t r = 0; r < num_owned; ++r) {
                const double value = (g == f) ? expected[r] : 0.0;

                match = match && (g != f || value >= f + 1.0)
                        && held[first_owned + r] == value
                        && held_by_duplicate[first_owned + r] == value;
            }

            first_owned += num_owned;
        }

        check(VecRestoreArrayRead(alone.vec(), &expected));
        check(VecRestoreArrayRead(duplicate.vec(), &held_by_duplicate));
        check(VecRestoreArrayRead(of_all.vec(), &held));
    }

    return on_every_rank(match);
}

} // namespace

TEST_CASE("The ghosts of a vector receive the values of their owners",
          "[vector]")
{
    const int size = num_ranks();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    SECTION("The functions of a space in two directions")
    {
        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));
        const IndexMap map =
            FunctionPartition<2>(space(), elements).index_map();

        Vector vector(map);

        // Every value is zero until the owners set theirs
        vector.update_ghosts();

        const std::span<const double> local = vector.local_values();

        REQUIRE(on_every_rank(std::ssize(local) == map.num_local()
                              && std::ranges::count(local, 0.0)
                                     == std::ssize(local)));

        // The values of the owners, and those they hold after changing them
        REQUIRE(on_every_rank(ghosts_match_owners(vector, map, 1.0, 0.0)));
        REQUIRE(on_every_rank(ghosts_match_owners(vector, map, -2.0, 0.5)));
    }

    SECTION("Every rank but the first owns nothing")
    {
        // Rank 0 owns the three indices. Every other rank holds the last
        // and the first of them as ghosts, in that order
        const std::int64_t first = (rank == 0) ? 0 : 3;
        std::vector<std::int64_t> global{2, 0};

        if (rank == 0) {
            global = {0, 1, 2};
        }

        const IndexMap map(MPI_COMM_WORLD, 3, {first, 3}, global);

        Vector vector(map);

        REQUIRE(on_every_rank(ghosts_match_owners(vector, map, 1.0, 0.0)));
        REQUIRE(on_every_rank(ghosts_match_owners(vector, map, -2.0, 0.5)));
    }
}

TEST_CASE("A duplicate has the layout of its vector and values of its own",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const IndexMap map = FunctionPartition<2>(space(), elements).index_map();

    auto original = std::make_unique<Vector>(map);

    REQUIRE(on_every_rank(ghosts_match_owners(*original, map, 1.0, 0.0)));

    // Zero, whatever the values of the original
    Vector duplicate = original->duplicate();
    duplicate.update_ghosts();

    REQUIRE(on_every_rank(local_values_match(duplicate, map, 0.0, 0.0)));

    // Values of its own, which leave those of the original as they were
    REQUIRE(on_every_rank(ghosts_match_owners(duplicate, map, -2.0, 0.5)));

    original->update_ghosts();

    REQUIRE(on_every_rank(local_values_match(*original, map, 1.0, 0.0)));

    // Both take values by local index. With a one added at every local
    // index of every rank, each value counts the ranks that hold it
    std::vector<std::int32_t> indices(map.num_local());
    const Eigen::VectorXd ones = Eigen::VectorXd::Ones(map.num_local());

    for (std::size_t l = 0; l < indices.size(); ++l) {
        indices[l] = static_cast<std::int32_t>(l);
    }

    check(VecZeroEntries(original->vec()));
    check(VecZeroEntries(duplicate.vec()));

    VectorBlock(*original).add(indices, ones);
    VectorBlock(duplicate).add(indices, ones);
    original->finalize();
    duplicate.finalize();

    PetscBool equal = PETSC_FALSE;
    PetscScalar sum = 0.0;
    check(VecEqual(original->vec(), duplicate.vec(), &equal));
    check(VecSum(duplicate.vec(), &sum));

    std::int64_t num_held = map.num_local();
    MPI_Allreduce(MPI_IN_PLACE, &num_held, 1, MPI_INT64_T, MPI_SUM,
                  MPI_COMM_WORLD);

    REQUIRE(equal == PETSC_TRUE);
    REQUIRE(sum == static_cast<double>(num_held));

    // The duplicate outlives the original, whose star forest it holds
    original.reset();

    REQUIRE(on_every_rank(ghosts_match_owners(duplicate, map, 3.0, -1.0)));
}

TEST_CASE("A vector is assembled from the contributions of the elements",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const auto [knots_0, knots_1] = space();
    const TensorBSpline<2> basis({BSpline(knots_0), BSpline(knots_1)});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const DofMap<2> dof_map({knots_0, knots_1}, elements);

    Vector load(dof_map.index_map());

    // 2 points per direction integrate the functions, of degrees 2 and 1,
    // exactly
    const Quadrature<2> quadrature({GaussLegendre(2), GaussLegendre(2)});
    const Quadrature<1> quadrature_0({quadrature.rule(0)});
    const Quadrature<1> quadrature_1({quadrature.rule(1)});

    const std::span<const double> t_0 = knots_0.knots();
    const std::span<const double> t_1 = knots_1.knots();
    const auto [first, last] = elements.owned_box();

    Eigen::MatrixXd points_0, points_1, points;
    Eigen::VectorXd weights_0, weights_1, weights;
    TensorBSpline<2>::Factors factors;
    Eigen::MatrixXd values;
    Eigen::VectorXd contributions;
    std::int32_t element = 0;

    // Every rank integrates its own elements. Loop over the elements e_1
    for (int e_1 = first[1]; e_1 < last[1]; ++e_1) {
        const double a_1 = t_1[knots_1.element_span(e_1)];
        const double b_1 = t_1[knots_1.element_span(e_1) + 1];

        // Loop over the elements e_0 of direction 0
        for (int e_0 = first[0]; e_0 < last[0]; ++e_0) {
            const double a_0 = t_0[knots_0.element_span(e_0)];
            const double b_0 = t_0[knots_0.element_span(e_0) + 1];

            quadrature_0.map_to({a_0}, {b_0}, points_0, weights_0);
            quadrature_1.map_to({a_1}, {b_1}, points_1, weights_1);
            quadrature.map_to({a_0, a_1}, {b_0, b_1}, points, weights);

            const std::span<const double> u_0(points_0.data(), 2);
            const std::span<const double> u_1(points_1.data(), 2);

            basis.evaluate_on({e_0, e_1}, {u_0, u_1}, factors, values);

            // Integral over the element of each function active on it
            contributions.noalias() = values * weights;

            // The elements of the rank are numbered in this order. Some of
            // their functions belong to other ranks
            VectorBlock(load).add(dof_map.dofs_on(element), contributions);
            ++element;
        }
    }

    // The values added to the functions of other ranks reach them here
    load.finalize();

    // Functions that the rank owns, in the order of their global indices: in
    // each direction, from the first one active on its first element to the
    // first one of the next range of elements
    std::array<int, 2> begin;
    std::array<int, 2> end;

    for (int k = 0; k < 2; ++k) {
        const KnotVector& knots = (k == 0) ? knots_0 : knots_1;
        const bool last_range = last[k] == knots.num_elements();

        begin[k] = knots.first_active(first[k]);
        end[k] =
            last_range ? knots.num_functions() : knots.first_active(last[k]);
    }

    // Every value is the integral of its function, the product of those of
    // its directions
    const std::vector<double> integrals_0 = integrals(knots_0);
    const std::vector<double> integrals_1 = integrals(knots_1);

    const PetscScalar* owned = nullptr;
    check(VecGetArrayRead(load.vec(), &owned));

    double error = 0.0;
    std::size_t n = 0;

    // Loop over the functions i_1 of direction 1 that the rank owns
    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        // Loop over the functions i_0 of direction 0 that the rank owns
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            const double exact = integrals_0[i_0] * integrals_1[i_1];

            error = std::max(error, std::abs(owned[n] - exact));
            ++n;
        }
    }

    check(VecRestoreArrayRead(load.vec(), &owned));

    MPI_Allreduce(MPI_IN_PLACE, &error, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    REQUIRE(error < tolerance);
}

TEST_CASE("Ones added on every element count the elements of each function",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 2> knots = space();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const DofMap<2> dof_map(knots, elements);
    const FunctionPartition<2> functions(knots, elements);

    Vector counts(dof_map.index_map());

    const auto [first, last] = elements.owned_box();
    const std::int32_t num_elements =
        (last[0] - first[0]) * (last[1] - first[1]);

    Eigen::VectorXd ones;

    // Every rank adds one to each function of each of its elements, some
    // of which belong to other ranks
    for (std::int32_t e = 0; e < num_elements; ++e) {
        const std::span<const std::int32_t> dofs = dof_map.dofs_on(e);

        ones.setOnes(std::ssize(dofs));
        VectorBlock(counts).add(dofs, ones);
    }

    // Nothing reaches the PETSc vector before it is finalized
    PetscReal largest = 0.0;
    check(VecNorm(counts.vec(), NORM_INFINITY, &largest));

    REQUIRE(largest == 0.0);

    counts.finalize();

    REQUIRE(on_every_rank(counts_elements(counts, functions, knots, 1.0)));

    // Added once more, the ones add to what the vector holds
    for (std::int32_t e = 0; e < num_elements; ++e) {
        const std::span<const std::int32_t> dofs = dof_map.dofs_on(e);

        ones.setOnes(std::ssize(dofs));
        VectorBlock(counts).add(dofs, ones);
    }

    counts.finalize();

    REQUIRE(on_every_rank(counts_elements(counts, functions, knots, 2.0)));

    // Nothing is kept from one time to the next
    counts.finalize();

    REQUIRE(on_every_rank(counts_elements(counts, functions, knots, 2.0)));

    // A vector to which no rank added stays zero
    Vector untouched = counts.duplicate();
    untouched.finalize();
    check(VecNorm(untouched.vec(), NORM_INFINITY, &largest));

    REQUIRE(largest == 0.0);
}

TEST_CASE("Ones added on the elements just after those of a rank reach the "
          "functions of those elements",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 2> knots = space();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const DofMap<2> dof_map(knots, elements);
    const FunctionPartition<2> functions(knots, elements);

    Vector counts(dof_map.index_map());

    // After the elements of the rank comes, for each direction where the
    // grid goes on, the layer of elements one past its box
    const auto [first, last] = elements.owned_box();
    const std::int32_t num_owned = elements.num_owned();
    std::int32_t num_elements = num_owned;

    for (int k = 0; k < 2; ++k) {
        if (last[k] < elements.num_elements(k)) {
            num_elements += num_owned / (last[k] - first[k]);
        }
    }

    Eigen::VectorXd ones;

    // Every rank adds one to each function of each element just after its
    // own, which another rank owns
    for (std::int32_t e = num_owned; e < num_elements; ++e) {
        const std::span<const std::int32_t> dofs = dof_map.dofs_on(e);

        ones.setOnes(std::ssize(dofs));
        VectorBlock(counts).add(dofs, ones);
    }

    counts.finalize();

    REQUIRE(on_every_rank(counts_layers(counts, functions, knots, elements)));
}

TEST_CASE("The values added to a block of the vector of several fields land "
          "at the functions of its field",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("A velocity and a pressure in two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(blocks_match_fields<2>(divergence_conforming<2>(space()),
                                       elements));
    }

    SECTION("A velocity and a pressure in three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {2, 1, 2}},
            {8, {2, 2, 2}}};
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(blocks_match_fields<3>(
            divergence_conforming<3>(
                {KnotVector(2,
                            {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
                 KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
                 KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})}),
            elements));
    }

    SECTION("One element per rank in one direction")
    {
        // Degrees 3 and 2, whose functions span several ranks
        std::vector<double> knots(3, 0.0);

        for (int e = 1; e < size; ++e) {
            knots.push_back(static_cast<double>(e));
        }

        knots.insert(knots.end(), 3, static_cast<double>(size));

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(blocks_match_fields<1>(
            divergence_conforming<1>({KnotVector(2, knots)}), elements));
    }
}

TEST_CASE("A vector gives the blocks that it has, and refuses the others",
          "[vector]")
{
    const int size = num_ranks();

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The blocks are replicated data, so every rank throws alike
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));

    SECTION("The vector of a space of three fields")
    {
        const MixedFunctionSpace<2> mixed(divergence_conforming<2>(space()),
                                          elements);

        Vector vector(mixed);
        Vector duplicate = vector.duplicate();

        REQUIRE(vector.block(0).num_global()
                == mixed.field(0).index_map().num_global());
        REQUIRE(vector.block(2).num_global()
                == mixed.field(2).index_map().num_global());
        REQUIRE(duplicate.block(1).num_global()
                == mixed.field(1).index_map().num_global());

        REQUIRE_THROWS_AS(vector.block(3), std::invalid_argument);
        REQUIRE_THROWS_AS(vector.block(-1), std::invalid_argument);
        REQUIRE_THROWS_AS(duplicate.block(3), std::invalid_argument);

        // A vector of several blocks is not taken for one of them
        REQUIRE_THROWS_AS(VectorBlock(vector), std::invalid_argument);
        REQUIRE_THROWS_AS(VectorBlock(duplicate), std::invalid_argument);
    }

    SECTION("The vector of a space of one field")
    {
        const MixedFunctionSpace<2> mixed({space()}, elements);

        Vector vector(mixed);

        REQUIRE(VectorBlock(vector).num_global()
                == mixed.index_map().num_global());
        REQUIRE_THROWS_AS(vector.block(1), std::invalid_argument);
    }

    SECTION("The vector of an index map")
    {
        const IndexMap map =
            FunctionPartition<2>(space(), elements).index_map();

        Vector vector(map);

        REQUIRE(vector.block(0).num_global() == map.num_global());
        REQUIRE(VectorBlock(vector).num_global() == map.num_global());
        REQUIRE_THROWS_AS(vector.block(1), std::invalid_argument);
        REQUIRE_THROWS_AS(vector.block(-1), std::invalid_argument);
    }
}

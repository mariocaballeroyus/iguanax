/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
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
using iguanax::FunctionPartition;
using iguanax::FunctionSpace;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::MixedFunctionSpace;
using iguanax::TensorBSpline;
using iguanax::Vector;
using iguanax::VectorBlock;

namespace
{

/// @brief Round-off allowed in the value of a function
constexpr double tolerance = 1e-13;

/// @brief Knot vectors of every field of a mixed space
template<int d> using Fields = std::vector<std::array<KnotVector, d>>;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Place of the calling rank in the communicator of the tests
int this_rank()
{
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    return rank;
}

/// @brief Stops every rank when a PETSc call fails
void check(PetscErrorCode code)
{
    PetscCallAbort(MPI_COMM_WORLD, code);
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief A grid of ranks on 4 x 3 x 2 elements for each number of ranks
///        the tests run on
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief Knot vectors of a pressure on 5 x 3 elements of different lengths,
///        of degree 2 with a double knot and of degree 1
std::array<KnotVector, 2> pressure_2d()
{
    return {
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
        KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
}

/// @brief Knot vector of a degree on a number of elements of length one
KnotVector uniform(int degree, int num_elements)
{
    std::vector<double> knots(degree + 1, 0.0);

    for (int e = 1; e < num_elements; ++e) {
        knots.push_back(static_cast<double>(e));
    }

    knots.insert(knots.end(), degree + 1, static_cast<double>(num_elements));

    return KnotVector(degree, knots);
}

/// @brief Index in each direction of an entry of a grid, from its index with
///        direction 0 fastest
template<int d>
std::array<int, d> multi_index(int index, const std::array<int, d>& sizes)
{
    std::array<int, d> entry;

    for (int k = 0; k < d; ++k) {
        entry[k] = index % sizes[k];
        index /= sizes[k];
    }

    return entry;
}

/// @brief A function of a field as the tests find it from the knot vectors
///        and the partition of the elements alone
template<int d> struct Function
{
    /// @brief Index in each direction
    std::array<int, d> index;

    /// @brief Global index among the functions of its field
    std::int64_t of_field;

    /// @brief Global index among the functions of all the fields
    std::int64_t of_all;

    /// @brief Rank that owns it: that of the last element of its support
    int owner;

    /// @brief Whether the calling rank holds it: in each direction it is
    ///        active on an element of the rank or on the one just after them
    bool is_local;
};

/// @brief Every function of every field, with direction 0 fastest, numbered
///        one by one: the ranks in order, on each rank the fields in order,
///        and in each field the functions that the rank owns
template<int d>
std::vector<std::vector<Function<d>>> functions_of(
    const Fields<d>& fields, const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    std::vector<std::vector<Function<d>>> functions(fields.size());

    // Loop over the fields f
    for (std::size_t f = 0; f < fields.size(); ++f) {
        std::array<int, d> functions_in;
        int num_functions = 1;

        for (int k = 0; k < d; ++k) {
            functions_in[k] = fields[f][k].num_functions();
            num_functions *= functions_in[k];
        }

        // Loop over the functions i of the field
        for (int i = 0; i < num_functions; ++i) {
            Function<d> function;
            function.index = multi_index<d>(i, functions_in);
            function.is_local = true;

            std::array<int, d> last;

            // Loop over the directions k
            for (int k = 0; k < d; ++k) {
                const KnotVector& knots = fields[f][k];
                const int first = knots.first_element(function.index[k]);

                // In each direction the rank holds the functions active on
                // its elements or on the one just after them, which lies
                // past the grid where the box ends it
                last[k] = knots.last_element(function.index[k]);
                function.is_local =
                    function.is_local && first <= end[k] && last[k] >= begin[k];
            }

            function.owner = elements.owner(last);
            functions[f].push_back(function);
        }
    }

    std::vector<std::int64_t> next_of_field(fields.size(), 0);
    std::int64_t next = 0;

    // Loop over the ranks
    for (int rank = 0; rank < num_ranks(); ++rank) {
        // Loop over the fields f
        for (std::size_t f = 0; f < fields.size(); ++f) {
            // Loop over the functions of the field that the rank owns
            for (Function<d>& function : functions[f]) {
                if (function.owner == rank) {
                    function.of_field = next_of_field[f]++;
                    function.of_all = next++;
                }
            }
        }
    }

    return functions;
}

/// @brief Whether each field of a mixed space has the knots given for it, and
///        the numbering of its functions alone
template<int d>
bool fields_match(const MixedFunctionSpace<d>& space,
                  const Fields<d>& fields,
                  const CartesianPartition<d>& elements)
{
    // The same on every rank, which all build the partitions below
    if (space.num_fields() != static_cast<int>(fields.size())) {
        return false;
    }

    bool match = true;

    // Loop over the fields f
    for (int f = 0; f < space.num_fields(); ++f) {
        const std::array<KnotVector, d>& knots = fields[f];
        const IndexMap expected =
            FunctionPartition<d>(knots, elements).index_map();
        const IndexMap& map = space.field(f).index_map();

        match = match && map.num_global() == expected.num_global()
                && map.owned_range() == expected.owned_range()
                && std::ranges::equal(map.local_to_global(),
                                      expected.local_to_global());

        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            const KnotVector& of_field =
                space.field(f).basis().bspline(k).knot_vector();

            match = match && of_field.degree() == knots[k].degree()
                    && std::ranges::equal(of_field.knots(), knots[k].knots());
        }
    }

    return match;
}

/// @brief Whether an index map numbers the functions of every field as they
///        are numbered one by one: their number, the block of the calling
///        rank, and the global index of each function that it holds, field
///        after field and with direction 0 fastest
template<int d>
bool numbering_matches(const IndexMap& map,
                       const std::vector<std::vector<Function<d>>>& functions)
{
    const int rank = this_rank();
    const std::span<const std::int64_t> global = map.local_to_global();

    std::int64_t num_global = 0;
    std::int64_t num_before = 0;
    std::int64_t num_owned = 0;
    std::size_t l = 0;
    bool match = true;

    // Loop over the fields
    for (const std::vector<Function<d>>& field : functions) {
        // Loop over the functions of the field
        for (const Function<d>& function : field) {
            ++num_global;
            num_before += function.owner < rank ? 1 : 0;
            num_owned += function.owner == rank ? 1 : 0;

            if (function.is_local) {
                match =
                    match && l < global.size() && global[l] == function.of_all;
                ++l;
            }
        }
    }

    return match && l == global.size() && map.num_global() == num_global
           && map.owned_range()
                  == std::array<std::int64_t, 2>{num_before,
                                                 num_before + num_owned};
}

/// @brief Whether the shifts of a mixed space take every function of every
///        field, also those that the calling rank does not hold, from its
///        index in its field to its index among all the fields, as they are
///        numbered one by one
template<int d>
bool shifts_match(const MixedFunctionSpace<d>& space,
                  const std::vector<std::vector<Function<d>>>& functions)
{
    bool match = true;

    // Loop over the fields f
    for (std::size_t f = 0; f < functions.size(); ++f) {
        const std::span<const std::int64_t> shifts =
            space.shifts_of(static_cast<int>(f));

        match = match && std::ssize(shifts) == num_ranks();

        // Loop over the functions of the field
        for (const Function<d>& function : functions[f]) {
            match = match
                    && function.of_field + shifts[function.owner]
                           == function.of_all;
        }
    }

    return match;
}

/// @brief Writes a value for each function that the calling rank owns, at
///        its place in the block of the rank, and brings those of the ghosts
template<int d>
void fill(Vector& vector,
          const IndexMap& map,
          const std::vector<std::vector<Function<d>>>& functions,
          const std::function<double(std::size_t, const Function<d>&)>& value)
{
    const int rank = this_rank();
    PetscScalar* owned = nullptr;
    check(VecGetArray(vector.vec(), &owned));

    // Loop over the fields f
    for (std::size_t f = 0; f < functions.size(); ++f) {
        // Loop over the functions of the field that the rank owns
        for (const Function<d>& function : functions[f]) {
            if (function.owner == rank) {
                owned[function.of_all - map.owned_range()[0]] =
                    value(f, function);
            }
        }
    }

    check(VecRestoreArray(vector.vec(), &owned));
    vector.update_ghosts();
}

/// @brief Whether every function that a rank holds, owned or ghost, receives
///        the field and the index in it that its owner writes
template<int d>
bool ghosts_match_owners(const IndexMap& map,
                         const std::vector<std::vector<Function<d>>>& functions)
{
    const std::size_t num_fields = functions.size();
    const auto code = [num_fields](std::size_t f, const Function<d>& function) {
        return static_cast<double>(f + num_fields * function.of_field);
    };

    Vector vector(map);
    fill<d>(vector, map, functions, code);

    const std::span<const double> local = vector.local_values();
    std::size_t l = 0;
    bool match = true;

    // Loop over the fields f
    for (std::size_t f = 0; f < num_fields; ++f) {
        // Loop over the functions of the field that the rank holds
        for (const Function<d>& function : functions[f]) {
            if (function.is_local) {
                match = match && local[l] == code(f, function);
                ++l;
            }
        }
    }

    return match;
}

/// @brief Univariate bases of some knot vectors
template<int d>
std::array<BSpline, d> bases_of(const std::array<KnotVector, d>& knots)
{
    if constexpr (d == 1) {
        return {BSpline(knots[0])};
    }
    else if constexpr (d == 2) {
        return {BSpline(knots[0]), BSpline(knots[1])};
    }
    else {
        return {BSpline(knots[0]), BSpline(knots[1]), BSpline(knots[2])};
    }
}

/// @brief Largest difference, at a point of every element of the calling
///        rank and of those just after them, between a function of each
///        field read from the local values of one vector, and the same
///        function from its coefficients
template<int d>
double value_error(const MixedFunctionSpace<d>& space,
                   const Fields<d>& fields,
                   const CartesianPartition<d>& elements,
                   const std::vector<std::vector<Function<d>>>& functions)
{
    // A coefficient for each function of each field
    const auto coefficient = [](std::size_t f,
                                const std::array<int, d>& index) {
        double phase = 0.4 + 1.7 * static_cast<double>(f);

        for (int k = 0; k < d; ++k) {
            phase += std::sqrt(k + 2.0) * index[k];
        }

        return std::sin(phase);
    };

    Vector vector(space.index_map());
    fill<d>(vector, space.index_map(), functions,
            [&coefficient](std::size_t f, const Function<d>& function) {
                return coefficient(f, function.index);
            });

    const std::span<const double> local = vector.local_values();
    const auto [begin, end] = elements.owned_box();

    // Boxes of the elements that the rank lists, in order: the one it owns
    // and then, for each direction where the grid goes on, the layer of
    // elements one past it
    std::vector<typename CartesianPartition<d>::Box> boxes{{begin, end}};

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            typename CartesianPartition<d>::Box layer{begin, end};

            layer.begin[k] = end[k];
            layer.end[k] = end[k] + 1;
            boxes.push_back(layer);
        }
    }

    // Place of the point in an element, another one in each direction, so
    // that two directions of the same degree are not taken for each other
    const std::array<double, 3> fractions{0.3, 0.4, 0.15};

    typename TensorBSpline<d>::Factors factors;
    Eigen::MatrixXd values;
    std::size_t offset = 0;
    double error = 0.0;

    // Loop over the fields f, each after the local functions of those before
    for (std::size_t f = 0; f < fields.size(); ++f) {
        const std::array<KnotVector, d>& knots = fields[f];
        const FunctionSpace<d>& field = space.field(static_cast<int>(f));
        const TensorBSpline<d> basis(bases_of<d>(knots));

        // Number of the element among those that the rank lists
        std::int32_t e = 0;

        // Loop over the boxes: the elements of the rank, then each layer
        for (const typename CartesianPartition<d>::Box& box : boxes) {
            std::array<int, d> elements_in;
            int num_in_box = 1;

            for (int k = 0; k < d; ++k) {
                elements_in[k] = box.end[k] - box.begin[k];
                num_in_box *= elements_in[k];
            }

            // Loop over the elements n of the box, with direction 0 fastest
            for (int n = 0; n < num_in_box; ++n) {
                std::array<int, d> element = multi_index<d>(n, elements_in);
                std::array<int, d> active_in;
                std::array<double, d> point;
                typename TensorBSpline<d>::PointGrid grid;

                // Loop over the directions k
                for (int k = 0; k < d; ++k) {
                    element[k] += box.begin[k];
                    active_in[k] = knots[k].num_active();

                    const int span = knots[k].element_span(element[k]);
                    const double start = knots[k].knots()[span];
                    const double end_of_element = knots[k].knots()[span + 1];

                    point[k] = start + fractions[k] * (end_of_element - start);
                    grid[k] = {&point[k], 1};
                }

                basis.evaluate_on(element, grid, factors, values);

                const std::span<const std::int32_t> dofs = field.dofs_on(e);
                double difference = 0.0;

                ++e;

                // Loop over the functions r active on the element
                for (int r = 0; r < values.rows(); ++r) {
                    std::array<int, d> index = multi_index<d>(r, active_in);

                    for (int k = 0; k < d; ++k) {
                        index[k] += knots[k].first_active(element[k]);
                    }

                    difference +=
                        values(r, 0)
                        * (local[offset + dofs[r]] - coefficient(f, index));
                }

                error = std::max(error, std::abs(difference));
            }
        }

        offset += field.index_map().num_local();
    }

    return error;
}

/// @brief Whether adding one for each element and function active on it, as
///        an assembly adds, gives every function the number of elements of
///        its support
template<int d>
bool supports_match(const MixedFunctionSpace<d>& space,
                    const Fields<d>& fields,
                    const CartesianPartition<d>& elements,
                    const std::vector<std::vector<Function<d>>>& functions)
{
    Vector vector(space.index_map());
    std::vector<std::int32_t> indices;
    std::int32_t offset = 0;

    // Loop over the fields f, each after the local functions of those before
    for (int f = 0; f < space.num_fields(); ++f) {
        // Loop over the elements e of the rank
        for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
            indices.clear();

            // Loop over the functions active on the element
            for (const std::int32_t dof : space.field(f).dofs_on(e)) {
                indices.push_back(offset + dof);
            }

            VectorBlock(vector).add(indices,
                                    Eigen::VectorXd::Ones(std::ssize(indices)));
        }

        offset += space.field(f).index_map().num_local();
    }

    vector.finalize();

    const int rank = this_rank();
    const std::int64_t first = space.index_map().owned_range()[0];
    const PetscScalar* owned = nullptr;
    bool match = true;
    check(VecGetArrayRead(vector.vec(), &owned));

    // Loop over the fields f
    for (std::size_t f = 0; f < functions.size(); ++f) {
        // Loop over the functions of the field that the rank owns
        for (const Function<d>& function : functions[f]) {
            if (function.owner != rank) {
                continue;
            }

            int num_elements = 1;

            for (int k = 0; k < d; ++k) {
                num_elements *= fields[f][k].last_element(function.index[k])
                                - fields[f][k].first_element(function.index[k])
                                + 1;
            }

            match = match && owned[function.of_all - first] == num_elements;
        }
    }

    check(VecRestoreArrayRead(vector.vec(), &owned));

    return match;
}

/// @brief Requires every property of the mixed space of some fields on a
///        partition of their elements. The numbering is checked before any
///        vector is built from it, since PETSc does not check its indices
template<int d>
void require_mixed_space(const Fields<d>& fields,
                         const CartesianPartition<d>& elements)
{
    const MixedFunctionSpace<d> space(fields, elements);
    const std::vector<std::vector<Function<d>>> functions =
        functions_of<d>(fields, elements);

    REQUIRE(on_every_rank(fields_match<d>(space, fields, elements)));
    REQUIRE(on_every_rank(numbering_matches<d>(space.index_map(), functions)));
    REQUIRE(on_every_rank(shifts_match<d>(space, functions)));
    REQUIRE(
        on_every_rank(ghosts_match_owners<d>(space.index_map(), functions)));
    REQUIRE(on_every_rank(value_error<d>(space, fields, elements, functions)
                          <= tolerance));
    REQUIRE(
        on_every_rank(supports_match<d>(space, fields, elements, functions)));
}

} // namespace

TEST_CASE("A mixed space numbers the functions of its fields rank after rank, "
          "and on each rank field after field",
          "[mixed_function_space]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("A velocity and a pressure in two directions")
    {
        const Fields<2> fields = divergence_conforming<2>(pressure_2d());

        require_mixed_space<2>(
            fields,
            CartesianPartition<2>(MPI_COMM_WORLD, {5, 3}, grids_2d.at(size)));

        // Also with one element per rank along direction 1
        if (size == 3) {
            require_mixed_space<2>(
                fields, CartesianPartition<2>(MPI_COMM_WORLD, {5, 3}, {1, 3}));
        }
    }

    SECTION("A velocity and a pressure in three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const Fields<3> fields = divergence_conforming<3>(
            {KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
             KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
             KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})});

        require_mixed_space<3>(fields,
                               CartesianPartition<3>(MPI_COMM_WORLD, {4, 3, 2},
                                                     grids_3d.at(size)));
    }

    SECTION("One element per rank in one direction")
    {
        // A pressure of degree 2, whose functions span several ranks, and
        // one of degree 0, of which each rank owns one function
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        require_mixed_space<1>(divergence_conforming<1>({uniform(2, size)}),
                               elements);
        require_mixed_space<1>(divergence_conforming<1>({uniform(0, size)}),
                               elements);
    }

    SECTION("A pressure of degree 0 with one element per rank")
    {
        const CartesianPartition<2>::MultiIndex grid = grids_2d.at(size);

        require_mixed_space<2>(
            divergence_conforming<2>(
                {uniform(0, grid[0]), uniform(0, grid[1])}),
            CartesianPartition<2>(MPI_COMM_WORLD, grid, grid));
    }

    SECTION("Fields of any degree and repeated knots on the same elements")
    {
        // The pressure above, the same with a double knot also at the first
        // breakpoint inside, and a field of degrees 3 and 2
        const Fields<2> fields{
            pressure_2d(),
            {KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0,
                            5.0, 5.0}),
             KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})},
            {KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 4.0,
                            5.0, 5.0, 5.0, 5.0}),
             KnotVector(2, {-1.0, -1.0, -1.0, 0.0, 0.0, 0.25, 2.0, 2.0, 2.0})}};
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        // The ranks cut the functions of the first two fields elsewhere, so
        // that one is not taken for the other
        const FunctionPartition<2> first(fields[0], elements);
        const FunctionPartition<2> second(fields[1], elements);
        bool cut_alike = true;

        for (int rank = 1; rank < size; ++rank) {
            cut_alike =
                cut_alike
                && first.first_index_of(rank) == second.first_index_of(rank);
        }

        REQUIRE(cut_alike == (size == 1));
        require_mixed_space<2>(fields, elements);
    }
}

TEST_CASE("A mixed space of one field has the numbering of that field",
          "[mixed_function_space]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const MixedFunctionSpace<2> space({pressure_2d()}, elements);
    const IndexMap expected =
        FunctionPartition<2>(pressure_2d(), elements).index_map();
    const IndexMap& map = space.index_map();

    REQUIRE(space.num_fields() == 1);
    REQUIRE(on_every_rank(map.num_global() == expected.num_global()
                          && map.owned_range() == expected.owned_range()
                          && std::ranges::equal(map.local_to_global(),
                                                expected.local_to_global())));

    // Nothing is added to the indices of the only field
    REQUIRE(std::ranges::count(space.shifts_of(0), 0) == size);
}

TEST_CASE("Fields that make no mixed space are refused",
          "[mixed_function_space]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The arguments are the same on every rank, so all of them throw alike
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const std::array<KnotVector, 2> field = pressure_2d();

    SECTION("No field")
    {
        REQUIRE_THROWS_AS(MixedFunctionSpace<2>({}, elements),
                          std::invalid_argument);
    }

    SECTION("A field on other elements")
    {
        // A breakpoint moved in the last direction of the last field, and
        // an element less
        const std::array<KnotVector, 2> moved{
            field[0], KnotVector(1, {-1.0, -1.0, 0.0, 0.5, 2.0, 2.0})};
        const std::array<KnotVector, 2> fewer{
            field[0], KnotVector(1, {-1.0, -1.0, 0.0, 2.0, 2.0})};

        REQUIRE_NOTHROW(MixedFunctionSpace<2>({field, field, field}, elements));
        REQUIRE_THROWS_AS(
            MixedFunctionSpace<2>({field, field, moved}, elements),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            MixedFunctionSpace<2>({field, field, fewer}, elements),
            std::invalid_argument);
    }

    SECTION("A pressure whose velocity has too large a degree")
    {
        // The pressure alone is a space
        const std::array<KnotVector, 2> steep{uniform(BSpline::max_degree, 5),
                                              uniform(0, 3)};

        const Fields<2> fields = divergence_conforming<2>(steep);

        REQUIRE_NOTHROW(MixedFunctionSpace<2>({steep}, elements));
        REQUIRE_THROWS_AS(MixedFunctionSpace<2>(fields, elements),
                          std::invalid_argument);
    }

    SECTION("More functions on a rank than a 32-bit index holds")
    {
        // On 1000 elements per direction, each field alone is accepted. The
        // partition of its functions holds no list of them, and the fields
        // are refused before any space is built
        const KnotVector linear = uniform(1, 1000);
        const std::array<KnotVector, 3> large{linear, linear, linear};
        const CartesianPartition<3> many(MPI_COMM_WORLD, {1000, 1000, 1000},
                                         {size, 1, 1});
        const FunctionPartition<3> functions(large, many);
        const std::int64_t num_fields = 3 * size;

        REQUIRE(num_fields * functions.largest_num_local()
                > std::numeric_limits<std::int32_t>::max());
        REQUIRE_THROWS_AS(
            MixedFunctionSpace<3>(Fields<3>(num_fields, large), many),
            std::invalid_argument);
    }
}

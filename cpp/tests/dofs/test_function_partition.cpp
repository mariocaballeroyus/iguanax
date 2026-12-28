/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/function_partition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/vector.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>
#include <petscvec.h>

using iguanax::CartesianPartition;
using iguanax::FunctionPartition;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::Pattern;
using iguanax::Vector;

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

/// @brief Knot vectors of a space on 5 x 3 elements of different lengths:
///        degree 2 with a double knot in direction 0, and degree 1 in
///        direction 1
std::array<KnotVector, 2> space()
{
    return {
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0}),
        KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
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

/// @brief Functions that the calling rank holds, owned and ghost: those
///        active on its elements and on the elements just after them in
///        each direction
template<int d>
typename CartesianPartition<d>::Box local_functions(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const auto [begin, end] = elements.owned_box();
    typename CartesianPartition<d>::Box box;

    for (int k = 0; k < d; ++k) {
        const int after = std::min(end[k], knots[k].num_elements() - 1);

        box.begin[k] = knots[k].first_active(begin[k]);
        box.end[k] = knots[k].element_span(after) + 1;
    }

    return box;
}

/// @brief Whether every local index of the calling rank receives, in a
///        ghost update, the global index its map gives it
bool ghosts_match_owners(const IndexMap& map)
{
    // Every rank fills the indices it owns with their global indices
    const std::array<std::int64_t, 2> range = map.owned_range();
    Vector vector(map);

    PetscScalar* owned = nullptr;
    check(VecGetArray(vector.vec(), &owned));

    for (std::int32_t n = 0; n < map.num_owned(); ++n) {
        owned[n] = static_cast<PetscScalar>(range[0] + n);
    }

    check(VecRestoreArray(vector.vec(), &owned));

    vector.update_ghosts();

    const std::span<const double> local = vector.local_values();
    const std::span<const std::int64_t> global = map.local_to_global();

    bool match = local.size() == global.size();

    for (std::size_t l = 0; match && l < global.size(); ++l) {
        match = local[l] == static_cast<double>(global[l]);
    }

    return match;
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

/// @brief Rank that owns a function: that of the last element of its support
template<int d>
int owner_of(const std::array<int, d>& function,
             const std::array<KnotVector, d>& knots,
             const CartesianPartition<d>& elements)
{
    std::array<int, d> element;

    for (int k = 0; k < d; ++k) {
        element[k] = last_element(knots[k], function[k]);
    }

    return elements.owner(element);
}

/// @brief Whether a function is active on an element
template<int d>
bool is_active_on(const std::array<int, d>& element,
                  const std::array<int, d>& function,
                  const std::array<KnotVector, d>& knots)
{
    bool active = true;

    for (int k = 0; k < d; ++k) {
        const int first = knots[k].first_active(element[k]);

        active = active && first <= function[k]
                 && function[k] < first + knots[k].num_active();
    }

    return active;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

/// @brief Whether the stencil of every function that the calling rank owns
///        is the functions of another space that a pattern pairs with it:
///        those active on an element of its support and, across the faces,
///        also those active on an element that shares a face with one of its
///        support. They are found by looking at the functions active on
///        every element of the grid, and numbered function by function. The
///        functions that share an element with it must come first, as its
///        stencil by elements lists them, and their number be the one
///        returned. The others must follow direction after direction: those
///        before the functions that share an element along it and then those
///        after them, each with direction 0 fastest
template<int d>
bool stencils_match(const std::array<KnotVector, d>& row_knots,
                    const std::array<KnotVector, d>& column_knots,
                    const CartesianPartition<d>& elements,
                    Pattern pattern)
{
    const int size = num_ranks();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Sizes in each direction, and in all of them
    std::array<int, d> elements_in;
    std::array<int, d> rows_in;
    std::array<int, d> columns_in;
    int num_elements = 1;
    int num_rows = 1;
    int num_columns = 1;

    for (int k = 0; k < d; ++k) {
        elements_in[k] = row_knots[k].num_elements();
        rows_in[k] = row_knots[k].num_functions();
        columns_in[k] = column_knots[k].num_functions();

        num_elements *= elements_in[k];
        num_rows *= rows_in[k];
        num_columns *= columns_in[k];
    }

    // Global index of every column, and column of every global index: the
    // ranks in order, each numbering the functions it owns with direction 0
    // fastest
    std::vector<std::int64_t> column_global(num_columns);
    std::vector<int> column_of_global(num_columns);
    std::int64_t next = 0;

    // Loop over the ranks, and over the columns j
    for (int owner = 0; owner < size; ++owner) {
        for (int j = 0; j < num_columns; ++j) {
            const std::array<int, d> column = multi_index<d>(j, columns_in);

            if (owner_of<d>(column, column_knots, elements) == owner) {
                column_global[j] = next;
                column_of_global[next] = j;
                ++next;
            }
        }
    }

    const FunctionPartition<d> rows(row_knots, elements);
    const FunctionPartition<d> columns(column_knots, elements);

    std::vector<std::int64_t> stencil;
    std::vector<std::int64_t> shared;
    std::int32_t owned_row = 0;
    bool match = true;

    // Loop over the rows i, keeping those that the rank owns: they come in
    // the order of their global indices
    for (int i = 0; match && i < num_rows; ++i) {
        const std::array<int, d> row = multi_index<d>(i, rows_in);

        if (owner_of<d>(row, row_knots, elements) != rank) {
            continue;
        }

        std::set<std::int64_t> expected;

        // Loop over the elements e on which the row is active
        for (int e = 0; e < num_elements; ++e) {
            const std::array<int, d> element = multi_index<d>(e, elements_in);

            if (!is_active_on<d>(element, row, row_knots)) {
                continue;
            }

            // The element itself and, across the faces, the one before it
            // and the one after it in each direction, where there is one
            std::vector<std::array<int, d>> around{element};

            if (pattern == Pattern::faces) {
                for (int k = 0; k < d; ++k) {
                    if (element[k] > 0) {
                        around.push_back(element);
                        --around.back()[k];
                    }

                    if (element[k] < elements_in[k] - 1) {
                        around.push_back(element);
                        ++around.back()[k];
                    }
                }
            }

            // Loop over those elements, and over the columns j active on
            // each
            for (const std::array<int, d>& other : around) {
                for (int j = 0; j < num_columns; ++j) {
                    const std::array<int, d> column =
                        multi_index<d>(j, columns_in);

                    if (is_active_on<d>(other, column, column_knots)) {
                        expected.insert(column_global[j]);
                    }
                }
            }
        }

        const std::size_t num_shared =
            rows.stencil_of(owned_row, columns, pattern, {}, stencil);
        rows.stencil_of(owned_row, columns, Pattern::elements, {}, shared);

        match = num_shared == shared.size() && stencil.size() >= shared.size()
                && std::equal(shared.begin(), shared.end(), stencil.begin());

        // Range in each direction of the functions that share an element
        // with the row
        std::array<int, d> shared_begin = columns_in;
        std::array<int, d> shared_end{};

        for (const std::int64_t column : shared) {
            const std::array<int, d> j =
                multi_index<d>(column_of_global[column], columns_in);

            for (int k = 0; k < d; ++k) {
                shared_begin[k] = std::min(shared_begin[k], j[k]);
                shared_end[k] = std::max(shared_end[k], j[k] + 1);
            }
        }

        // What orders the other functions: the direction along which each
        // lies outside that range, whether before or after it, and its
        // index from the last direction to the first
        std::array<int, d + 2> last_key{};
        last_key[0] = -1;

        // Loop over the functions c of the stencil after the shared ones
        for (std::size_t c = num_shared; match && c < stencil.size(); ++c) {
            const std::array<int, d> j =
                multi_index<d>(column_of_global[stencil[c]], columns_in);
            std::array<int, d + 2> key{};
            int num_outside = 0;

            for (int k = 0; k < d; ++k) {
                if (j[k] < shared_begin[k] || j[k] >= shared_end[k]) {
                    key[0] = k;
                    key[1] = j[k] < shared_begin[k] ? 0 : 1;
                    ++num_outside;
                }

                key[d + 1 - k] = j[k];
            }

            match = num_outside == 1 && key > last_key;
            last_key = key;
        }

        std::ranges::sort(stencil);

        match = match && std::ranges::equal(stencil, expected);
        ++owned_row;
    }

    return on_every_rank(match);
}

/// @brief Whether the stencil of every function that the calling rank owns,
///        taken with a shift per rank, is its stencil of the same pattern
///        without shifts plus, for each function, the shift of the rank that
///        owns it. The owner of every global index is found by numbering the
///        functions one by one, and the shifts are no linear function of the
///        rank
template<int d>
bool shifted_stencils_match(const std::array<KnotVector, d>& row_knots,
                            const std::array<KnotVector, d>& column_knots,
                            const CartesianPartition<d>& elements,
                            Pattern pattern)
{
    const int size = num_ranks();

    std::array<int, d> columns_in;
    int num_columns = 1;

    for (int k = 0; k < d; ++k) {
        columns_in[k] = column_knots[k].num_functions();
        num_columns *= columns_in[k];
    }

    // Owner of every global index of a column: the ranks in order, each
    // numbering the functions it owns with direction 0 fastest
    std::vector<int> owner_of_index;
    owner_of_index.reserve(num_columns);

    // Loop over the ranks, and over the columns j
    for (int owner = 0; owner < size; ++owner) {
        for (int j = 0; j < num_columns; ++j) {
            const std::array<int, d> column = multi_index<d>(j, columns_in);

            if (owner_of<d>(column, column_knots, elements) == owner) {
                owner_of_index.push_back(owner);
            }
        }
    }

    std::vector<std::int64_t> shifts(size);

    for (int r = 0; r < size; ++r) {
        shifts[r] = 1000 * (r + 1) * (r + 1) + 7 * r;
    }

    const FunctionPartition<d> rows(row_knots, elements);
    const FunctionPartition<d> columns(column_knots, elements);
    const std::int32_t num_owned = rows.index_map().num_owned();

    std::vector<std::int64_t> stencil;
    std::vector<std::int64_t> shifted;
    bool match = true;

    // Loop over the rows that the rank owns
    for (std::int32_t row = 0; match && row < num_owned; ++row) {
        const std::size_t num_shared =
            rows.stencil_of(row, columns, pattern, {}, stencil);

        match = rows.stencil_of(row, columns, pattern, shifts, shifted)
                    == num_shared
                && shifted.size() == stencil.size();

        // Loop over the columns c of the stencil
        for (std::size_t c = 0; match && c < stencil.size(); ++c) {
            const int owner = owner_of_index[stencil[c]];

            match = shifted[c] == stencil[c] + shifts[owner];
        }
    }

    return on_every_rank(match);
}

/// @brief Whether a partition gives, on every rank, the first index of each
///        rank and the owner of every function, also of those that the
///        calling rank does not hold: the ranks in order, each numbering the
///        functions whose last element it owns
template<int d>
bool blocks_match(const std::array<KnotVector, d>& knots,
                  const CartesianPartition<d>& elements)
{
    const int size = num_ranks();
    const FunctionPartition<d> functions(knots, elements);

    std::array<int, d> functions_in;
    int num_functions = 1;

    for (int k = 0; k < d; ++k) {
        functions_in[k] = knots[k].num_functions();
        num_functions *= functions_in[k];
    }

    std::int64_t next = 0;
    bool match = true;

    // Loop over the ranks
    for (int rank = 0; rank < size; ++rank) {
        match = match && functions.first_index_of(rank) == next;

        // Loop over the functions i, keeping those that the rank owns
        for (int i = 0; i < num_functions; ++i) {
            const std::array<int, d> function = multi_index<d>(i, functions_in);

            if (owner_of<d>(function, knots, elements) == rank) {
                match = match && functions.owner_of(next) == rank;
                ++next;
            }
        }
    }

    // The functions end where the block of a rank after the last one would
    // start
    match = match && next == num_functions
            && functions.first_index_of(size) == num_functions;

    return on_every_rank(match);
}

/// @brief Whether a partition gives, on every rank, the largest number of
///        functions that a rank holds
template<int d>
bool largest_num_local_matches(const std::array<KnotVector, d>& knots,
                               const CartesianPartition<d>& elements)
{
    const FunctionPartition<d> functions(knots, elements);
    std::int32_t largest = functions.index_map().num_local();

    MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_INT32_T, MPI_MAX,
                  MPI_COMM_WORLD);

    return on_every_rank(functions.largest_num_local() == largest);
}

/// @brief Whether the calling rank holds the functions that are active, in
///        each direction, on one of its elements or on the element just
///        after them, in the order of their multi-indices with direction 0
///        fastest, and with them every function of the elements just after
///        its own across a face
template<int d>
bool layer_is_held(const std::array<KnotVector, d>& knots,
                   const CartesianPartition<d>& elements)
{
    const int size = num_ranks();
    const IndexMap map = FunctionPartition<d>(knots, elements).index_map();
    const std::span<const std::int64_t> global = map.local_to_global();
    const auto [begin, end] = elements.owned_box();

    std::array<int, d> functions_in;
    std::array<int, d> elements_in;
    int num_functions = 1;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        functions_in[k] = knots[k].num_functions();
        elements_in[k] = knots[k].num_elements();
        num_functions *= functions_in[k];
        num_elements *= elements_in[k];
    }

    // Global index of every function, numbered one by one: the ranks in
    // order, each with the functions whose last element it owns
    std::vector<std::int64_t> index_of(num_functions);
    std::int64_t next = 0;

    // Loop over the ranks
    for (int rank = 0; rank < size; ++rank) {
        // Loop over the functions i, keeping those that the rank owns
        for (int i = 0; i < num_functions; ++i) {
            const std::array<int, d> function = multi_index<d>(i, functions_in);

            if (owner_of<d>(function, knots, elements) == rank) {
                index_of[i] = next++;
            }
        }
    }

    // The functions that the rank holds, looked for one by one: in each
    // direction, one of its elements or the one after them has the function
    std::size_t l = 0;
    bool match = true;

    // Loop over the functions i
    for (int i = 0; i < num_functions; ++i) {
        const std::array<int, d> function = multi_index<d>(i, functions_in);
        bool held = true;

        // Loop over the directions k
        for (int k = 0; k < d; ++k) {
            const int last = std::min(end[k], elements_in[k] - 1);
            const int num_active = knots[k].num_active();
            bool active = false;

            // Loop over the elements e_k of the rank and the one after them
            for (int e_k = begin[k]; e_k <= last; ++e_k) {
                const int first = knots[k].first_active(e_k);

                active = active
                         || (first <= function[k]
                             && function[k] < first + num_active);
            }

            held = held && active;
        }

        if (held) {
            match = match && l < global.size() && global[l] == index_of[i];
            ++l;
        }
    }

    match = match && l == global.size();

    // Loop over the elements e of the grid, keeping those just after the
    // elements of the rank across a face: past its box in one direction and
    // inside it in the others. The rank holds every function of theirs
    for (int e = 0; e < num_elements; ++e) {
        const std::array<int, d> element = multi_index<d>(e, elements_in);
        int num_after = 0;
        bool beside = true;

        for (int k = 0; k < d; ++k) {
            if (element[k] == end[k]) {
                ++num_after;
            }
            else {
                beside =
                    beside && begin[k] <= element[k] && element[k] < end[k];
            }
        }

        if (num_after != 1 || !beside) {
            continue;
        }

        // Loop over the functions i, keeping those active on the element
        for (int i = 0; i < num_functions; ++i) {
            const std::array<int, d> function = multi_index<d>(i, functions_in);

            if (is_active_on<d>(element, function, knots)) {
                match =
                    match
                    && std::ranges::find(global, index_of[i]) != global.end();
            }
        }
    }

    return on_every_rank(match);
}

} // namespace

TEST_CASE("Each function belongs to the rank of the last element of its "
          "support",
          "[function_partition]")
{
    const int size = num_ranks();

    // A grid of ranks on the 5 x 3 elements of the space for each number of
    // ranks the tests run on
    const std::array<KnotVector, 2> knots = space();
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids.at(size));
    const IndexMap map = FunctionPartition<2>(knots, elements).index_map();

    const int n_0 = knots[0].num_functions();
    const int n_1 = knots[1].num_functions();

    // The numbering, worked out function by function on every rank: the
    // ranks in order, each numbering the functions whose last element it
    // owns, with direction 0 fastest
    std::vector<std::int64_t> expected(n_0 * n_1);
    std::vector<std::int64_t> first_of_rank(size + 1);
    std::int64_t next = 0;

    // Loop over the ranks
    for (int rank = 0; rank < size; ++rank) {
        first_of_rank[rank] = next;

        // Loop over the functions i_1 of direction 1
        for (int i_1 = 0; i_1 < n_1; ++i_1) {
            // Loop over the functions i_0 of direction 0
            for (int i_0 = 0; i_0 < n_0; ++i_0) {
                const int owner = elements.owner(
                    {last_element(knots[0], i_0), last_element(knots[1], i_1)});

                if (owner == rank) {
                    expected[i_0 + n_0 * i_1] = next;
                    ++next;
                }
            }
        }
    }

    first_of_rank[size] = next;

    // Each rank owns its block, and holds the functions active on its
    // elements and on those just after them, numbered locally with
    // direction 0 fastest
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    const std::array<std::int64_t, 2> range = map.owned_range();
    const std::span<const std::int64_t> global = map.local_to_global();
    const auto [begin, end] = local_functions<2>(knots, elements);

    bool consistent =
        map.num_global() == n_0 * n_1 && range[0] == first_of_rank[rank]
        && range[1] == first_of_rank[rank + 1]
        && map.num_owned() == range[1] - range[0]
        && map.num_local() == (end[0] - begin[0]) * (end[1] - begin[1])
        && std::ssize(global) == map.num_local();
    std::size_t l = 0;

    // Loop over the functions of the local box
    for (int i_1 = begin[1]; consistent && i_1 < end[1]; ++i_1) {
        for (int i_0 = begin[0]; consistent && i_0 < end[0]; ++i_0) {
            consistent = global[l] == expected[i_0 + n_0 * i_1];
            ++l;
        }
    }

    REQUIRE(on_every_rank(consistent));

    // The functions that the rank owns are a box, numbered in order from
    // the first index of its block
    const auto [owned_begin, owned_end] =
        FunctionPartition<2>(knots, elements).owned_box();

    bool owned =
        map.num_owned()
        == (owned_end[0] - owned_begin[0]) * (owned_end[1] - owned_begin[1]);
    std::int64_t n = range[0];

    // Loop over the functions of the box, with direction 0 fastest
    for (int i_1 = owned_begin[1]; i_1 < owned_end[1]; ++i_1) {
        for (int i_0 = owned_begin[0]; i_0 < owned_end[0]; ++i_0) {
            owned = owned && expected[i_0 + n_0 * i_1] == n;
            ++n;
        }
    }

    REQUIRE(on_every_rank(owned));

    // A PETSc vector with these local sizes has these ownership ranges
    PetscInt num_owned = 0;
    PetscInt num_global = 0;
    check(PetscIntCast(map.num_owned(), &num_owned));
    check(PetscIntCast(map.num_global(), &num_global));

    Vec vector = nullptr;
    check(VecCreateMPI(map.comm(), num_owned, num_global, &vector));

    PetscInt first = 0;
    PetscInt last = 0;
    check(VecGetOwnershipRange(vector, &first, &last));
    check(VecDestroy(&vector));

    REQUIRE(on_every_rank(first == range[0] && last == range[1]));
}

TEST_CASE("In three directions, the functions are numbered by the same rule",
          "[function_partition]")
{
    const int size = num_ranks();

    // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot, and a
    // grid of ranks for each number of ranks the tests run on
    const std::array<KnotVector, 3> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
        KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
        KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
    const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
        {1, {1, 1, 1}},
        {2, {1, 2, 1}},
        {3, {3, 1, 1}},
        {4, {2, 1, 2}},
        {8, {2, 2, 2}}};

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                         grids_3d.at(size));
    const IndexMap map = FunctionPartition<3>(knots, elements).index_map();

    const int n_0 = knots[0].num_functions();
    const int n_1 = knots[1].num_functions();
    const int n_2 = knots[2].num_functions();

    // The numbering, worked out function by function on every rank
    std::vector<std::int64_t> expected(n_0 * n_1 * n_2);
    std::vector<std::int64_t> first_of_rank(size + 1);
    std::int64_t next = 0;

    // Loop over the ranks, and over the functions with direction 0 fastest
    for (int rank = 0; rank < size; ++rank) {
        first_of_rank[rank] = next;

        for (int i_2 = 0; i_2 < n_2; ++i_2) {
            for (int i_1 = 0; i_1 < n_1; ++i_1) {
                for (int i_0 = 0; i_0 < n_0; ++i_0) {
                    const int owner =
                        elements.owner({last_element(knots[0], i_0),
                                        last_element(knots[1], i_1),
                                        last_element(knots[2], i_2)});

                    if (owner == rank) {
                        expected[i_0 + n_0 * (i_1 + n_1 * i_2)] = next;
                        ++next;
                    }
                }
            }
        }
    }

    first_of_rank[size] = next;

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Each rank owns its block and holds the functions active on its
    // elements and on those just after them, numbered locally with
    // direction 0 fastest
    const std::array<std::int64_t, 2> range = map.owned_range();
    const std::span<const std::int64_t> global = map.local_to_global();
    const auto [begin, end] = local_functions<3>(knots, elements);
    const int width_0 = end[0] - begin[0];
    const int width_1 = end[1] - begin[1];
    const int width_2 = end[2] - begin[2];

    bool numbered = map.num_global() == n_0 * n_1 * n_2
                    && range[0] == first_of_rank[rank]
                    && range[1] == first_of_rank[rank + 1]
                    && map.num_local() == width_0 * width_1 * width_2;
    std::size_t l = 0;

    // Loop over the functions of the local box
    for (int i_2 = begin[2]; numbered && i_2 < end[2]; ++i_2) {
        for (int i_1 = begin[1]; numbered && i_1 < end[1]; ++i_1) {
            for (int i_0 = begin[0]; numbered && i_0 < end[0]; ++i_0) {
                numbered = global[l] == expected[i_0 + n_0 * (i_1 + n_1 * i_2)];
                ++l;
            }
        }
    }

    REQUIRE(on_every_rank(numbered));

    // The functions that the rank owns are a box, numbered in order from
    // the first index of its block
    const auto [owned_begin, owned_end] =
        FunctionPartition<3>(knots, elements).owned_box();

    bool owned = map.num_owned()
                 == (owned_end[0] - owned_begin[0])
                        * (owned_end[1] - owned_begin[1])
                        * (owned_end[2] - owned_begin[2]);
    std::int64_t n = range[0];

    // Loop over the functions of the box, with direction 0 fastest
    for (int i_2 = owned_begin[2]; i_2 < owned_end[2]; ++i_2) {
        for (int i_1 = owned_begin[1]; i_1 < owned_end[1]; ++i_1) {
            for (int i_0 = owned_begin[0]; i_0 < owned_end[0]; ++i_0) {
                owned = owned && expected[i_0 + n_0 * (i_1 + n_1 * i_2)] == n;
                ++n;
            }
        }
    }

    REQUIRE(on_every_rank(owned));
}

TEST_CASE("The ghost functions of a rank receive the values of their owners",
          "[function_partition]")
{
    const int size = num_ranks();

    SECTION("The functions of a space in two directions")
    {
        // On two rows of ranks when their number is even
        const int num_rows = (size % 2 == 0) ? 2 : 1;

        if (size / num_rows > 5) {
            SKIP("Written for at most 5 ranks in a row");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             {size / num_rows, num_rows});
        const IndexMap map =
            FunctionPartition<2>(space(), elements).index_map();

        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }

    SECTION("Ranges of one element, whose ghosts come from far ranks")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degree 3 on 8 elements: a function spans up to 4 ranks
        const KnotVector knots(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0, 8.0});
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
        const IndexMap map =
            FunctionPartition<1>({knots}, elements).index_map();

        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }
}

TEST_CASE("A rank holds the functions of its elements and of the elements "
          "just after them",
          "[function_partition]")
{
    const int size = num_ranks();

    SECTION("In two directions")
    {
        const std::map<int, CartesianPartition<2>::MultiIndex> grids{
            {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        REQUIRE(layer_is_held<2>(
            space(),
            CartesianPartition<2>(MPI_COMM_WORLD, {5, 3}, grids.at(size))));

        // Also with every rank along direction 1, one element each
        if (size == 3) {
            REQUIRE(layer_is_held<2>(
                space(),
                CartesianPartition<2>(MPI_COMM_WORLD, {5, 3}, {1, 3})));
        }
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1 on 4 x 3 x 2 elements, with a double knot
        const std::array<KnotVector, 3> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {2, 1, 2}},
            {8, {2, 2, 2}}};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        REQUIRE(layer_is_held<3>(
            knots, CartesianPartition<3>(MPI_COMM_WORLD, {4, 3, 2},
                                         grids_3d.at(size))));
    }

    SECTION("On one element per rank, with functions that span four of them")
    {
        if (size > 8) {
            SKIP("Written for at most 8 ranks");
        }

        // Degree 3 on 8 elements
        const KnotVector knots(3, {0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0,
                                   6.0, 7.0, 8.0, 8.0, 8.0, 8.0});

        REQUIRE(layer_is_held<1>(
            {knots}, CartesianPartition<1>(MPI_COMM_WORLD, {8}, {size})));
    }
}

TEST_CASE("The element after those of a rank adds as many functions as the "
          "knot between them has multiplicity, and none where the grid ends",
          "[function_partition]")
{
    const int size = num_ranks();

    // Degree 2 on two elements per rank, with the breakpoints at the
    // integers. The knot after the elements of a rank is double, triple or
    // simple, one after another from the first rank. A triple knot leaves
    // no function shared by the two elements beside it
    const std::array<int, 3> multiplicities{2, 3, 1};
    std::vector<double> values(3, 0.0);

    // Loop over the breakpoints b inside the domain: an even one ends the
    // elements of rank b / 2 - 1, and an odd one lies between them
    for (int b = 1; b < 2 * size; ++b) {
        const int times = b % 2 == 0 ? multiplicities[(b / 2 - 1) % 3] : 1;

        values.insert(values.end(), times, static_cast<double>(b));
    }

    values.insert(values.end(), 3, static_cast<double>(2 * size));

    const KnotVector knots(2, values);
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {2 * size}, {size});
    const IndexMap map = FunctionPartition<1>({knots}, elements).index_map();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    // Functions active on the elements of the rank, and those that the
    // element after them adds
    const auto [begin, end] = elements.owned_box();
    const int of_elements =
        knots.element_span(end[0] - 1) - knots.first_active(begin[0]) + 1;
    const int added = end[0] == 2 * size ? 0 : multiplicities[rank % 3];

    REQUIRE(on_every_rank(map.num_local() == of_elements + added));
    REQUIRE(layer_is_held<1>({knots}, elements));
}

TEST_CASE("The stencil of a function is the functions that share an element "
          "with it and, across the faces, also those active on an element "
          "that shares a face with one of its support",
          "[function_partition]")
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

        REQUIRE(stencils_match<1>({cubic}, {cubic}, elements, pattern));
        REQUIRE(stencils_match<1>({cubic}, {quadratic}, elements, pattern));
        REQUIRE(stencils_match<1>({quadratic}, {cubic}, elements, pattern));
    }

    SECTION("In two directions")
    {
        // The space of the other tests, and one of degree 3 in direction 0
        // with other repeated knots on the same 5 x 3 elements, so that the
        // ranks cut its functions elsewhere
        const std::array<KnotVector, 2> other{
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 4.0,
                           5.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
        const std::map<int, CartesianPartition<2>::MultiIndex> grids{
            {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(stencils_match<2>(space(), space(), elements, pattern));
        REQUIRE(stencils_match<2>(other, space(), elements, pattern));
        REQUIRE(stencils_match<2>(space(), other, elements, pattern));

        // Degree 1 with a double knot in direction 0, whose functions on an
        // element are those of no other: the two functions of the element
        // across a face lie on two ranks where a cut follows the first
        const std::array<KnotVector, 2> broken{
            KnotVector(1, {0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};

        REQUIRE(stencils_match<2>(broken, broken, elements, pattern));
        REQUIRE(stencils_match<2>(broken, space(), elements, pattern));
        REQUIRE(stencils_match<2>(space(), broken, elements, pattern));

        // Degree 0 on the same elements, with one function on each: across
        // the faces, that of the element and those of the elements beside
        // it
        const std::array<KnotVector, 2> constant{
            KnotVector(0, {0.0, 1.0, 1.5, 3.0, 4.0, 5.0}),
            KnotVector(0, {-1.0, 0.0, 0.25, 2.0})};

        REQUIRE(stencils_match<2>(constant, constant, elements, pattern));
        REQUIRE(stencils_match<2>(constant, space(), elements, pattern));
        REQUIRE(stencils_match<2>(space(), constant, elements, pattern));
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
        const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {2, 1, 2}},
            {8, {2, 2, 2}}};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(stencils_match<3>(mixed, mixed, elements, pattern));
        REQUIRE(stencils_match<3>(mixed, linear, elements, pattern));
        REQUIRE(stencils_match<3>(linear, mixed, elements, pattern));

        // Degree 1 with a double knot in direction 0 on the same elements:
        // the two functions of the element across a face lie on two ranks
        // where a cut follows the first
        const std::array<KnotVector, 3> broken{
            KnotVector(1, {0.0, 0.0, 0.5, 0.5, 1.5, 2.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};

        REQUIRE(stencils_match<3>(broken, broken, elements, pattern));
        REQUIRE(stencils_match<3>(broken, mixed, elements, pattern));
    }
}

TEST_CASE("On simple knots, the stencil across the faces of a function away "
          "from the ends of the grid has one more function before and one "
          "more after in each direction",
          "[function_partition]")
{
    const int size = num_ranks();
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2 and 1 on 8 x 7 elements, with the breakpoints at the
    // integers
    const std::array<KnotVector, 2> knots{
        KnotVector(2, {0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                       8.0, 8.0}),
        KnotVector(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 7.0})};
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 7},
                                         grids.at(size));
    const FunctionPartition<2> functions(knots, elements);
    const auto [begin, end] = functions.owned_box();

    // A function shares an element with 5 x 3 functions, and the faces of
    // direction 0 add a column of 3 on each side, and those of direction 1
    // a row of 5
    const std::size_t num_shared_expected = 5 * 3;
    const std::size_t num_expected = 5 * 3 + 2 * 3 + 2 * 5;

    std::vector<std::int64_t> stencil;
    std::int32_t row = 0;
    bool match = true;

    // Loop over the functions i_1 of direction 1 that the rank owns
    for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
        // Loop over the functions i_0 of direction 0 that the rank owns
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            const std::size_t num_shared = functions.stencil_of(
                row, functions, Pattern::faces, {}, stencil);

            // The support of the function touches no end of the grid
            const bool away = knots[0].first_element(i_0) > 0
                              && knots[0].last_element(i_0) < 7
                              && knots[1].first_element(i_1) > 0
                              && knots[1].last_element(i_1) < 6;

            if (away) {
                match = match && num_shared == num_shared_expected
                        && stencil.size() == num_expected;
            }

            ++row;
        }
    }

    REQUIRE(on_every_rank(match));
}

TEST_CASE("The stencil of a function takes, for each of its functions, the "
          "shift of the rank that owns it",
          "[function_partition]")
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

        REQUIRE(shifted_stencils_match<1>({cubic}, {cubic}, elements, pattern));
        REQUIRE(
            shifted_stencils_match<1>({cubic}, {quadratic}, elements, pattern));
        REQUIRE(
            shifted_stencils_match<1>({quadratic}, {cubic}, elements, pattern));
    }

    SECTION("On one element per rank, with functions that span four of them")
    {
        // From 3 ranks on, a stencil reaches functions of ranks after the
        // next one
        std::vector<double> knots(4, 0.0);

        for (int e = 1; e < size; ++e) {
            knots.push_back(static_cast<double>(e));
        }

        knots.insert(knots.end(), 4, static_cast<double>(size));

        const KnotVector cubic(3, knots);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(shifted_stencils_match<1>({cubic}, {cubic}, elements, pattern));
    }

    SECTION("In two directions")
    {
        // The space of the other tests, and one of degree 3 in direction 0
        // with other repeated knots on the same 5 x 3 elements, so that the
        // ranks cut its functions elsewhere
        const std::array<KnotVector, 2> other{
            KnotVector(3, {0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 4.0,
                           5.0, 5.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};
        const std::map<int, CartesianPartition<2>::MultiIndex> grids{
            {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

        if (!grids.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(shifted_stencils_match<2>(space(), space(), elements, pattern));
        REQUIRE(shifted_stencils_match<2>(other, space(), elements, pattern));
        REQUIRE(shifted_stencils_match<2>(space(), other, elements, pattern));

        // Degree 1 with a double knot in direction 0: the two functions of
        // the element across a face lie on two ranks where a cut follows the
        // first
        const std::array<KnotVector, 2> broken{
            KnotVector(1, {0.0, 0.0, 1.0, 1.0, 1.5, 3.0, 4.0, 5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0})};

        REQUIRE(shifted_stencils_match<2>(broken, broken, elements, pattern));
        REQUIRE(shifted_stencils_match<2>(broken, space(), elements, pattern));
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
        // With 4 ranks the directions have 1, 2 and 2 ranges, so that
        // taking the ranges of one direction for those of another gives the
        // shift of another rank
        const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
            {1, {1, 1, 1}},
            {2, {1, 2, 1}},
            {3, {3, 1, 1}},
            {4, {1, 2, 2}},
            {8, {2, 2, 2}}};

        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(shifted_stencils_match<3>(mixed, mixed, elements, pattern));
        REQUIRE(shifted_stencils_match<3>(mixed, linear, elements, pattern));
        REQUIRE(shifted_stencils_match<3>(linear, mixed, elements, pattern));

        // Degree 1 with a double knot in direction 0 on the same elements
        const std::array<KnotVector, 3> broken{
            KnotVector(1, {0.0, 0.0, 0.5, 0.5, 1.5, 2.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};

        REQUIRE(shifted_stencils_match<3>(broken, broken, elements, pattern));
        REQUIRE(shifted_stencils_match<3>(broken, mixed, elements, pattern));
    }
}

TEST_CASE("A space that does not match the partition is rejected",
          "[function_partition]")
{
    const int size = num_ranks();

    if (size > 4) {
        SKIP("Written for 1 to 4 ranks");
    }

    // Every rank is given the same arguments, so every rank throws
    const CartesianPartition<1> elements(MPI_COMM_WORLD, {4}, {size});
    const KnotVector four_elements(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.0});
    const KnotVector five_elements(1, {0.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 5.0});

    REQUIRE_NOTHROW(FunctionPartition<1>({four_elements}, elements));
    REQUIRE_THROWS_AS(FunctionPartition<1>({five_elements}, elements),
                      std::invalid_argument);
}

TEST_CASE("A partition knows the first function of every rank, the owner of "
          "every function and the most that a rank holds",
          "[function_partition]")
{
    const int size = num_ranks();

    // A grid of ranks on 5 x 3 and on 4 x 3 x 2 elements for each number of
    // ranks the tests run on
    const std::map<int, CartesianPartition<2>::MultiIndex> grids{
        {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};
    const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{
        {1, {1, 1, 1}},
        {2, {1, 2, 1}},
        {3, {3, 1, 1}},
        {4, {2, 1, 2}},
        {8, {2, 2, 2}}};

    if (!grids.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids.at(size));

        REQUIRE(blocks_match<2>(space(), elements));
        REQUIRE(largest_num_local_matches<2>(space(), elements));
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1, with a double knot
        const std::array<KnotVector, 3> knots{
            KnotVector(2, {0.0, 0.0, 0.0, 0.5, 1.5, 1.5, 2.0, 3.0, 3.0, 3.0}),
            KnotVector(1, {1.0, 1.0, 1.25, 2.0, 4.0, 4.0}),
            KnotVector(1, {0.0, 0.0, 0.5, 1.5, 1.5})};
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {4, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(blocks_match<3>(knots, elements));
        REQUIRE(largest_num_local_matches<3>(knots, elements));
    }

    SECTION("On one element per rank, with functions that span four of them")
    {
        std::vector<double> knots(4, 0.0);

        for (int e = 1; e < size; ++e) {
            knots.push_back(static_cast<double>(e));
        }

        knots.insert(knots.end(), 4, static_cast<double>(size));

        const KnotVector cubic(3, knots);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {size}, {size});

        REQUIRE(blocks_match<1>({cubic}, elements));
        REQUIRE(largest_num_local_matches<1>({cubic}, elements));

        // From 3 ranks on, a rank holds functions of ranks after the next
        // one. In one direction the global index is that of the function
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        const IndexMap map =
            FunctionPartition<1>({cubic}, elements).index_map();
        int num_far = 0;

        for (const std::int64_t function : map.local_to_global()) {
            const int owner =
                owner_of<1>({static_cast<int>(function)}, {cubic}, elements);

            num_far += owner > rank + 1 ? 1 : 0;
        }

        MPI_Allreduce(MPI_IN_PLACE, &num_far, 1, MPI_INT, MPI_SUM,
                      MPI_COMM_WORLD);

        REQUIRE((num_far > 0) == (size >= 3));
    }
}

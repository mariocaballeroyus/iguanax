/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/dofs/index_map.hpp>
#include <iguanax/grid/cartesian_partition.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <petscsf.h>

using iguanax::CartesianPartition;
using iguanax::IndexMap;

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

/// @brief Whether the blocks of the ranks add up to the number of indices
bool blocks_add_up(const IndexMap& map)
{
    std::int64_t total = map.num_owned();

    MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_INT64_T, MPI_SUM, map.comm());

    return total == map.num_global();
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

    // Every local index points at its owner through its global index, as
    // PETSc takes it, which may be narrower
    const std::span<const std::int64_t> global = map.local_to_global();
    std::vector<PetscInt> remote(global.size());

    for (std::size_t l = 0; l < global.size(); ++l) {
        check(PetscIntCast(global[l], &remote[l]));
    }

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

/// @brief Whether every local index of the calling rank receives, in a
///        ghost update, the global index its map gives it
bool ghosts_match_owners(const IndexMap& map)
{
    // Every rank fills the indices it owns with their global indices
    const std::array<std::int64_t, 2> range = map.owned_range();
    std::vector<PetscScalar> owned(map.num_owned());

    for (std::size_t n = 0; n < owned.size(); ++n) {
        owned[n] = static_cast<PetscScalar>(range[0] + std::int64_t(n));
    }

    const std::vector<PetscScalar> local = update_ghosts(map, owned);
    const std::span<const std::int64_t> global = map.local_to_global();

    bool match = true;

    for (std::size_t l = 0; match && l < global.size(); ++l) {
        match = local[l] == static_cast<PetscScalar>(global[l]);
    }

    return match;
}

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

} // namespace

TEST_CASE("The ghosts of an index map receive the values of their owners",
          "[index_map]")
{
    const int size = num_ranks();

    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    SECTION("Elements with a layer of neighbours, with ghosts on every side")
    {
        // 8 x 4 elements, on two rows of ranks when their number is even
        const int num_rows = (size % 2 == 0) ? 2 : 1;

        if (size / num_rows > 8) {
            SKIP("Written for at most 8 ranks in a row");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 4},
                                             {size / num_rows, num_rows});

        // The elements of each rank and one layer around them, kept inside
        // the grid, numbered locally with direction 0 fastest
        auto [begin, end] = elements.owned_box();

        for (int k = 0; k < 2; ++k) {
            begin[k] = std::max(begin[k] - 1, 0);
            end[k] = std::min(end[k] + 1, elements.num_elements(k));
        }

        std::vector<std::int64_t> global;

        // Loop over the elements e_1 of direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                global.push_back(elements.global_index({e_0, e_1}));
            }
        }

        const IndexMap map(MPI_COMM_WORLD, elements.num_elements(),
                           elements.owned_range(), global);

        REQUIRE(blocks_add_up(map));
        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }

    SECTION("Indices that no grid orders, as those of multipliers")
    {
        // Each rank owns two indices and, among several ranks, holds
        // between them the first one of the next rank as a ghost, the last
        // rank that of the first
        const std::int64_t first = 2 * rank;
        std::vector<std::int64_t> global{first, first + 1};

        if (size > 1) {
            global.insert(global.begin() + 1, (first + 2) % (2 * size));
        }

        const IndexMap map(MPI_COMM_WORLD, 2 * size, {first, first + 2},
                           global);

        REQUIRE(blocks_add_up(map));
        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }

    SECTION("A rank that owns nothing holds only ghosts")
    {
        // Rank 0 owns the three indices. Every other rank owns none and
        // holds the last and the first of them, in that order
        const std::int64_t first = (rank == 0) ? 0 : 3;
        std::vector<std::int64_t> global{2, 0};

        if (rank == 0) {
            global = {0, 1, 2};
        }

        const IndexMap map(MPI_COMM_WORLD, 3, {first, 3}, global);

        REQUIRE(blocks_add_up(map));
        REQUIRE(on_every_rank(ghosts_match_owners(map)));
    }
}

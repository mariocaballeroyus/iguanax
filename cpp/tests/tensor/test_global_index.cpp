/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/tensor/global_index.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using iguanax::global_index;

TEST_CASE("The boxes of a grid are numbered one after another",
          "[global_index]")
{
    SECTION("In one direction")
    {
        // Ranges of 2, 1 and 4 indices: the numbering is the natural one
        const std::array<std::vector<int>, 1> cuts{{{0, 2, 3, 7}}};

        for (int i_0 = 0; i_0 < 7; ++i_0) {
            CAPTURE(i_0);
            REQUIRE(global_index<1>(cuts, {i_0}) == i_0);
        }
    }

    SECTION("In two directions")
    {
        // 2 x 2 boxes of different sizes on 5 x 4 indices
        const std::array<std::vector<int>, 2> cuts{{{0, 1, 5}, {0, 3, 4}}};
        std::int64_t next = 0;

        // Loop over the boxes, with direction 0 fastest
        for (std::size_t j_1 = 0; j_1 + 1 < cuts[1].size(); ++j_1) {
            for (std::size_t j_0 = 0; j_0 + 1 < cuts[0].size(); ++j_0) {
                // Loop over the entries of the box, with direction 0 fastest
                for (int i_1 = cuts[1][j_1]; i_1 < cuts[1][j_1 + 1]; ++i_1) {
                    for (int i_0 = cuts[0][j_0]; i_0 < cuts[0][j_0 + 1];
                         ++i_0) {
                        CAPTURE(i_0, i_1);
                        REQUIRE(global_index<2>(cuts, {i_0, i_1}) == next);
                        ++next;
                    }
                }
            }
        }

        REQUIRE(next == 20);
    }

    SECTION("In three directions")
    {
        // 2 x 2 x 3 boxes of different sizes on 3 x 4 x 6 indices
        const std::array<std::vector<int>, 3> cuts{
            {{0, 2, 3}, {0, 1, 4}, {0, 2, 5, 6}}};
        std::int64_t next = 0;

        // Loop over the boxes, with direction 0 fastest
        for (std::size_t j_2 = 0; j_2 + 1 < cuts[2].size(); ++j_2) {
            for (std::size_t j_1 = 0; j_1 + 1 < cuts[1].size(); ++j_1) {
                for (std::size_t j_0 = 0; j_0 + 1 < cuts[0].size(); ++j_0) {
                    // Loop over the entries of the box, with direction 0
                    // fastest
                    for (int i_2 = cuts[2][j_2]; i_2 < cuts[2][j_2 + 1];
                         ++i_2) {
                        for (int i_1 = cuts[1][j_1]; i_1 < cuts[1][j_1 + 1];
                             ++i_1) {
                            for (int i_0 = cuts[0][j_0]; i_0 < cuts[0][j_0 + 1];
                                 ++i_0) {
                                CAPTURE(i_0, i_1, i_2);
                                REQUIRE(global_index<3>(cuts, {i_0, i_1, i_2})
                                        == next);
                                ++next;
                            }
                        }
                    }
                }
            }
        }

        REQUIRE(next == 72);
    }
}

TEST_CASE("A grid that is not cut keeps its natural numbering",
          "[global_index]")
{
    // One box of 3 x 4 x 2 indices: direction 0 fastest
    const std::array<std::vector<int>, 3> cuts{{{0, 3}, {0, 4}, {0, 2}}};

    for (int i_2 = 0; i_2 < 2; ++i_2) {
        for (int i_1 = 0; i_1 < 4; ++i_1) {
            for (int i_0 = 0; i_0 < 3; ++i_0) {
                CAPTURE(i_0, i_1, i_2);
                REQUIRE(global_index<3>(cuts, {i_0, i_1, i_2})
                        == i_0 + 3 * (i_1 + 4 * i_2));
            }
        }
    }
}

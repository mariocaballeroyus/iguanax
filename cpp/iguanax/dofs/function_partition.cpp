/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/dofs/function_partition.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "iguanax/tensor/global_index.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
FunctionPartition<d>::FunctionPartition(
    const std::array<KnotVector, d>& knot_vectors,
    const CartesianPartition<d>& elements)
    : comm_(elements.comm()), knot_vectors_(knot_vectors)
{
    // No rank may hold more functions than a 32-bit index. Every local box
    // is bounded by the widest local range of every direction
    const std::int64_t limit = std::numeric_limits<std::int64_t>::max();
    std::int64_t num_functions = 1;
    std::int64_t largest_box = 1;

    // Rank of the second range of direction k: the ranks are numbered with
    // direction 0 fastest
    int stride = 1;

    // Loop over the directions k
    for (int k = 0; k < d; ++k) {
        const KnotVector& knots = knot_vectors[k];

        if (knots.num_elements() != elements.num_elements(k)) {
            throw std::invalid_argument(
                "FunctionPartition: "
                "a knot vector has not the elements of the partition");
        }

        if (num_functions > limit / knots.num_functions()) {
            throw std::invalid_argument(
                "FunctionPartition: "
                "too many functions for 64-bit indices");
        }

        const int num_ranges = elements.num_ranks(k);
        int widest = 0;

        // A function belongs to the range of the last element of its
        // support, so a range of functions starts at the first one active
        // on the first element of the range of elements
        cuts_[k].resize(num_ranges + 1);

        // Loop over the ranges of direction k, each read from the box of a
        // rank that has it
        for (int range = 0; range < num_ranges; ++range) {
            const auto [begin, end] = elements.box_of(range * stride);

            // The functions that the range holds, from the first one active
            // on its first element to the last one active on the element
            // after its last one, or on its last one where the grid ends
            const int first = knots.first_active(begin[k]);
            const int after = std::min(end[k], knots.num_elements() - 1);
            const int last = knots.element_span(after);

            cuts_[k][range] = first;
            widest = std::max(widest, last - first + 1);
        }

        cuts_[k][num_ranges] = knots.num_functions();

        num_functions *= knots.num_functions();
        largest_box *= widest;
        stride *= num_ranges;
    }

    if (largest_box > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "FunctionPartition: "
            "too many functions per rank for 32-bit indices");
    }

    // The ranks form a grid, so one of them has the widest range of every
    // direction, and the bound is what it holds
    largest_num_local_ = static_cast<std::int32_t>(largest_box);

    // The calling rank owns, in each direction, from the first function
    // active on its first element to the first one of the next range. It
    // holds up to the last function active on the element after its last
    // one, or on its last one where the grid ends
    const auto [begin, end] = elements.owned_box();

    for (int k = 0; k < d; ++k) {
        const KnotVector& knots = knot_vectors[k];
        const bool last_range = end[k] == knots.num_elements();
        const int after = std::min(end[k], knots.num_elements() - 1);

        begin_[k] = knots.first_active(begin[k]);
        owned_end_[k] =
            last_range ? knots.num_functions() : knots.first_active(end[k]);
        local_end_[k] = knots.element_span(after) + 1;
    }
}

template<int d> requires(d >= 1 && d <= 3)
IndexMap FunctionPartition<d>::index_map() const
{
    // Number of functions, of those the calling rank owns and of those it
    // holds, whose box has w_k functions in direction k
    MultiIndex local_width;
    std::int64_t num_functions = 1;
    std::int64_t num_owned = 1;
    std::int32_t num_local = 1;

    for (int k = 0; k < d; ++k) {
        local_width[k] = local_end_[k] - begin_[k];

        num_functions *= cuts_[k].back();
        num_owned *= owned_end_[k] - begin_[k];
        num_local *= local_width[k];
    }

    // The owned functions start where the local ones do
    const std::int64_t first = global_index<d>(cuts_, begin_);

    // Global index of each local function, in the order of the local box,
    // with direction 0 fastest
    std::vector<std::int64_t> local_to_global(num_local);

    // Loop over the local functions l
    for (std::int32_t l = 0; l < num_local; ++l) {
        MultiIndex function;
        std::int32_t rest = l;

        for (int k = 0; k < d; ++k) {
            function[k] = begin_[k] + rest % local_width[k];
            rest /= local_width[k];
        }

        local_to_global[l] = global_index<d>(cuts_, function);
    }

    return IndexMap(comm_, num_functions, {first, first + num_owned},
                    std::move(local_to_global));
}

template<int d> requires(d >= 1 && d <= 3)
std::int64_t FunctionPartition<d>::first_index_of(int rank) const noexcept
{
    // First function of the box of the rank. The ranks are numbered with
    // direction 0 fastest, so the digits of the rank are the ranges of its
    // box
    MultiIndex first;
    std::int64_t num_functions = 1;
    int rest = rank;

    for (int k = 0; k < d; ++k) {
        const int num_ranges = static_cast<int>(cuts_[k].size()) - 1;

        first[k] = cuts_[k][rest % num_ranges];
        num_functions *= cuts_[k].back();
        rest /= num_ranges;
    }

    // Past the last rank there is no box, and all the functions come before
    if (rest > 0) {
        return num_functions;
    }

    return global_index<d>(cuts_, first);
}

template<int d> requires(d >= 1 && d <= 3)
int FunctionPartition<d>::owner_of(std::int64_t function) const noexcept
{
    int num_ranks = 1;

    for (int k = 0; k < d; ++k) {
        num_ranks *= static_cast<int>(cuts_[k].size()) - 1;
    }

    // The blocks follow one another in rank order, so the owner is the last
    // rank whose first index is at most that of the function. It is always
    // in [owner, end), which is halved until one rank is left
    int owner = 0;
    int end = num_ranks;

    while (end - owner > 1) {
        const int middle = owner + (end - owner) / 2;

        if (first_index_of(middle) <= function) {
            owner = middle;
        }
        else {
            end = middle;
        }
    }

    return owner;
}

template<int d> requires(d >= 1 && d <= 3)
std::size_t FunctionPartition<d>::stencil_of(
    std::int32_t row,
    const FunctionPartition& columns,
    Pattern pattern,
    std::span<const std::int64_t> shifts,
    std::vector<std::int64_t>& stencil) const
{
    // Columns that share an element with the row, in each direction: from
    // the first one active on the first element of the support of the row
    // to the last one on its last element. Across the faces of a direction
    // the columns start at the first one active on the element before the
    // support, and end at the last one active on the element after it,
    // which are those of the support itself where the grid ends
    Box shared;
    MultiIndex before;
    MultiIndex after;
    std::int32_t rest = row;

    for (int k = 0; k < d; ++k) {
        const KnotVector& row_knots = knot_vectors_[k];
        const KnotVector& column_knots = columns.knot_vectors_[k];
        const int width = owned_end_[k] - begin_[k];
        const int i_k = begin_[k] + rest % width;
        const int first_element = row_knots.first_element(i_k);
        const int last_element = row_knots.last_element(i_k);
        const int element_before = std::max(first_element - 1, 0);
        const int element_after =
            std::min(last_element + 1, column_knots.num_elements() - 1);

        shared.begin[k] = column_knots.first_active(first_element);
        shared.end[k] = column_knots.element_span(last_element) + 1;
        before[k] = column_knots.first_active(element_before);
        after[k] = column_knots.element_span(element_after) + 1;

        rest /= width;
    }

    // Boxes of columns: those that share an element with the row and then,
    // for each direction, those before them and those after them along it,
    // where there are any
    std::array<Box, 2 * d + 1> boxes;
    std::size_t num_boxes = 1;

    boxes[0] = shared;

    if (pattern == Pattern::faces) {
        for (int k = 0; k < d; ++k) {
            if (before[k] < shared.begin[k]) {
                Box& box = boxes[num_boxes++];

                box = shared;
                box.begin[k] = before[k];
                box.end[k] = shared.begin[k];
            }

            if (after[k] > shared.end[k]) {
                Box& box = boxes[num_boxes++];

                box = shared;
                box.begin[k] = shared.end[k];
                box.end[k] = after[k];
            }
        }
    }

    std::size_t num_shared = 0;
    std::size_t size = 0;

    // Loop over the boxes b of columns, the first being that of the columns
    // that share an element with the row
    for (std::size_t b = 0; b < num_boxes; ++b) {
        std::size_t num_in_box = 1;

        for (int k = 0; k < d; ++k) {
            num_in_box *= boxes[b].end[k] - boxes[b].begin[k];
        }

        if (b == 0) {
            num_shared = num_in_box;
        }

        size += num_in_box;
    }

    stencil.resize(size);

    // The global index combines, in each direction, the start s_k and width
    // w_k of the range of j_k and its place l_k in it. Only the range of
    // the first column of a box is searched: the others follow forward
    //
    // Along direction 0, the columns of one range follow one another in
    // the block of one rank: their index is j_0 plus a base that the run
    // shares, which takes the shift of that rank. The ranks are numbered
    // with direction 0 fastest, so the ranges of a column are the digits
    // of its owner
    const std::array<std::vector<int>, d>& cuts = columns.cuts_;
    const bool shifted = !shifts.empty();
    std::size_t c = 0;

    // Loop over the boxes b of columns
    for (std::size_t b = 0; b < num_boxes; ++b) {
        const Box& box = boxes[b];
        std::array<std::size_t, d> first_range;

        for (int k = 0; k < d; ++k) {
            const auto next = std::ranges::upper_bound(cuts[k], box.begin[k]);

            first_range[k] = (next - cuts[k].begin()) - 1;
        }

        if constexpr (d == 1) {
            int j_0 = box.begin[0];
            std::size_t range_0 = first_range[0];

            // Loop over the ranges of direction 0 that the columns cross
            while (j_0 < box.end[0]) {
                const int run_end = std::min(box.end[0], cuts[0][range_0 + 1]);

                // In one direction, the global index is the function index
                const std::int64_t base = shifted ? shifts[range_0] : 0;

                // Loop over the columns j_0 of the run
                for (; j_0 < run_end; ++j_0) {
                    stencil[c++] = base + j_0;
                }

                ++range_0;
            }
        }
        else if constexpr (d == 2) {
            const std::int64_t n_0 = cuts[0].back();
            const std::size_t num_ranges_0 = cuts[0].size() - 1;
            std::size_t range_1 = first_range[1];

            // Loop over the columns j_1 in direction 1
            for (int j_1 = box.begin[1]; j_1 < box.end[1]; ++j_1) {
                while (j_1 >= cuts[1][range_1 + 1]) {
                    ++range_1;
                }

                const std::int64_t s_1 = cuts[1][range_1];
                const std::int64_t w_1 = cuts[1][range_1 + 1] - s_1;
                const std::int64_t l_1 = j_1 - s_1;

                int j_0 = box.begin[0];
                std::size_t range_0 = first_range[0];

                // Loop over the ranges of direction 0 that the columns
                // cross
                while (j_0 < box.end[0]) {
                    const std::int64_t s_0 = cuts[0][range_0];
                    const std::int64_t w_0 = cuts[0][range_0 + 1] - s_0;
                    const int run_end =
                        std::min(box.end[0], cuts[0][range_0 + 1]);

                    // The index of column j_0 is base + j_0, since l_0 is
                    // j_0 - s_0
                    std::int64_t base = s_1 * n_0 + w_1 * s_0 - s_0 + w_0 * l_1;

                    if (shifted) {
                        base += shifts[range_0 + num_ranges_0 * range_1];
                    }

                    // Loop over the columns j_0 of the run
                    for (; j_0 < run_end; ++j_0) {
                        stencil[c++] = base + j_0;
                    }

                    ++range_0;
                }
            }
        }
        else {
            const std::int64_t n_0 = cuts[0].back();
            const std::int64_t n_1 = cuts[1].back();
            const std::size_t num_ranges_0 = cuts[0].size() - 1;
            const std::size_t num_ranges_1 = cuts[1].size() - 1;
            std::size_t range_2 = first_range[2];

            // Loop over the columns j_2 in direction 2
            for (int j_2 = box.begin[2]; j_2 < box.end[2]; ++j_2) {
                while (j_2 >= cuts[2][range_2 + 1]) {
                    ++range_2;
                }

                const std::int64_t s_2 = cuts[2][range_2];
                const std::int64_t w_2 = cuts[2][range_2 + 1] - s_2;
                const std::int64_t l_2 = j_2 - s_2;

                std::size_t range_1 = first_range[1];

                // Loop over the columns j_1 in direction 1
                for (int j_1 = box.begin[1]; j_1 < box.end[1]; ++j_1) {
                    while (j_1 >= cuts[1][range_1 + 1]) {
                        ++range_1;
                    }

                    const std::int64_t s_1 = cuts[1][range_1];
                    const std::int64_t w_1 = cuts[1][range_1 + 1] - s_1;
                    const std::int64_t l_1 = j_1 - s_1;

                    // The terms that do not depend on the range of j_0
                    const std::int64_t terms_before =
                        s_2 * n_0 * n_1 + w_2 * s_1 * n_0;
                    const std::size_t ranges_before =
                        num_ranges_0 * (range_1 + num_ranges_1 * range_2);

                    int j_0 = box.begin[0];
                    std::size_t range_0 = first_range[0];

                    // Loop over the ranges of direction 0 that the columns
                    // cross
                    while (j_0 < box.end[0]) {
                        const std::int64_t s_0 = cuts[0][range_0];
                        const std::int64_t w_0 = cuts[0][range_0 + 1] - s_0;
                        const int run_end =
                            std::min(box.end[0], cuts[0][range_0 + 1]);

                        // The index of column j_0 is base + j_0, since l_0
                        // is j_0 - s_0
                        std::int64_t base = terms_before + w_2 * w_1 * s_0 - s_0
                                            + w_0 * (l_1 + w_1 * l_2);

                        if (shifted) {
                            base += shifts[range_0 + ranges_before];
                        }

                        // Loop over the columns j_0 of the run
                        for (; j_0 < run_end; ++j_0) {
                            stencil[c++] = base + j_0;
                        }

                        ++range_0;
                    }
                }
            }
        }
    }

    return num_shared;
}

template class FunctionPartition<1>;
template class FunctionPartition<2>;
template class FunctionPartition<3>;

} // namespace iguanax

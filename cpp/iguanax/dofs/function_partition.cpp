/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/dofs/function_partition.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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
    : comm_(elements.comm())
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

            // The functions active on the range, from the first one active
            // on its first element to the last one on its last element
            const int first = knots.first_active(begin[k]);
            const int last = knots.element_span(end[k] - 1);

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

    // The calling rank owns, in each direction, from the first function
    // active on its first element to the first one of the next range. It
    // holds up to the last function active on its last element
    const auto [begin, end] = elements.owned_box();

    for (int k = 0; k < d; ++k) {
        const KnotVector& knots = knot_vectors[k];
        const bool last_range = end[k] == knots.num_elements();

        begin_[k] = knots.first_active(begin[k]);
        owned_end_[k] =
            last_range ? knots.num_functions() : knots.first_active(end[k]);
        local_end_[k] = knots.element_span(end[k] - 1) + 1;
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

template class FunctionPartition<1>;
template class FunctionPartition<2>;
template class FunctionPartition<3>;

} // namespace iguanax

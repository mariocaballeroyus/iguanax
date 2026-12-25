/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/spaces/mixed_function_space.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "iguanax/dofs/function_partition.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
MixedFunctionSpace<d>::MixedFunctionSpace(
    const std::vector<std::array<KnotVector, d>>& knot_vectors,
    const CartesianPartition<d>& elements)
    // The index map is empty until the functions are numbered below
    : index_map_(elements.comm(), 0, {0, 0}, {})
{
    // Every check reads data that all the ranks have, so all of them throw
    // alike
    if (knot_vectors.empty()) {
        throw std::invalid_argument("MixedFunctionSpace: "
                                    "there must be at least one field");
    }

    const std::size_t num_fields = knot_vectors.size();

    // Partition of the functions of each field, which holds its knot vectors
    // and where the ranks cut its functions, but no list of them. The
    // functions of a rank are counted from it before any space is built,
    // whose index map and lists would fill the memory
    std::vector<FunctionPartition<d>> functions;
    functions.reserve(num_fields);

    std::int64_t largest_num_local = 0;

    for (const std::array<KnotVector, d>& knots : knot_vectors) {
        functions.emplace_back(knots, elements);
        largest_num_local += functions.back().largest_num_local();
    }

    // With this bound, and a 32-bit number of ranks, the number of all the
    // functions fits a 64-bit index
    if (largest_num_local > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "MixedFunctionSpace: "
            "too many functions per rank for 32-bit indices");
    }

    fields_.reserve(num_fields);

    for (const std::array<KnotVector, d>& knots : knot_vectors) {
        fields_.emplace_back(knots, elements);

        if (!fields_.back().has_elements_of(fields_.front())) {
            throw std::invalid_argument(
                "MixedFunctionSpace: "
                "the fields must have the same elements");
        }
    }

    // The block of the calling rank starts after the functions of every
    // field that the ranks before it own
    std::int64_t num_global = 0;
    std::int64_t first = 0;
    std::int64_t num_owned = 0;
    std::size_t num_local = 0;

    for (const FunctionSpace<d>& field : fields_) {
        const IndexMap& map = field.index_map();

        num_global += map.num_global();
        first += map.owned_range()[0];
        num_owned += map.num_owned();
        num_local += map.local_to_global().size();
    }

    std::vector<std::int64_t> local_to_global;
    local_to_global.reserve(num_local);

    // First global index of the functions of field f that the rank owns
    std::int64_t first_of_field = first;

    // Loop over the fields f
    for (std::size_t f = 0; f < num_fields; ++f) {
        const IndexMap& map = fields_[f].index_map();
        const auto [first_owned, end_owned] = map.owned_range();

        // Loop over the functions of field f that the rank holds, by their
        // index in the space of the field alone
        for (const std::int64_t function : map.local_to_global()) {
            // The functions that the rank owns keep their order
            if (first_owned <= function && function < end_owned) {
                local_to_global.push_back(first_of_field
                                          + (function - first_owned));
                continue;
            }

            // For one that another rank owns, its index in the space of
            // field f counts the functions of that field before it. Those
            // of the other fields before it are the ones of the ranks
            // before its owner and, for the fields before f, also the ones
            // of its owner
            const int owner = functions[f].owner_of(function);
            std::int64_t index = function;

            // Loop over the other fields g
            for (std::size_t g = 0; g < num_fields; ++g) {
                if (g != f) {
                    index +=
                        functions[g].first_index_of(g < f ? owner + 1 : owner);
                }
            }

            local_to_global.push_back(index);
        }

        first_of_field += map.num_owned();
    }

    index_map_ =
        IndexMap(elements.comm(), num_global, {first, first + num_owned},
                 std::move(local_to_global));
}

template class MixedFunctionSpace<1>;
template class MixedFunctionSpace<2>;
template class MixedFunctionSpace<3>;

} // namespace iguanax

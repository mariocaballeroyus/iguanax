/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/dofs/dof_map.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include "iguanax/dofs/function_partition.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
DofMap<d>::DofMap(const std::array<KnotVector, d>& knot_vectors,
                  const CartesianPartition<d>& elements)
    : index_map_(FunctionPartition<d>(knot_vectors, elements).index_map())
{
    using MultiIndex = std::array<int, d>;

    // The local indices number the box of the functions that the calling
    // rank holds: in each direction, from the first one active on its first
    // element to the last one active on the element after its last one, or
    // on its last one where the grid ends, w_k of them. An element has a_k
    // active functions in direction k
    const auto [begin, end] = elements.owned_box();
    MultiIndex local_begin;
    MultiIndex local_width;
    MultiIndex active;
    std::size_t num_active = 1;

    for (int k = 0; k < d; ++k) {
        const KnotVector& knots = knot_vectors[k];
        const int after = std::min(end[k], knots.num_elements() - 1);

        local_begin[k] = knots.first_active(begin[k]);
        local_width[k] = knots.element_span(after) + 1 - local_begin[k];
        active[k] = knots.num_active();
        num_active *= active[k];
    }

    // Boxes of the elements that the rank lists: the one it owns and then,
    // for each direction where the grid goes on, the layer of elements just
    // after it, one element thick
    using Box = typename CartesianPartition<d>::Box;

    std::array<Box, d + 1> boxes;
    std::size_t num_boxes = 1;

    // In each direction the rank holds at least one function per element
    // that it lists, so those elements are no more than the functions it
    // holds, and their number fits a 32-bit index as well
    std::int32_t num_elements = elements.num_owned();

    boxes[0] = {begin, end};

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            Box& layer = boxes[num_boxes++];

            layer = {begin, end};
            layer.begin[k] = end[k];
            layer.end[k] = end[k] + 1;

            num_elements += elements.num_owned() / (end[k] - begin[k]);
        }
    }

    // Every element lists as many functions, so the lists follow one
    // another evenly
    offsets_.resize(num_elements + 1);
    dofs_.resize(num_elements * num_active);

    // Number of the element among those listed
    std::int32_t e = 0;

    // Loop over the boxes b: the elements of the rank, in the order of
    // their global indices, and then those of each layer
    for (std::size_t b = 0; b < num_boxes; ++b) {
        const Box& box = boxes[b];
        std::int32_t num_in_box = 1;

        for (int k = 0; k < d; ++k) {
            num_in_box *= box.end[k] - box.begin[k];
        }

        // Loop over the elements n of the box, with direction 0 fastest
        for (std::int32_t n = 0; n < num_in_box; ++n) {
            // First function active on the element in each direction
            MultiIndex first;
            std::int32_t rest = n;

            for (int k = 0; k < d; ++k) {
                const int width = box.end[k] - box.begin[k];

                first[k] =
                    knot_vectors[k].first_active(box.begin[k] + rest % width);
                rest /= width;
            }

            std::size_t r = e * num_active;

            offsets_[e] = r;

            // The local index of a function is its place in the local box,
            // with direction 0 fastest: one more function in direction k is
            // one stride further
            if constexpr (d == 1) {
                const std::int32_t base = first[0] - local_begin[0];

                // Loop over the active functions r_0 of direction 0
                for (int r_0 = 0; r_0 < active[0]; ++r_0) {
                    dofs_[r++] = base + r_0;
                }
            }
            else if constexpr (d == 2) {
                const std::int32_t stride_1 = local_width[0];
                const std::int32_t base =
                    (first[0] - local_begin[0])
                    + stride_1 * (first[1] - local_begin[1]);

                // Loop over the active functions r_1 of direction 1
                for (int r_1 = 0; r_1 < active[1]; ++r_1) {
                    // Loop over the active functions r_0 of direction 0
                    for (int r_0 = 0; r_0 < active[0]; ++r_0) {
                        dofs_[r++] = base + r_0 + stride_1 * r_1;
                    }
                }
            }
            else {
                const std::int32_t stride_1 = local_width[0];
                const std::int32_t stride_2 = local_width[0] * local_width[1];
                const std::int32_t base =
                    (first[0] - local_begin[0])
                    + stride_1 * (first[1] - local_begin[1])
                    + stride_2 * (first[2] - local_begin[2]);

                // Loop over the active functions r_2 of direction 2
                for (int r_2 = 0; r_2 < active[2]; ++r_2) {
                    // Loop over the active functions r_1 of direction 1
                    for (int r_1 = 0; r_1 < active[1]; ++r_1) {
                        // Loop over the active functions r_0 of direction 0
                        for (int r_0 = 0; r_0 < active[0]; ++r_0) {
                            dofs_[r++] =
                                base + r_0 + stride_1 * r_1 + stride_2 * r_2;
                        }
                    }
                }
            }

            ++e;
        }
    }

    offsets_[num_elements] = dofs_.size();
}

template class DofMap<1>;
template class DofMap<2>;
template class DofMap<3>;

} // namespace iguanax

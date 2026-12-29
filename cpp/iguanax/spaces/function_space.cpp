/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/spaces/function_space.hpp"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include <mpi.h>

#include "iguanax/basis/bspline.hpp"

namespace iguanax
{

namespace
{

// Univariate basis of each direction. A basis has no default constructor,
// so the array is built at once for each number of directions
template<int d>
std::array<BSpline, d> bases_of(const std::array<KnotVector, d>& knot_vectors)
{
    if constexpr (d == 1) {
        return {BSpline(knot_vectors[0])};
    }
    else if constexpr (d == 2) {
        return {BSpline(knot_vectors[0]), BSpline(knot_vectors[1])};
    }
    else {
        return {BSpline(knot_vectors[0]), BSpline(knot_vectors[1]),
                BSpline(knot_vectors[2])};
    }
}

} // namespace

template<int d> requires(d >= 1 && d <= 3)
FunctionSpace<d>::FunctionSpace(const std::array<KnotVector, d>& knot_vectors,
                                const CartesianPartition<d>& elements)
    : basis_(bases_of<d>(knot_vectors)),
      elements_(elements),
      functions_(knot_vectors, elements),
      dofs_(knot_vectors, elements)
{
}

template<int d> requires(d >= 1 && d <= 3)
bool FunctionSpace<d>::has_elements_of(
    const FunctionSpace& other) const noexcept
{
    // Communicators with the same ranks in the same order partition alike.
    // PETSc does not compare communicators, and this query is local
    int comparison = MPI_UNEQUAL;
    MPI_Comm_compare(elements_.comm(), other.elements_.comm(), &comparison);

    if (comparison != MPI_IDENT && comparison != MPI_CONGRUENT) {
        return false;
    }

    // Loop over the directions k
    for (int k = 0; k < d; ++k) {
        const KnotVector& knot_vector = basis_.bspline(k).knot_vector();
        const KnotVector& other_knot_vector =
            other.basis_.bspline(k).knot_vector();
        const std::span<const double> knots = knot_vector.knots();
        const std::span<const double> other_knots = other_knot_vector.knots();
        const int num_elements = knot_vector.num_elements();

        if (elements_.num_ranks(k) != other.elements_.num_ranks(k)
            || num_elements != other_knot_vector.num_elements()) {
            return false;
        }

        // Loop over the elements e of the direction: each starts at the
        // knot of its span and ends at the next one
        for (int e = 0; e < num_elements; ++e) {
            const int span = knot_vector.element_span(e);
            const int other_span = other_knot_vector.element_span(e);

            if (knots[span] != other_knots[other_span]
                || knots[span + 1] != other_knots[other_span + 1]) {
                return false;
            }
        }
    }

    return true;
}

template<int d> requires(d >= 1 && d <= 3)
void FunctionSpace<d>::dofs_across(std::int32_t element,
                                   int direction,
                                   std::vector<std::int32_t>& dofs) const
{
    assert(0 <= direction && direction < d);

    const std::span<const std::int32_t> before = dofs_.dofs_on(element);
    const std::span<const std::int32_t> after =
        dofs_.dofs_on(elements_.after(element, direction));

    // Index of the element along the direction, from its number among
    // those of the rank, which follow its box with direction 0 fastest
    const auto [begin, end] = elements_.owned_box();
    std::int32_t rest = element;

    for (int k = 0; k < direction; ++k) {
        rest /= end[k] - begin[k];
    }

    const int e_k =
        begin[direction] + rest % (end[direction] - begin[direction]);

    // The element after it starts as many functions later as the knot
    // between the two has multiplicity: those are the functions that it
    // alone has along the direction
    const KnotVector& knots = basis_.bspline(direction).knot_vector();
    const int num_new = knots.first_active(e_k + 1) - knots.first_active(e_k);

    // Functions of an element in each direction, and of the face
    std::array<int, d> num_active;
    std::array<int, d> num_across;
    std::size_t size = 1;

    for (int k = 0; k < d; ++k) {
        num_active[k] = basis_.bspline(k).knot_vector().num_active();
        num_across[k] = num_active[k] + (k == direction ? num_new : 0);
        size *= static_cast<std::size_t>(num_across[k]);
    }

    dofs.resize(size);

    // Loop over the functions u of the face, with direction 0 fastest
    for (std::size_t u = 0; u < size; ++u) {
        // Place of the function in the list of the element before, or in
        // that of the element after when only that one has it
        std::size_t rest_of_u = u;
        std::size_t place = 0;
        std::size_t stride = 1;
        bool is_new = false;

        for (int k = 0; k < d; ++k) {
            const std::size_t width = static_cast<std::size_t>(num_across[k]);
            std::size_t r_k = rest_of_u % width;

            if (k == direction
                && r_k >= static_cast<std::size_t>(num_active[k])) {
                // The element after numbers its functions from its first
                is_new = true;
                r_k -= static_cast<std::size_t>(num_new);
            }

            place += stride * r_k;
            stride *= static_cast<std::size_t>(num_active[k]);
            rest_of_u /= width;
        }

        dofs[u] = is_new ? after[place] : before[place];
    }
}

template class FunctionSpace<1>;
template class FunctionSpace<2>;
template class FunctionSpace<3>;

} // namespace iguanax

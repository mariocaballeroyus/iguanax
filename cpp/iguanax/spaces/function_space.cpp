/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/spaces/function_space.hpp"

#include <array>
#include <span>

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

template class FunctionSpace<1>;
template class FunctionSpace<2>;
template class FunctionSpace<3>;

} // namespace iguanax

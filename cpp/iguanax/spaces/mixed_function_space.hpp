/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_SPACES_MIXED_FUNCTION_SPACE_HPP
#define IGUANAX_SPACES_MIXED_FUNCTION_SPACE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "iguanax/dofs/index_map.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/knot_vector.hpp"
#include "iguanax/spaces/function_space.hpp"

namespace iguanax
{

/**
 * @brief Space of several fields on the same elements, such as the
 *        components of a velocity and a pressure: a scalar space per field,
 *        and one numbering of the functions of all of them
 *
 * Each rank owns the functions that it owns in the space of each field, and
 * its block of global indices holds those of field 0 first, then those of
 * field 1, and so on. The blocks follow one another in rank order, as PETSc
 * lays out a vector. With n_f(i) the global index of function i of field f
 * in the space of that field alone, r the rank that owns it, and b_g(r) the
 * first index of field g on rank r, or the number of its functions past the
 * last rank, the index of the function among those of all the fields is
 *
 *     n_f(i) + sum_{g < f} b_g(r + 1) + sum_{g > f} b_g(r)
 *
 * Every rank has what the formula needs, also for the functions of other
 * ranks, so nothing is communicated
 *
 * On the calling rank, the functions of a field are found among those of all
 * the fields as follows:
 *
 *  - local function l of field f, in the order of the space of the field,
 *    has the local index sum_{g < f} num_local_g + l
 *  - the functions that the rank owns of field f have consecutive global
 *    indices, in the order of the space of the field, from the start of the
 *    block of the rank plus sum_{g < f} num_owned_g
 *
 * where num_local_g and num_owned_g are the numbers of functions that the
 * rank holds and owns in the space of field g
 *
 * A field is its place in the list that the space is built from: the space
 * gives it no other meaning. It owns the spaces of its fields, and is not
 * copied, as they are not
 *
 * Distributed: each rank holds its own share of the space of every field and
 * of the index map. The shifts of the fields are replicated: one per field
 * and rank, as PETSc keeps the first index of every rank
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class MixedFunctionSpace
{
public:
    /**
     * @brief Constructs the space of several fields on a partition of their
     *        elements
     *
     * Every rank builds its share from the same arguments, without
     * communicating
     *
     * @param knot_vectors Knot vector of each direction, for each field
     * @param elements Partition of the elements among the ranks
     *
     * @pre The communicator of @p elements stays valid for the lifetime of
     *      the space
     *
     * @throws std::invalid_argument If there is no field
     * @throws std::invalid_argument If a rank could hold more functions than
     *         a 32-bit index holds: if the largest numbers of functions of
     *         each field that a rank holds add up to more
     * @throws std::invalid_argument If the fields have not the same elements
     * @throws std::invalid_argument If the knot vectors of a field define no
     *         FunctionSpace on that partition
     *
     * @note Collective
     */
    MixedFunctionSpace(
        const std::vector<std::array<KnotVector, d>>& knot_vectors,
        const CartesianPartition<d>& elements);

    MixedFunctionSpace(const MixedFunctionSpace&) = delete;
    MixedFunctionSpace& operator=(const MixedFunctionSpace&) = delete;

    /// @brief Number of fields
    int num_fields() const noexcept { return static_cast<int>(fields_.size()); }

    /**
     * @brief Space of a field, whose index map, lists and stencils number the
     *        functions of that field alone
     *
     * @param f Place of the field in the list
     *
     * @pre @p f lies in [0, num_fields())
     */
    const FunctionSpace<d>& field(int f) const noexcept
    {
        return fields_[static_cast<std::size_t>(f)];
    }

    /// @brief Distribution among the ranks of the functions of all the
    ///        fields: the rows and the columns of a matrix of the space,
    ///        and the values of a vector of it
    const IndexMap& index_map() const noexcept { return index_map_; }

    /**
     * @brief Shifts of a field: for each rank, what is added to the index
     *        of a function of the field that the rank owns, in the space of
     *        the field alone, to give its index among those of all the
     *        fields
     *
     * In the notation of the class, the shift of field f on rank r is
     *
     *     sum_{g < f} b_g(r + 1) + sum_{g > f} b_g(r)
     *
     * FunctionSpace::stencil_of() takes them, so that the stencil of a
     * function in the space of field f is numbered among the functions of
     * all the fields, also where the calling rank does not hold them
     *
     * @param f Place of the field in the list
     * @return Shift of each rank of the communicator
     *
     * @pre @p f lies in [0, num_fields())
     */
    std::span<const std::int64_t> shifts_of(int f) const noexcept
    {
        const std::size_t num_ranks = shifts_.size() / fields_.size();

        return {shifts_.data() + static_cast<std::size_t>(f) * num_ranks,
                num_ranks};
    }

private:
    /// @brief Space of each field
    std::vector<FunctionSpace<d>> fields_;

    /// @brief Index map of the functions of all the fields
    IndexMap index_map_;

    /// @brief Shift of each rank, for field 0, then for field 1, and so on
    std::vector<std::int64_t> shifts_;
};

extern template class MixedFunctionSpace<1>;
extern template class MixedFunctionSpace<2>;
extern template class MixedFunctionSpace<3>;

} // namespace iguanax

#endif // IGUANAX_SPACES_MIXED_FUNCTION_SPACE_HPP

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_DOFS_DOF_MAP_HPP
#define IGUANAX_DOFS_DOF_MAP_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "iguanax/dofs/index_map.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Degree-of-freedom map of a space on a grid: how its unknowns are
 *        distributed among the ranks, and which of them each element of the
 *        calling rank lists
 *
 * The local indices of the unknowns are stored element after element, and
 * an offset marks where those of each element start, so that elements may
 * list different numbers of them. Which elements a rank has, how they are
 * numbered and in what order each lists its unknowns are for the
 * constructor that fills the map to say
 *
 * Distributed: each rank holds the lists of its own elements, those of the
 * elements just after them, and the index map of its own unknowns
 *
 * @tparam d Number of parametric directions of the grid, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class DofMap
{
public:
    /**
     * @brief Constructs the map of a tensor-product spline space from its
     *        knot vectors and the partition of its elements
     *
     * The functions are distributed among the ranks as FunctionPartition
     * does, and the index map is the one it builds: a rank holds the
     * functions active on its elements and on the elements just after them
     * in each direction, and their local indices number their box with
     * direction 0 fastest
     *
     * A rank lists first its own elements, in the order of their global
     * indices: element e of the rank has the global index
     * owned_range()[0] + e of the partition. After them it lists the
     * elements that other ranks own just after its box, which a face joins
     * to one of its own: for each direction k in order where the grid goes
     * on, the layer of those with the index of direction k one past the box
     * and the other indices in it, with the lowest of the other directions
     * fastest, as CartesianPartition::after() numbers them. A face between
     * two elements belongs to the rank of the element before it, which so
     * lists both
     *
     * Each element lists the functions active on it, ordered as their
     * multi-indices with direction 0 fastest, as the rows of the values of a
     * tensor-product basis
     *
     * Every rank fills its map from the same arguments, without
     * communicating
     *
     * @param knot_vectors Knot vector of each direction
     * @param elements Partition of the elements among the ranks
     *
     * @pre The communicator of @p elements stays valid for the lifetime of
     *      the map
     *
     * @throws std::invalid_argument If a knot vector has not the number of
     *         elements of the partition in its direction
     * @throws std::invalid_argument If the functions are too many for 64-bit
     *         indices
     * @throws std::invalid_argument If a rank would hold more functions
     *         than a 32-bit index holds
     *
     * @note Collective
     */
    DofMap(const std::array<KnotVector, d>& knot_vectors,
           const CartesianPartition<d>& elements);

    /// @brief Distribution of the unknowns among the ranks: the block the
    ///        calling rank owns and the global index of its local unknowns
    const IndexMap& index_map() const noexcept { return index_map_; }

    /**
     * @brief Unknowns that an element lists: one of the calling rank, or
     *        one just after them
     *
     * @param element Number of the element among those that the calling
     *        rank lists: its own and then the ones just after them
     * @return Local index of each unknown, in the order it was listed
     *
     * @pre @p element lies in [0, number of elements that the calling rank
     *      lists)
     */
    std::span<const std::int32_t> dofs_on(std::int32_t element) const noexcept
    {
        const std::size_t e = static_cast<std::size_t>(element);

        return {dofs_.data() + offsets_[e], offsets_[e + 1] - offsets_[e]};
    }

private:
    /// @brief Distribution of the unknowns among the ranks
    IndexMap index_map_;

    /// @brief Start in the list of unknowns of the list of each element,
    ///        followed by the number of unknowns listed
    std::vector<std::size_t> offsets_;

    /// @brief Local index of each unknown listed, element after element
    std::vector<std::int32_t> dofs_;
};

extern template class DofMap<1>;
extern template class DofMap<2>;
extern template class DofMap<3>;

} // namespace iguanax

#endif // IGUANAX_DOFS_DOF_MAP_HPP

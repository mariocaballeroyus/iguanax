/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_GRID_ELEMENT_WEIGHTS_HPP
#define IGUANAX_GRID_ELEMENT_WEIGHTS_HPP

#include <span>
#include <vector>

#include "iguanax/grid/cartesian_partition.hpp"

namespace iguanax
{

/**
 * @brief Weight of each element of a partitioned grid, by which what is
 *        integrated on the element is multiplied
 *
 * A weight is one number per element, constant on it, finite and not
 * negative, such as the fraction of the element that lies in a domain. An
 * element of weight zero adds nothing, and a term on the face between two
 * elements reads the weights of both
 *
 * A rank holds the weights of the elements that it lists, as
 * CartesianPartition orders them: its own, which it gives, and then those
 * of the layers after its box, which the ranks that own them give and one
 * exchange brings at construction. So a rank holds the weights of the two
 * elements of every face that belongs to it. The weights are then only
 * read: other weights are another object
 *
 * Distributed: each rank holds the weights of its own elements and of the
 * layers after its box
 *
 * @tparam d Number of directions of the grid, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class ElementWeights
{
public:
    /**
     * @brief Takes the weights of the elements of the calling rank, and
     *        brings those of the layers after its box from the ranks that
     *        own them
     *
     * The values that a rank gives are checked on every rank before any
     * is exchanged, so that all the ranks throw or none does. A PETSc call
     * that fails aborts every rank, since its error is known to the calling
     * rank alone, and so does a grid with more elements than an integer of
     * PETSc holds
     *
     * @param elements Partition of the elements among the ranks
     * @param owned Weight of each element of the calling rank, in the order
     *        of their global indices
     *
     * @pre PETSc is initialized, and the communicator of @p elements stays
     *      valid for the lifetime of the weights
     *
     * @throws std::invalid_argument If a rank does not give one weight per
     *         element that it owns, which every rank then finds
     * @throws std::invalid_argument If a weight of a rank is not finite or
     *         is negative, which every rank then finds
     *
     * @note Collective
     */
    ElementWeights(const CartesianPartition<d>& elements,
                   std::span<const double> owned);

    /// @brief Partition of the elements among the ranks
    const CartesianPartition<d>& elements() const noexcept { return elements_; }

    /// @brief Weight of each element that the calling rank lists: its own,
    ///        in the order of their global indices, and then those of the
    ///        layers after its box. The two elements of the face after
    ///        element e along direction k have the weights values()[e] and
    ///        values()[elements().after(e, k)]
    std::span<const double> values() const noexcept { return values_; }

private:
    /// @brief Partition of the elements among the ranks
    CartesianPartition<d> elements_;

    /// @brief Weight of each element that the calling rank lists
    std::vector<double> values_;
};

extern template class ElementWeights<1>;
extern template class ElementWeights<2>;
extern template class ElementWeights<3>;

} // namespace iguanax

#endif // IGUANAX_GRID_ELEMENT_WEIGHTS_HPP

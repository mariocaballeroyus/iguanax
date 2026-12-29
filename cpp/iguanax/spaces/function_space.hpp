/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_SPACES_FUNCTION_SPACE_HPP
#define IGUANAX_SPACES_FUNCTION_SPACE_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/dofs/dof_map.hpp"
#include "iguanax/dofs/function_partition.hpp"
#include "iguanax/dofs/index_map.hpp"
#include "iguanax/dofs/pattern.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/knot_vector.hpp"

namespace iguanax
{

/**
 * @brief Tensor-product spline space on a partitioned grid: its basis, the
 *        partition of its elements, and the ownership and numbering of its
 *        functions, built once
 *
 * A space is what a matrix, a form or an assembly needs of the functions of
 * a discretization. Each of them takes the space, in place of knot vectors,
 * a basis, a partition and maps that would have to agree, and a vector
 * takes its index map
 *
 * Its members are of two kinds. The basis, the partition of the elements
 * and the box of the owned functions belong to a tensor-product space on a
 * box. The index map, the lists of the elements and the stencils are its
 * numbering, which a space of another kind could give as well
 *
 * The space is not copied, since a copy would repeat its index map and its
 * lists. It can be moved, so that a std::vector can hold several spaces. A
 * space that was moved from can only be destroyed
 *
 * Distributed: each rank holds the index map and the lists of its own
 * elements and of the elements just after them. The basis and the partition
 * of the elements are replicated
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class FunctionSpace
{
public:
    /**
     * @brief Constructs the space of some knot vectors on a partition of
     *        its elements
     *
     * The functions are distributed among the ranks as FunctionPartition
     * does, and every rank builds its share from the same arguments,
     * without communicating
     *
     * @param knot_vectors Knot vector of each direction
     * @param elements Partition of the elements among the ranks
     *
     * @pre The communicator of @p elements stays valid for the lifetime of
     *      the space
     *
     * @throws std::invalid_argument If the degree of a knot vector exceeds
     *         BSpline::max_degree
     * @throws std::invalid_argument If a knot vector has not the number of
     *         elements of the partition in its direction
     * @throws std::invalid_argument If the functions are too many for 64-bit
     *         indices
     * @throws std::invalid_argument If a rank would hold more functions
     *         than a 32-bit index holds
     *
     * @note Collective
     */
    FunctionSpace(const std::array<KnotVector, d>& knot_vectors,
                  const CartesianPartition<d>& elements);

    FunctionSpace(const FunctionSpace&) = delete;
    FunctionSpace& operator=(const FunctionSpace&) = delete;

    /// @brief Takes the parts of another space, which can then only be
    ///        destroyed
    FunctionSpace(FunctionSpace&&) = default;

    /// @brief Basis of the space, which a form integrates
    const TensorBSpline<d>& basis() const noexcept { return basis_; }

    /// @brief Partition of the elements among the ranks
    const CartesianPartition<d>& elements() const noexcept { return elements_; }

    /// @brief Box of the functions that the calling rank owns. Row r of a
    ///        matrix of the space is its r-th function, with direction 0
    ///        fastest
    typename FunctionPartition<d>::Box owned_functions() const noexcept
    {
        return functions_.owned_box();
    }

    /// @brief Distribution of the functions among the ranks: the block the
    ///        calling rank owns and the global index of the functions it
    ///        holds
    const IndexMap& index_map() const noexcept { return dofs_.index_map(); }

    /**
     * @brief Functions active on an element of the calling rank, or on one
     *        just after them
     *
     * A rank lists its own elements, in the order of their global indices,
     * and then the ones that other ranks own just after its box, layer
     * after layer, as DofMap orders them
     *
     * @param element Number of the element among those that the calling
     *        rank lists
     * @return Local index of each function, ordered as their multi-indices
     *         with direction 0 fastest
     *
     * @pre @p element lies in [0, number of elements that the calling rank
     *      lists)
     */
    std::span<const std::int32_t> dofs_on(std::int32_t element) const noexcept
    {
        return dofs_.dofs_on(element);
    }

    /**
     * @brief Functions of the face after an element of the calling rank
     *        along a direction: those active on the element or on the one
     *        after it
     *
     * Along the direction they run from the first function of the element
     * to the last one of the element after it: the functions of the
     * element and then those that the element after it alone has, as many
     * as the knot between them has multiplicity. No function is repeated,
     * and the forms on the faces between two elements number them so
     *
     * @param element Number of the element among those of the calling rank,
     *        in the order of their global indices
     * @param direction Direction k normal to the face
     * @param dofs Local index of each function, ordered as their
     *        multi-indices with direction 0 fastest. It is resized when
     *        necessary
     *
     * @pre @p element lies in [0, number of elements of the calling rank)
     * @pre @p direction lies in [0, d)
     * @pre The element is not the last of the grid along the direction
     */
    void dofs_across(std::int32_t element,
                     int direction,
                     std::vector<std::int32_t>& dofs) const;

    /**
     * @brief Stencil of a function that the calling rank owns: the
     *        functions of another space that a pattern pairs with it
     *
     * The functions that share an element with it come first, and with
     * Pattern::faces those of the elements before and after its support
     * follow, as FunctionPartition::stencil_of() orders them
     *
     * @param row Number of the function among those that the calling rank
     *        owns, in the order of their global indices
     * @param columns Space of the other functions
     * @param pattern Pairs of functions that the stencil takes
     * @param shifts What is added to the index of a function of the
     *        stencil, for each rank that may own it, as a space of several
     *        fields numbers the functions of one of them. Nothing is added
     *        when it is empty
     * @param stencil Global index of each function of the stencil, plus
     *        the shift of its owner. It is resized when necessary
     * @return Number of functions that share an element with the row,
     *         which the stencil lists first, with direction 0 fastest
     *
     * @pre @p row lies in [0, number of functions that the calling rank
     *      owns)
     * @pre has_elements_of(columns)
     * @pre @p shifts is empty, or has one value per rank
     */
    std::size_t stencil_of(std::int32_t row,
                           const FunctionSpace& columns,
                           Pattern pattern,
                           std::span<const std::int64_t> shifts,
                           std::vector<std::int64_t>& stencil) const
    {
        return functions_.stencil_of(row, columns.functions_, pattern, shifts,
                                     stencil);
    }

    /**
     * @brief Whether another space lies on the same elements, partitioned
     *        alike: the same breakpoints, and the same ranks in each
     *        direction of communicators with the same ranks in the same
     *        order
     *
     * Only such spaces can be the rows and the columns of a matrix, or the
     * test and trial functions of a form. Every rank finds the same answer,
     * since it compares replicated data, so a collective function may throw
     * on it
     *
     * @param other Space to compare with
     */
    bool has_elements_of(const FunctionSpace& other) const noexcept;

private:
    /// @brief Basis of the space, which holds its knot vectors
    TensorBSpline<d> basis_;

    /// @brief Partition of the elements among the ranks
    CartesianPartition<d> elements_;

    /// @brief Ownership and numbering of the functions
    FunctionPartition<d> functions_;

    /// @brief Index map of the functions, and those of each element of the
    ///        rank
    DofMap<d> dofs_;
};

extern template class FunctionSpace<1>;
extern template class FunctionSpace<2>;
extern template class FunctionSpace<3>;

} // namespace iguanax

#endif // IGUANAX_SPACES_FUNCTION_SPACE_HPP

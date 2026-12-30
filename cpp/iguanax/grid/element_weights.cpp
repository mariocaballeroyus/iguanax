/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/grid/element_weights.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

#include <mpi.h>
#include <petscis.h>
#include <petscsf.h>

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
ElementWeights<d>::ElementWeights(const CartesianPartition<d>& elements,
                                  std::span<const double> owned)
    : elements_(elements)
{
    using MultiIndex = typename CartesianPartition<d>::MultiIndex;
    using Box = typename CartesianPartition<d>::Box;

    const MPI_Comm comm = elements.comm();
    const std::size_t num_owned =
        static_cast<std::size_t>(elements.num_owned());
    const std::size_t num_listed =
        static_cast<std::size_t>(elements.num_listed());

    // What a rank gives is known to that rank alone, and a rank that threw
    // alone would leave the others waiting in the exchange. PETSc reduces
    // vectors and not flags, so every rank takes the smallest of each flag:
    // whether a rank gives one weight per element that it owns, and whether
    // its weights are finite and not negative
    std::array<int, 2> valid{owned.size() == num_owned ? 1 : 0, 1};

    for (const double weight : owned) {
        if (!std::isfinite(weight) || weight < 0.0) {
            valid[1] = 0;
        }
    }

    PetscCallMPIAbort(comm, MPI_Allreduce(MPI_IN_PLACE, valid.data(), 2,
                                          MPI_INT, MPI_MIN, comm));

    if (valid[0] == 0) {
        throw std::invalid_argument(
            "ElementWeights: "
            "every rank must give one weight per element that it owns");
    }

    if (valid[1] == 0) {
        throw std::invalid_argument(
            "ElementWeights: "
            "the weights must be finite and not negative");
    }

    // The weights of the rank, and room for those of its layers after them
    values_.resize(num_listed);
    std::copy(owned.begin(), owned.end(), values_.begin());

    // Sizes as PETSc takes them, which may be narrower. The global index of
    // an element is less than their number, so it fits as well
    PetscInt num_roots = 0;
    PetscInt num_leaves = 0;
    PetscInt num_global = 0;
    PetscCallAbort(comm, PetscIntCast(elements.num_owned(), &num_roots));
    PetscCallAbort(comm,
                   PetscIntCast(elements.num_listed() - elements.num_owned(),
                                &num_leaves));
    PetscCallAbort(comm, PetscIntCast(elements.num_elements(), &num_global));

    // Global index of each element of the layers, in the order of the list:
    // the layer of each direction where the grid goes on, which is one
    // element thick, with the lowest of the other directions fastest
    std::vector<PetscInt> global;

    global.reserve(num_listed - num_owned);

    // Loop over the directions k of the layers
    for (int k = 0; k < d; ++k) {
        const Box layer = elements.layer_after(k);
        std::int32_t num_in_layer = 1;

        for (int l = 0; l < d; ++l) {
            num_in_layer *= layer.end[l] - layer.begin[l];
        }

        // Loop over the elements n of the layer, with direction 0 fastest
        for (std::int32_t n = 0; n < num_in_layer; ++n) {
            MultiIndex element;
            std::int32_t rest = n;

            for (int l = 0; l < d; ++l) {
                const int width = layer.end[l] - layer.begin[l];

                element[l] = layer.begin[l] + rest % width;
                rest /= width;
            }

            global.push_back(
                static_cast<PetscInt>(elements.global_index(element)));
        }
    }

    // Every element of a layer is a leaf of the weight that its owner
    // holds, found by its global index among the blocks of the ranks, which
    // follow one another in rank order. The owners hold their weights at
    // the start of the values, and the leaves follow them, in their order
    PetscLayout layout = nullptr;
    PetscSF star_forest = nullptr;
    PetscCallAbort(comm, PetscLayoutCreateFromSizes(comm, num_roots, num_global,
                                                    1, &layout));
    PetscCallAbort(comm, PetscSFCreate(comm, &star_forest));
    PetscCallAbort(comm, PetscSFSetGraphLayout(star_forest, layout, num_leaves,
                                               nullptr, PETSC_COPY_VALUES,
                                               global.data()));

    PetscCallAbort(comm,
                   PetscSFBcastBegin(star_forest, MPI_DOUBLE, values_.data(),
                                     values_.data() + num_owned, MPI_REPLACE));
    PetscCallAbort(comm,
                   PetscSFBcastEnd(star_forest, MPI_DOUBLE, values_.data(),
                                   values_.data() + num_owned, MPI_REPLACE));

    // The weights are not exchanged again, so nothing of PETSc is kept
    PetscCallAbort(comm, PetscSFDestroy(&star_forest));
    PetscCallAbort(comm, PetscLayoutDestroy(&layout));
}

template class ElementWeights<1>;
template class ElementWeights<2>;
template class ElementWeights<3>;

} // namespace iguanax

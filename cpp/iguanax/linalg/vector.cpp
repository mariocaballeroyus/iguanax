/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/linalg/vector.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>
#include <type_traits>
#include <vector>

#include <Eigen/Core>

namespace iguanax
{

// The local values are given as double, so PETSc must store double too
static_assert(std::is_same_v<PetscScalar, double>);

Vector::Vector(const IndexMap& index_map)
    : comm_(index_map.comm()),
      vec_(nullptr),
      star_forest_(nullptr),
      local_values_(index_map.num_local(), 0.0)
{
    // Sizes as PETSc takes them, which may be narrower
    PetscInt num_owned = 0;
    PetscInt num_global = 0;
    PetscInt num_local = 0;
    PetscCallAbort(comm_, PetscIntCast(index_map.num_owned(), &num_owned));
    PetscCallAbort(comm_, PetscIntCast(index_map.num_global(), &num_global));
    PetscCallAbort(comm_, PetscIntCast(index_map.num_local(), &num_local));

    PetscCallAbort(comm_, VecCreate(comm_, &vec_));
    PetscCallAbort(comm_, VecSetSizes(vec_, num_owned, num_global));
    PetscCallAbort(comm_, VecSetType(vec_, VECSTANDARD));
    PetscCallAbort(comm_, VecSetFromOptions(vec_));
    PetscCallAbort(comm_, VecZeroEntries(vec_));

    // Local indices go to their global indices, which fit since the sizes do
    const std::span<const std::int64_t> local_to_global =
        index_map.local_to_global();
    std::vector<PetscInt> global(local_to_global.size());

    for (std::size_t l = 0; l < local_to_global.size(); ++l) {
        global[l] = static_cast<PetscInt>(local_to_global[l]);
    }

    // The vector keeps its own reference to the mapping
    ISLocalToGlobalMapping mapping = nullptr;
    PetscCallAbort(
        comm_, ISLocalToGlobalMappingCreate(comm_, 1, num_local, global.data(),
                                            PETSC_COPY_VALUES, &mapping));
    PetscCallAbort(comm_, VecSetLocalToGlobalMapping(vec_, mapping));
    PetscCallAbort(comm_, ISLocalToGlobalMappingDestroy(&mapping));

    // Every local index is a leaf of the value that its owner holds, found
    // by its global index in the layout of the vector. Nothing is
    // communicated until the first update
    PetscLayout layout = nullptr;
    PetscCallAbort(comm_, VecGetLayout(vec_, &layout));
    PetscCallAbort(comm_, PetscSFCreate(comm_, &star_forest_));
    PetscCallAbort(comm_, PetscSFSetGraphLayout(star_forest_, layout, num_local,
                                                nullptr, PETSC_COPY_VALUES,
                                                global.data()));
}

Vector::Vector(MPI_Comm comm,
               Vec vec,
               PetscSF star_forest,
               std::size_t num_local)
    : comm_(comm),
      vec_(vec),
      star_forest_(star_forest),
      local_values_(num_local, 0.0)
{
}

Vector::~Vector()
{
    PetscCallAbort(comm_, PetscSFDestroy(&star_forest_));
    PetscCallAbort(comm_, VecDestroy(&vec_));
}

Vector Vector::duplicate() const
{
    // A PETSc vector with the layout and the local-to-global mapping of
    // this one
    Vec vec = nullptr;
    PetscCallAbort(comm_, VecDuplicate(vec_, &vec));
    PetscCallAbort(comm_, VecZeroEntries(vec));

    // One more reference to the star forest, for the new vector to destroy
    PetscCallAbort(comm_, PetscObjectReference(
                              reinterpret_cast<PetscObject>(star_forest_)));

    return Vector(comm_, vec, star_forest_, local_values_.size());
}

void Vector::finalize()
{
    // A rank that added nothing still takes part, with zeros
    added_.resize(local_values_.size(), 0.0);

    // Every local index is a leaf of the value that its owner holds: the
    // owner adds up what its own index and its ghosts on other ranks took
    PetscScalar* owned = nullptr;
    PetscCallAbort(comm_, VecGetArray(vec_, &owned));

    PetscCallAbort(comm_, PetscSFReduceBegin(star_forest_, MPIU_SCALAR,
                                             added_.data(), owned, MPIU_SUM));
    PetscCallAbort(comm_, PetscSFReduceEnd(star_forest_, MPIU_SCALAR,
                                           added_.data(), owned, MPIU_SUM));

    PetscCallAbort(comm_, VecRestoreArray(vec_, &owned));

    std::ranges::fill(added_, 0.0);
}

void Vector::update_ghosts()
{
    const PetscScalar* owned = nullptr;
    PetscCallAbort(comm_, VecGetArrayRead(vec_, &owned));

    PetscCallAbort(comm_, PetscSFBcastBegin(star_forest_, MPIU_SCALAR, owned,
                                            local_values_.data(), MPI_REPLACE));
    PetscCallAbort(comm_, PetscSFBcastEnd(star_forest_, MPIU_SCALAR, owned,
                                          local_values_.data(), MPI_REPLACE));

    PetscCallAbort(comm_, VecRestoreArrayRead(vec_, &owned));
}

VectorBlock::VectorBlock(Vector& vector)
    : vector_(&vector), num_global_(0)
{
    PetscInt num_global = 0;
    PetscCallAbort(vector.comm_, VecGetSize(vector.vec_, &num_global));

    num_global_ = num_global;
}

void VectorBlock::add(std::span<const std::int32_t> indices,
                      const Eigen::VectorXd& values)
{
    assert(values.size() == std::ssize(indices));

    std::vector<double>& added = vector_->added_;
    added.resize(vector_->local_values_.size(), 0.0);

    for (std::size_t n = 0; n < indices.size(); ++n) {
        added[static_cast<std::size_t>(indices[n])] +=
            values[static_cast<Eigen::Index>(n)];
    }
}

} // namespace iguanax

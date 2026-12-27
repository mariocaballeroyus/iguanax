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
#include <stdexcept>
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
      local_values_(index_map.num_local(), 0.0),
      blocks_{{.num_global = index_map.num_global(), .first_local = 0}}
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

template<int d> requires(d >= 1 && d <= 3)
Vector::Vector(const MixedFunctionSpace<d>& space)
    : Vector(space.index_map())
{
    // The local functions of the fields follow one another in the index
    // map of the space
    blocks_.clear();

    std::int32_t num_local_before = 0;

    for (int f = 0; f < space.num_fields(); ++f) {
        const IndexMap& field_map = space.field(f).index_map();

        blocks_.push_back({.num_global = field_map.num_global(),
                           .first_local = num_local_before});
        num_local_before += field_map.num_local();
    }
}

Vector::Vector(MPI_Comm comm,
               Vec vec,
               PetscSF star_forest,
               std::size_t num_local,
               const std::vector<Block>& blocks)
    : comm_(comm),
      vec_(vec),
      star_forest_(star_forest),
      local_values_(num_local, 0.0),
      blocks_(blocks)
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

    return Vector(comm_, vec, star_forest_, local_values_.size(), blocks_);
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

VectorBlock Vector::block(int f)
{
    // The blocks are the same on every rank, so that all of them throw
    // alike
    if (f < 0 || f >= std::ssize(blocks_)) {
        throw std::invalid_argument("Vector: "
                                    "the vector has no block of that field");
    }

    return VectorBlock(*this, blocks_[static_cast<std::size_t>(f)]);
}

VectorBlock::VectorBlock(Vector& vector)
    : vector_(&vector), block_{}
{
    // The blocks are the same on every rank, so that all of them throw
    // alike
    if (vector.blocks_.size() != 1) {
        throw std::invalid_argument("VectorBlock: "
                                    "the vector must have one block");
    }

    block_ = vector.blocks_.front();
}

void VectorBlock::add(std::span<const std::int32_t> indices,
                      const Eigen::VectorXd& values)
{
    assert(values.size() == std::ssize(indices));

    std::vector<double>& added = vector_->added_;
    added.resize(vector_->local_values_.size(), 0.0);

    // Local indices in the vector: those of the field, past the local
    // functions of the fields before it
    const std::size_t first_local =
        static_cast<std::size_t>(block_.first_local);

    for (std::size_t n = 0; n < indices.size(); ++n) {
        added[first_local + static_cast<std::size_t>(indices[n])] +=
            values[static_cast<Eigen::Index>(n)];
    }
}

template Vector::Vector(const MixedFunctionSpace<1>&);
template Vector::Vector(const MixedFunctionSpace<2>&);
template Vector::Vector(const MixedFunctionSpace<3>&);

} // namespace iguanax

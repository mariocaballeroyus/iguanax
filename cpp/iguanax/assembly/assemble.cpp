/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/assembly/assemble.hpp"

#include <cstdint>

#include <Eigen/Core>

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const CartesianPartition<d>& elements,
              const DofMap<d>& test_dofs,
              const DofMap<d>& trial_dofs,
              Matrix& matrix)
{
    const auto [begin, end] = elements.owned_box();

    // Matrix of an element and scratch memory, reused by every element
    Eigen::MatrixXd workspace;
    Eigen::MatrixXd element_matrix;

    // Number of the element among those of the rank, which the maps number
    // as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.matrix_on({e_0}, workspace, element_matrix);
            matrix.add(test_dofs.dofs_on(e), trial_dofs.dofs_on(e),
                       element_matrix);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.matrix_on({e_0, e_1}, workspace, element_matrix);
                matrix.add(test_dofs.dofs_on(e), trial_dofs.dofs_on(e),
                           element_matrix);
                ++e;
            }
        }
    }
    else {
        // Loop over the elements e_2 of the rank along direction 2
        for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
            // Loop over the elements e_1 of the rank along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Loop over the elements e_0 of the rank along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    form.matrix_on({e_0, e_1, e_2}, workspace, element_matrix);
                    matrix.add(test_dofs.dofs_on(e), trial_dofs.dofs_on(e),
                               element_matrix);
                    ++e;
                }
            }
        }
    }
}

template void assemble<1>(const SeparableBilinearForm<1>&,
                          const CartesianPartition<1>&,
                          const DofMap<1>&,
                          const DofMap<1>&,
                          Matrix&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const CartesianPartition<2>&,
                          const DofMap<2>&,
                          const DofMap<2>&,
                          Matrix&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const CartesianPartition<3>&,
                          const DofMap<3>&,
                          const DofMap<3>&,
                          Matrix&);

} // namespace iguanax

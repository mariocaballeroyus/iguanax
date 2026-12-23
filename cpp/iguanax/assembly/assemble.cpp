/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/assembly/assemble.hpp"

#include <array>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <petscmat.h>
#include <petscvec.h>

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

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionPartition<d>& test_functions,
              Matrix& matrix)
{
    const auto [begin, end] = test_functions.owned_box();

    // Values of a row, reused by every one
    std::vector<double> values;

    // Number of the row among those of the rank, which follow the order of
    // its box of functions, with direction 0 fastest
    std::int32_t row = 0;

    if constexpr (d == 1) {
        // Loop over the test functions i_0 of the rank
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            form.row_of({i_0}, values);
            matrix.add_row(row, values);
            ++row;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the test functions i_1 of the rank along direction 1
        for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
            // Loop over the test functions i_0 of the rank along direction 0
            for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                form.row_of({i_0, i_1}, values);
                matrix.add_row(row, values);
                ++row;
            }
        }
    }
    else {
        // Loop over the test functions i_2 of the rank along direction 2
        for (int i_2 = begin[2]; i_2 < end[2]; ++i_2) {
            // Loop over the test functions i_1 of the rank along direction 1
            for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
                // Loop over the test functions i_0 of the rank along
                // direction 0
                for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                    form.row_of({i_0, i_1, i_2}, values);
                    matrix.add_row(row, values);
                    ++row;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const LinearForm<d>& form,
              const CartesianPartition<d>& elements,
              const DofMap<d>& test_dofs,
              const Source& source,
              Vector& vector)
{
    const auto [begin, end] = elements.owned_box();

    // Points, sources and vector of an element and scratch memory, reused
    // by every element
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd element_vector;

    // Number of the element among those of the rank, which the map numbers
    // as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.points_on({e_0}, points);
            values.resize(points.cols(), form.num_terms());
            source(points, values);
            form.vector_on({e_0}, values, workspace, element_vector);
            vector.add(test_dofs.dofs_on(e), element_vector);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);
                values.resize(points.cols(), form.num_terms());
                source(points, values);
                form.vector_on({e_0, e_1}, values, workspace, element_vector);
                vector.add(test_dofs.dofs_on(e), element_vector);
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
                    form.points_on({e_0, e_1, e_2}, points);
                    values.resize(points.cols(), form.num_terms());
                    source(points, values);
                    form.vector_on({e_0, e_1, e_2}, values, workspace,
                                   element_vector);
                    vector.add(test_dofs.dofs_on(e), element_vector);
                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              Matrix& matrix)
{
    // The sizes are the same on every rank, so that all of them throw alike
    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscCallAbort(matrix.comm(),
                   MatGetSize(matrix.mat(), &num_rows, &num_columns));

    if (num_rows != test.index_map().num_global()
        || num_columns != trial.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the matrix must have the sizes of the two spaces");
    }

    const auto [begin, end] = test.elements().owned_box();

    // Matrix of an element and scratch memory, reused by every element
    Eigen::MatrixXd workspace;
    Eigen::MatrixXd element_matrix;

    // Number of the element among those of the rank, which the spaces
    // number as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.matrix_on({e_0}, workspace, element_matrix);
            matrix.add(test.dofs_on(e), trial.dofs_on(e), element_matrix);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.matrix_on({e_0, e_1}, workspace, element_matrix);
                matrix.add(test.dofs_on(e), trial.dofs_on(e), element_matrix);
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
                    matrix.add(test.dofs_on(e), trial.dofs_on(e),
                               element_matrix);
                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              Matrix& matrix)
{
    // The size is the same on every rank, so that all of them throw alike
    PetscInt num_rows = 0;
    PetscCallAbort(matrix.comm(), MatGetSize(matrix.mat(), &num_rows, nullptr));

    if (num_rows != test.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the matrix must have the rows of the test space");
    }

    const auto [begin, end] = test.owned_functions();

    // Values of a row, reused by every one
    std::vector<double> values;

    // Number of the row among those of the rank, which follow the order of
    // its box of functions, with direction 0 fastest
    std::int32_t row = 0;

    if constexpr (d == 1) {
        // Loop over the test functions i_0 of the rank
        for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
            form.row_of({i_0}, values);
            matrix.add_row(row, values);
            ++row;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the test functions i_1 of the rank along direction 1
        for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
            // Loop over the test functions i_0 of the rank along direction 0
            for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                form.row_of({i_0, i_1}, values);
                matrix.add_row(row, values);
                ++row;
            }
        }
    }
    else {
        // Loop over the test functions i_2 of the rank along direction 2
        for (int i_2 = begin[2]; i_2 < end[2]; ++i_2) {
            // Loop over the test functions i_1 of the rank along direction 1
            for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
                // Loop over the test functions i_0 of the rank along
                // direction 0
                for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                    form.row_of({i_0, i_1, i_2}, values);
                    matrix.add_row(row, values);
                    ++row;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const LinearForm<d>& form,
              const FunctionSpace<d>& test,
              const Source& source,
              Vector& vector)
{
    // The sizes are the same on every rank, so that all of them throw alike
    PetscInt num_values = 0;
    PetscCallAbort(test.index_map().comm(),
                   VecGetSize(vector.vec(), &num_values));

    if (num_values != test.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the vector must have the size of the test space");
    }

    const auto [begin, end] = test.elements().owned_box();

    // Points, sources and vector of an element and scratch memory, reused
    // by every element
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd element_vector;

    // Number of the element among those of the rank, which the space
    // numbers as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.points_on({e_0}, points);
            values.resize(points.cols(), form.num_terms());
            source(points, values);
            form.vector_on({e_0}, values, workspace, element_vector);
            vector.add(test.dofs_on(e), element_vector);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);
                values.resize(points.cols(), form.num_terms());
                source(points, values);
                form.vector_on({e_0, e_1}, values, workspace, element_vector);
                vector.add(test.dofs_on(e), element_vector);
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
                    form.points_on({e_0, e_1, e_2}, points);
                    values.resize(points.cols(), form.num_terms());
                    source(points, values);
                    form.vector_on({e_0, e_1, e_2}, values, workspace,
                                   element_vector);
                    vector.add(test.dofs_on(e), element_vector);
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
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionPartition<1>&,
                          Matrix&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionPartition<2>&,
                          Matrix&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionPartition<3>&,
                          Matrix&);
template void assemble<1>(const LinearForm<1>&,
                          const CartesianPartition<1>&,
                          const DofMap<1>&,
                          const Source&,
                          Vector&);
template void assemble<2>(const LinearForm<2>&,
                          const CartesianPartition<2>&,
                          const DofMap<2>&,
                          const Source&,
                          Vector&);
template void assemble<3>(const LinearForm<3>&,
                          const CartesianPartition<3>&,
                          const DofMap<3>&,
                          const Source&,
                          Vector&);
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const LinearForm<1>&,
                          const FunctionSpace<1>&,
                          const Source&,
                          Vector&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const LinearForm<2>&,
                          const FunctionSpace<2>&,
                          const Source&,
                          Vector&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const LinearForm<3>&,
                          const FunctionSpace<3>&,
                          const Source&,
                          Vector&);

} // namespace iguanax

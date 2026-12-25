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
void assemble(const BilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              const Coefficient& coefficient,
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

    // Elements of the rank, which the spaces number as their box with
    // direction 0 fastest, and those of them that touch the face of the
    // grid of the form
    const typename CartesianPartition<d>::Box owned =
        test.elements().owned_box();
    const auto [begin, end] = test.elements().owned_box_on(form.face());

    // Points, coefficients and matrix of a face and scratch memory, reused
    // by every face
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd face_matrix;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on the face
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.points_on({e_0}, points);
            values.resize(points.cols(), form.num_terms());
            coefficient(points, values);
            form.matrix_on({e_0}, values, workspace, face_matrix);
            matrix.add(test.dofs_on(e), trial.dofs_on(e), face_matrix);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 on the face, along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);
                values.resize(points.cols(), form.num_terms());
                coefficient(points, values);
                form.matrix_on({e_0, e_1}, values, workspace, face_matrix);
                matrix.add(test.dofs_on(e), trial.dofs_on(e), face_matrix);
                ++e;
            }
        }
    }
    else {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 on the face, along direction 2
        for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
            // Loop over the elements e_1 along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0
                                       * ((e_1 - owned.begin[1])
                                          + width_1 * (e_2 - owned.begin[2]));

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    form.points_on({e_0, e_1, e_2}, points);
                    values.resize(points.cols(), form.num_terms());
                    coefficient(points, values);
                    form.matrix_on({e_0, e_1, e_2}, values, workspace,
                                   face_matrix);
                    matrix.add(test.dofs_on(e), trial.dofs_on(e), face_matrix);
                    ++e;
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

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest, and those of them on which the form integrates:
    // all, or for a form on a face those that touch that face of the grid
    const typename CartesianPartition<d>::Box owned =
        test.elements().owned_box();
    const auto [begin, end] =
        form.face() ? test.elements().owned_box_on(*form.face()) : owned;

    // Points, sources and vector of an element and scratch memory, reused
    // by every element
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd element_vector;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on which the form integrates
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
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 on which the form integrates, along
        // direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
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
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 on which the form integrates, along
        // direction 2
        for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
            // Loop over the elements e_1 along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0
                                       * ((e_1 - owned.begin[1])
                                          + width_1 * (e_2 - owned.begin[2]));

                // Loop over the elements e_0 of the row along direction 0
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

template<int d> requires(d >= 1 && d <= 3)
void assemble(const NitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              Matrix& matrix)
{
    // The sizes are the same on every rank, so that all of them throw alike
    PetscInt num_rows = 0;
    PetscInt num_columns = 0;
    PetscCallAbort(matrix.comm(),
                   MatGetSize(matrix.mat(), &num_rows, &num_columns));

    if (num_rows != space.index_map().num_global()
        || num_columns != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the matrix must have the size of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest, and those of them that touch the face of the
    // grid of the condition
    const typename CartesianPartition<d>::Box owned =
        space.elements().owned_box();
    const auto [begin, end] = space.elements().owned_box_on(condition.face());

    // Matrix of a face and scratch memory, reused by every face
    typename NitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd face_matrix;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on the face
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            condition.matrix_on({e_0}, workspace, face_matrix);
            matrix.add(space.dofs_on(e), space.dofs_on(e), face_matrix);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 on the face, along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                condition.matrix_on({e_0, e_1}, workspace, face_matrix);
                matrix.add(space.dofs_on(e), space.dofs_on(e), face_matrix);
                ++e;
            }
        }
    }
    else {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 on the face, along direction 2
        for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
            // Loop over the elements e_1 along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0
                                       * ((e_1 - owned.begin[1])
                                          + width_1 * (e_2 - owned.begin[2]));

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    condition.matrix_on({e_0, e_1, e_2}, workspace,
                                        face_matrix);
                    matrix.add(space.dofs_on(e), space.dofs_on(e), face_matrix);
                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const NitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ConditionData& data,
              Vector& vector)
{
    // The sizes are the same on every rank, so that all of them throw alike
    PetscInt num_values = 0;
    PetscCallAbort(space.index_map().comm(),
                   VecGetSize(vector.vec(), &num_values));

    if (num_values != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the vector must have the size of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest, and those of them that touch the face of the
    // grid of the condition
    const typename CartesianPartition<d>::Box owned =
        space.elements().owned_box();
    const auto [begin, end] = space.elements().owned_box_on(condition.face());

    // Points, data and vector of a face and scratch memory, reused by every
    // face
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    typename NitscheCondition<d>::Workspace workspace;
    Eigen::VectorXd face_vector;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on the face
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            condition.points_on({e_0}, points);
            values.resize(points.cols(), 1);
            data(points, values);
            condition.vector_on({e_0}, values, workspace, face_vector);
            vector.add(space.dofs_on(e), face_vector);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 on the face, along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                condition.points_on({e_0, e_1}, points);
                values.resize(points.cols(), 1);
                data(points, values);
                condition.vector_on({e_0, e_1}, values, workspace, face_vector);
                vector.add(space.dofs_on(e), face_vector);
                ++e;
            }
        }
    }
    else {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 on the face, along direction 2
        for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
            // Loop over the elements e_1 along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0
                                       * ((e_1 - owned.begin[1])
                                          + width_1 * (e_2 - owned.begin[2]));

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    condition.points_on({e_0, e_1, e_2}, points);
                    values.resize(points.cols(), 1);
                    data(points, values);
                    condition.vector_on({e_0, e_1, e_2}, values, workspace,
                                        face_vector);
                    vector.add(space.dofs_on(e), face_vector);
                    ++e;
                }
            }
        }
    }
}

template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const BilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          const Coefficient&,
                          Matrix&);
template void assemble<1>(const LinearForm<1>&,
                          const FunctionSpace<1>&,
                          const Source&,
                          Vector&);
template void assemble<1>(const NitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const NitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ConditionData&,
                          Vector&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const BilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          const Coefficient&,
                          Matrix&);
template void assemble<2>(const LinearForm<2>&,
                          const FunctionSpace<2>&,
                          const Source&,
                          Vector&);
template void assemble<2>(const NitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const NitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ConditionData&,
                          Vector&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const BilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          const Coefficient&,
                          Matrix&);
template void assemble<3>(const LinearForm<3>&,
                          const FunctionSpace<3>&,
                          const Source&,
                          Vector&);
template void assemble<3>(const NitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const NitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ConditionData&,
                          Vector&);

} // namespace iguanax

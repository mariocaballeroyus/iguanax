/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include "iguanax/assembly/assemble.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "iguanax/dofs/pattern.hpp"
#include "iguanax/grid/cartesian_partition.hpp"

namespace iguanax
{

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              MatrixBlock matrix)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (matrix.num_rows() != test.index_map().num_global()
        || matrix.num_columns() != trial.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the sizes of the two spaces");
    }

    const auto [begin, end] = test.elements().owned_box();

    // Matrix of an element, reused by every element
    Eigen::MatrixXd element_matrix;

    // Number of the element among those of the rank, which the spaces
    // number as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.matrix_on({e_0}, element_matrix);
            matrix.add(test.dofs_on(e), trial.dofs_on(e), element_matrix);
            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.matrix_on({e_0, e_1}, element_matrix);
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
                    form.matrix_on({e_0, e_1, e_2}, element_matrix);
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
              const FunctionSpace<d>& trial,
              const ElementWeights<d>& weights,
              MatrixBlock matrix)
{
    // The sizes and the partitions are the same on every rank, so that all
    // of them throw alike
    if (matrix.num_rows() != test.index_map().num_global()
        || matrix.num_columns() != trial.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the sizes of the two spaces");
    }

    if (weights.elements() != test.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the spaces");
    }

    const auto [begin, end] = test.elements().owned_box();

    // Weight of each element that the rank lists: its own come first, in
    // the order of its box
    const double* const weight_of = weights.values().data();

    // Matrix of an element, reused by every element
    Eigen::MatrixXd element_matrix;

    // Number of the element among those of the rank, which the spaces
    // number as their box, with direction 0 fastest
    std::int32_t e = 0;

    if constexpr (d == 1) {
        // Loop over the elements e_0 of the rank
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            const double weight = weight_of[e];

            // An element of weight zero adds nothing
            if (weight != 0.0) {
                form.matrix_on({e_0}, element_matrix);
                element_matrix *= weight;
                matrix.add(test.dofs_on(e), trial.dofs_on(e), element_matrix);
            }

            ++e;
        }
    }
    else if constexpr (d == 2) {
        // Loop over the elements e_1 of the rank along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Loop over the elements e_0 of the rank along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double weight = weight_of[e];

                // An element of weight zero adds nothing
                if (weight != 0.0) {
                    form.matrix_on({e_0, e_1}, element_matrix);
                    element_matrix *= weight;
                    matrix.add(test.dofs_on(e), trial.dofs_on(e),
                               element_matrix);
                }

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
                    const double weight = weight_of[e];

                    // An element of weight zero adds nothing
                    if (weight != 0.0) {
                        form.matrix_on({e_0, e_1, e_2}, element_matrix);
                        element_matrix *= weight;
                        matrix.add(test.dofs_on(e), trial.dofs_on(e),
                                   element_matrix);
                    }

                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SeparableBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              MatrixBlock matrix)
{
    // The sizes are the same on every rank, so that all of them throw
    // alike. The columns are checked against the form, the only one here to
    // know the trial space: a row added to a block of other columns would
    // be written past its nonzeros
    if (matrix.num_rows() != test.index_map().num_global()
        || matrix.num_columns() != form.num_trial_functions()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the sizes of the two spaces");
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
              MatrixBlock matrix)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (matrix.num_rows() != test.index_map().num_global()
        || matrix.num_columns() != trial.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the sizes of the two spaces");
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
              VectorBlock vector)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (vector.num_global() != test.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the test space");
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
void assemble(const LinearForm<d>& form,
              const FunctionSpace<d>& test,
              const Source& source,
              const ElementWeights<d>& weights,
              VectorBlock vector)
{
    // The sizes and the partitions are the same on every rank, so that all
    // of them throw alike
    if (vector.num_global() != test.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the test space");
    }

    if (weights.elements() != test.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest, and those of them on which the form integrates:
    // all, or for a form on a face those that touch that face of the grid
    const typename CartesianPartition<d>::Box owned =
        test.elements().owned_box();
    const auto [begin, end] =
        form.face() ? test.elements().owned_box_on(*form.face()) : owned;

    // Weight of each element that the rank lists: its own come first, in
    // the order of its box
    const double* const weight_of = weights.values().data();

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
            const double weight = weight_of[e];

            // An element of weight zero adds nothing, and the sources are
            // not evaluated there
            if (weight != 0.0) {
                form.points_on({e_0}, points);
                values.resize(points.cols(), form.num_terms());
                source(points, values);
                form.vector_on({e_0}, values, workspace, element_vector);
                element_vector *= weight;
                vector.add(test.dofs_on(e), element_vector);
            }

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
                const double weight = weight_of[e];

                // An element of weight zero adds nothing, and the sources
                // are not evaluated there
                if (weight != 0.0) {
                    form.points_on({e_0, e_1}, points);
                    values.resize(points.cols(), form.num_terms());
                    source(points, values);
                    form.vector_on({e_0, e_1}, values, workspace,
                                   element_vector);
                    element_vector *= weight;
                    vector.add(test.dofs_on(e), element_vector);
                }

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
                    const double weight = weight_of[e];

                    // An element of weight zero adds nothing, and the
                    // sources are not evaluated there
                    if (weight != 0.0) {
                        form.points_on({e_0, e_1, e_2}, points);
                        values.resize(points.cols(), form.num_terms());
                        source(points, values);
                        form.vector_on({e_0, e_1, e_2}, values, workspace,
                                       element_vector);
                        element_vector *= weight;
                        vector.add(test.dofs_on(e), element_vector);
                    }

                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonBilinearForm<d>& form,
              const FunctionSpace<d>& test,
              const FunctionSpace<d>& trial,
              const SkeletonCoefficient& coefficient,
              MatrixBlock matrix)
{
    // The sizes and the pattern are the same on every rank, so that all of
    // them throw alike
    if (matrix.num_rows() != test.index_map().num_global()
        || matrix.num_columns() != trial.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the sizes of the two spaces");
    }

    if (matrix.pattern() != Pattern::faces) {
        throw std::invalid_argument("assemble: "
                                    "the matrix must couple the faces");
    }

    // Elements of the rank, which the spaces number as their box with
    // direction 0 fastest, and those of them that have one after them along
    // the direction of the form: the faces between the two are those of
    // the rank
    const int k = form.direction();
    const CartesianPartition<d>& elements = test.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();
    const auto [begin, end] = elements.owned_box_before(k);

    // Points, coefficients, functions and matrix of a face and scratch
    // memory, reused by every face: they are allocated again only where
    // the number of functions of a face differs from that of the face
    // before, at knots of another multiplicity
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::MatrixXd, 3> workspace;
    Eigen::MatrixXd face_matrix;
    std::vector<std::int32_t> rows;
    std::vector<std::int32_t> columns;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 before the faces
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.points_on({e_0}, points);
            values.resize(points.cols(), form.num_terms());

            if (coefficient(e, elements.after(e, k), points, values)) {
                form.matrix_on({e_0}, values, workspace, face_matrix);
                test.dofs_across(e, k, rows);
                trial.dofs_across(e, k, columns);
                matrix.add(rows, columns, face_matrix);
            }

            ++e;
        }
    }
    else if constexpr (d == 2) {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 before the faces, along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);
                values.resize(points.cols(), form.num_terms());

                if (coefficient(e, elements.after(e, k), points, values)) {
                    form.matrix_on({e_0, e_1}, values, workspace, face_matrix);
                    test.dofs_across(e, k, rows);
                    trial.dofs_across(e, k, columns);
                    matrix.add(rows, columns, face_matrix);
                }

                ++e;
            }
        }
    }
    else {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 before the faces, along direction 2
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

                    if (coefficient(e, elements.after(e, k), points, values)) {
                        form.matrix_on({e_0, e_1, e_2}, values, workspace,
                                       face_matrix);
                        test.dofs_across(e, k, rows);
                        trial.dofs_across(e, k, columns);
                        matrix.add(rows, columns, face_matrix);
                    }

                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonLinearForm<d>& form,
              const FunctionSpace<d>& test,
              const SkeletonSource& source,
              VectorBlock vector)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (vector.num_global() != test.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the test space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest, and those of them that have one after them along
    // the direction of the form: the faces between the two are those of
    // the rank
    const int k = form.direction();
    const CartesianPartition<d>& elements = test.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();
    const auto [begin, end] = elements.owned_box_before(k);

    // Points, sources, functions and vector of a face and scratch memory,
    // reused by every face: they are allocated again only where the number
    // of functions of a face differs from that of the face before, at
    // knots of another multiplicity
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    std::array<Eigen::VectorXd, 2> workspace;
    Eigen::VectorXd face_vector;
    std::vector<std::int32_t> rows;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 before the faces
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            form.points_on({e_0}, points);
            values.resize(points.cols(), form.num_terms());

            if (source(e, elements.after(e, k), points, values)) {
                form.vector_on({e_0}, values, workspace, face_vector);
                test.dofs_across(e, k, rows);
                vector.add(rows, face_vector);
            }

            ++e;
        }
    }
    else if constexpr (d == 2) {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];

        // Loop over the elements e_1 before the faces, along direction 1
        for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
            // Number of the first element of the row among those of the
            // rank
            std::int32_t e =
                (begin[0] - owned.begin[0]) + width_0 * (e_1 - owned.begin[1]);

            // Loop over the elements e_0 of the row along direction 0
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                form.points_on({e_0, e_1}, points);
                values.resize(points.cols(), form.num_terms());

                if (source(e, elements.after(e, k), points, values)) {
                    form.vector_on({e_0, e_1}, values, workspace, face_vector);
                    test.dofs_across(e, k, rows);
                    vector.add(rows, face_vector);
                }

                ++e;
            }
        }
    }
    else {
        const std::int32_t width_0 = owned.end[0] - owned.begin[0];
        const std::int32_t width_1 = owned.end[1] - owned.begin[1];

        // Loop over the elements e_2 before the faces, along direction 2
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

                    if (source(e, elements.after(e, k), points, values)) {
                        form.vector_on({e_0, e_1, e_2}, values, workspace,
                                       face_vector);
                        test.dofs_across(e, k, rows);
                        vector.add(rows, face_vector);
                    }

                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const NitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              MatrixBlock matrix)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (matrix.num_rows() != space.index_map().num_global()
        || matrix.num_columns() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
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
              VectorBlock vector)
{
    // The sizes are the same on every rank, so that all of them throw alike
    if (vector.num_global() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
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

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ElementWeights<d>& weights,
              MatrixBlock matrix)
{
    // The sizes, the pattern and the partitions are the same on every rank,
    // so that all of them throw alike
    if (matrix.num_rows() != space.index_map().num_global()
        || matrix.num_columns() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
    }

    if (matrix.pattern() != Pattern::faces) {
        throw std::invalid_argument("assemble: "
                                    "the matrix must couple the faces");
    }

    if (weights.elements() != space.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest
    const CartesianPartition<d>& elements = space.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();

    // Weight of each element that the rank lists: its own, and then those
    // of the layers after its box
    const double* const weight_of = weights.values().data();

    // Matrix and functions of a face and scratch memory, reused by every
    // face: they are allocated again only where the number of functions of
    // a face differs from that of the face before, between directions and
    // at knots of another multiplicity
    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd face_matrix;
    std::vector<std::int32_t> dofs;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Elements of the rank that have one after them along direction k:
        // the faces between the two are those of the rank
        const auto [begin, end] = elements.owned_box_before(k);

        if constexpr (d == 1) {
            // Number of the first element among those of the rank
            std::int32_t e = begin[0] - owned.begin[0];

            // Loop over the elements e_0 before the faces
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double before = weight_of[e];
                const double after = weight_of[elements.after(e, k)];

                // A face of equal weights adds nothing
                if (before != after) {
                    condition.matrix_on(k, {e_0}, before, after, workspace,
                                        face_matrix);
                    space.dofs_across(e, k, dofs);
                    matrix.add(dofs, dofs, face_matrix);
                }

                ++e;
            }
        }
        else if constexpr (d == 2) {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];

            // Loop over the elements e_1 before the faces, along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0 * (e_1 - owned.begin[1]);

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    const double before = weight_of[e];
                    const double after = weight_of[elements.after(e, k)];

                    // A face of equal weights adds nothing
                    if (before != after) {
                        condition.matrix_on(k, {e_0, e_1}, before, after,
                                            workspace, face_matrix);
                        space.dofs_across(e, k, dofs);
                        matrix.add(dofs, dofs, face_matrix);
                    }

                    ++e;
                }
            }
        }
        else {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];
            const std::int32_t width_1 = owned.end[1] - owned.begin[1];

            // Loop over the elements e_2 before the faces, along direction 2
            for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                // Loop over the elements e_1 along direction 1
                for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                    // Number of the first element of the row among those
                    // of the rank
                    std::int32_t e =
                        (begin[0] - owned.begin[0])
                        + width_0
                              * ((e_1 - owned.begin[1])
                                 + width_1 * (e_2 - owned.begin[2]));

                    // Loop over the elements e_0 of the row along
                    // direction 0
                    for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                        const double before = weight_of[e];
                        const double after = weight_of[elements.after(e, k)];

                        // A face of equal weights adds nothing
                        if (before != after) {
                            condition.matrix_on(k, {e_0, e_1, e_2}, before,
                                                after, workspace, face_matrix);
                            space.dofs_across(e, k, dofs);
                            matrix.add(dofs, dofs, face_matrix);
                        }

                        ++e;
                    }
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ConditionData& data,
              const ElementWeights<d>& weights,
              VectorBlock vector)
{
    // The sizes and the partitions are the same on every rank, so that all
    // of them throw alike
    if (vector.num_global() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
    }

    if (weights.elements() != space.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest
    const CartesianPartition<d>& elements = space.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();

    // Weight of each element that the rank lists: its own, and then those
    // of the layers after its box
    const double* const weight_of = weights.values().data();

    // Points, data, functions and vector of a face and scratch memory,
    // reused by every face: they are allocated again only where the number
    // of functions of a face differs from that of the face before, between
    // directions and at knots of another multiplicity
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::VectorXd face_vector;
    std::vector<std::int32_t> dofs;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Elements of the rank that have one after them along direction k:
        // the faces between the two are those of the rank
        const auto [begin, end] = elements.owned_box_before(k);

        if constexpr (d == 1) {
            // Number of the first element among those of the rank
            std::int32_t e = begin[0] - owned.begin[0];

            // Loop over the elements e_0 before the faces
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double before = weight_of[e];
                const double after = weight_of[elements.after(e, k)];

                // A face of equal weights adds nothing, and its data are
                // not evaluated
                if (before != after) {
                    condition.points_on(k, {e_0}, points);
                    values.resize(points.cols(), 1);
                    data(points, values);
                    condition.vector_on(k, {e_0}, before, after, values,
                                        workspace, face_vector);
                    space.dofs_across(e, k, dofs);
                    vector.add(dofs, face_vector);
                }

                ++e;
            }
        }
        else if constexpr (d == 2) {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];

            // Loop over the elements e_1 before the faces, along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0 * (e_1 - owned.begin[1]);

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    const double before = weight_of[e];
                    const double after = weight_of[elements.after(e, k)];

                    // A face of equal weights adds nothing, and its data
                    // are not evaluated
                    if (before != after) {
                        condition.points_on(k, {e_0, e_1}, points);
                        values.resize(points.cols(), 1);
                        data(points, values);
                        condition.vector_on(k, {e_0, e_1}, before, after,
                                            values, workspace, face_vector);
                        space.dofs_across(e, k, dofs);
                        vector.add(dofs, face_vector);
                    }

                    ++e;
                }
            }
        }
        else {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];
            const std::int32_t width_1 = owned.end[1] - owned.begin[1];

            // Loop over the elements e_2 before the faces, along direction 2
            for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                // Loop over the elements e_1 along direction 1
                for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                    // Number of the first element of the row among those
                    // of the rank
                    std::int32_t e =
                        (begin[0] - owned.begin[0])
                        + width_0
                              * ((e_1 - owned.begin[1])
                                 + width_1 * (e_2 - owned.begin[2]));

                    // Loop over the elements e_0 of the row along
                    // direction 0
                    for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                        const double before = weight_of[e];
                        const double after = weight_of[elements.after(e, k)];

                        // A face of equal weights adds nothing, and its
                        // data are not evaluated
                        if (before != after) {
                            condition.points_on(k, {e_0, e_1, e_2}, points);
                            values.resize(points.cols(), 1);
                            data(points, values);
                            condition.vector_on(k, {e_0, e_1, e_2}, before,
                                                after, values, workspace,
                                                face_vector);
                            space.dofs_across(e, k, dofs);
                            vector.add(dofs, face_vector);
                        }

                        ++e;
                    }
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ClosestPoints& closest,
              const ElementWeights<d>& weights,
              MatrixBlock matrix)
{
    // The sizes, the pattern and the partitions are the same on every rank,
    // so that all of them throw alike
    if (matrix.num_rows() != space.index_map().num_global()
        || matrix.num_columns() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
    }

    if (matrix.pattern() != Pattern::faces) {
        throw std::invalid_argument("assemble: "
                                    "the matrix must couple the faces");
    }

    if (weights.elements() != space.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest
    const CartesianPartition<d>& elements = space.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();

    // Weight of each element that the rank lists: its own, and then those
    // of the layers after its box
    const double* const weight_of = weights.values().data();

    // Points, closest points, matrix and functions of a face and scratch
    // memory, reused by every face: they are allocated again only where
    // the number of functions of a face differs from that of the face
    // before, between directions and at knots of another multiplicity
    Eigen::MatrixXd points;
    Eigen::MatrixXd closest_points;
    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd face_matrix;
    std::vector<std::int32_t> dofs;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Elements of the rank that have one after them along direction k:
        // the faces between the two are those of the rank
        const auto [begin, end] = elements.owned_box_before(k);

        if constexpr (d == 1) {
            // Number of the first element among those of the rank
            std::int32_t e = begin[0] - owned.begin[0];

            // Loop over the elements e_0 before the faces
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double before = weight_of[e];
                const double after = weight_of[elements.after(e, k)];

                // A face of equal weights adds nothing, and its closest
                // points are not asked
                if (before != after) {
                    condition.points_on(k, {e_0}, points);
                    closest_points.resize(points.rows(), points.cols());
                    closest(points, closest_points);
                    condition.matrix_on(k, {e_0}, before, after, closest_points,
                                        workspace, face_matrix);
                    space.dofs_across(e, k, dofs);
                    matrix.add(dofs, dofs, face_matrix);
                }

                ++e;
            }
        }
        else if constexpr (d == 2) {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];

            // Loop over the elements e_1 before the faces, along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0 * (e_1 - owned.begin[1]);

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    const double before = weight_of[e];
                    const double after = weight_of[elements.after(e, k)];

                    // A face of equal weights adds nothing, and its
                    // closest points are not asked
                    if (before != after) {
                        condition.points_on(k, {e_0, e_1}, points);
                        closest_points.resize(points.rows(), points.cols());
                        closest(points, closest_points);
                        condition.matrix_on(k, {e_0, e_1}, before, after,
                                            closest_points, workspace,
                                            face_matrix);
                        space.dofs_across(e, k, dofs);
                        matrix.add(dofs, dofs, face_matrix);
                    }

                    ++e;
                }
            }
        }
        else {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];
            const std::int32_t width_1 = owned.end[1] - owned.begin[1];

            // Loop over the elements e_2 before the faces, along direction 2
            for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                // Loop over the elements e_1 along direction 1
                for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                    // Number of the first element of the row among those
                    // of the rank
                    std::int32_t e =
                        (begin[0] - owned.begin[0])
                        + width_0
                              * ((e_1 - owned.begin[1])
                                 + width_1 * (e_2 - owned.begin[2]));

                    // Loop over the elements e_0 of the row along
                    // direction 0
                    for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                        const double before = weight_of[e];
                        const double after = weight_of[elements.after(e, k)];

                        // A face of equal weights adds nothing, and its
                        // closest points are not asked
                        if (before != after) {
                            condition.points_on(k, {e_0, e_1, e_2}, points);
                            closest_points.resize(points.rows(), points.cols());
                            closest(points, closest_points);
                            condition.matrix_on(k, {e_0, e_1, e_2}, before,
                                                after, closest_points,
                                                workspace, face_matrix);
                            space.dofs_across(e, k, dofs);
                            matrix.add(dofs, dofs, face_matrix);
                        }

                        ++e;
                    }
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonNitscheCondition<d>& condition,
              const FunctionSpace<d>& space,
              const ClosestPoints& closest,
              const ConditionData& data,
              const ElementWeights<d>& weights,
              VectorBlock vector)
{
    // The sizes and the partitions are the same on every rank, so that all
    // of them throw alike
    if (vector.num_global() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
    }

    if (weights.elements() != space.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest
    const CartesianPartition<d>& elements = space.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();

    // Weight of each element that the rank lists: its own, and then those
    // of the layers after its box
    const double* const weight_of = weights.values().data();

    // Points, closest points, data, functions and vector of a face and
    // scratch memory, reused by every face: they are allocated again only
    // where the number of functions of a face differs from that of the
    // face before, between directions and at knots of another multiplicity
    Eigen::MatrixXd points;
    Eigen::MatrixXd closest_points;
    Eigen::MatrixXd values;
    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::VectorXd face_vector;
    std::vector<std::int32_t> dofs;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Elements of the rank that have one after them along direction k:
        // the faces between the two are those of the rank
        const auto [begin, end] = elements.owned_box_before(k);

        if constexpr (d == 1) {
            // Number of the first element among those of the rank
            std::int32_t e = begin[0] - owned.begin[0];

            // Loop over the elements e_0 before the faces
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double before = weight_of[e];
                const double after = weight_of[elements.after(e, k)];

                // A face of equal weights adds nothing, and neither its
                // closest points nor its data are asked. The data are
                // those at the closest points
                if (before != after) {
                    condition.points_on(k, {e_0}, points);
                    closest_points.resize(points.rows(), points.cols());
                    closest(points, closest_points);
                    values.resize(points.cols(), 1);
                    data(closest_points, values);
                    condition.vector_on(k, {e_0}, before, after, closest_points,
                                        values, workspace, face_vector);
                    space.dofs_across(e, k, dofs);
                    vector.add(dofs, face_vector);
                }

                ++e;
            }
        }
        else if constexpr (d == 2) {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];

            // Loop over the elements e_1 before the faces, along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0 * (e_1 - owned.begin[1]);

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    const double before = weight_of[e];
                    const double after = weight_of[elements.after(e, k)];

                    // A face of equal weights adds nothing, and neither
                    // its closest points nor its data are asked. The
                    // data are those at the closest points
                    if (before != after) {
                        condition.points_on(k, {e_0, e_1}, points);
                        closest_points.resize(points.rows(), points.cols());
                        closest(points, closest_points);
                        values.resize(points.cols(), 1);
                        data(closest_points, values);
                        condition.vector_on(k, {e_0, e_1}, before, after,
                                            closest_points, values, workspace,
                                            face_vector);
                        space.dofs_across(e, k, dofs);
                        vector.add(dofs, face_vector);
                    }

                    ++e;
                }
            }
        }
        else {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];
            const std::int32_t width_1 = owned.end[1] - owned.begin[1];

            // Loop over the elements e_2 before the faces, along direction 2
            for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                // Loop over the elements e_1 along direction 1
                for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                    // Number of the first element of the row among those
                    // of the rank
                    std::int32_t e =
                        (begin[0] - owned.begin[0])
                        + width_0
                              * ((e_1 - owned.begin[1])
                                 + width_1 * (e_2 - owned.begin[2]));

                    // Loop over the elements e_0 of the row along
                    // direction 0
                    for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                        const double before = weight_of[e];
                        const double after = weight_of[elements.after(e, k)];

                        // A face of equal weights adds nothing, and
                        // neither its closest points nor its data are
                        // asked. The data are those at the closest points
                        if (before != after) {
                            condition.points_on(k, {e_0, e_1, e_2}, points);
                            closest_points.resize(points.rows(), points.cols());
                            closest(points, closest_points);
                            values.resize(points.cols(), 1);
                            data(closest_points, values);
                            condition.vector_on(k, {e_0, e_1, e_2}, before,
                                                after, closest_points, values,
                                                workspace, face_vector);
                            space.dofs_across(e, k, dofs);
                            vector.add(dofs, face_vector);
                        }

                        ++e;
                    }
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const SkeletonGhostPenalty<d>& penalty,
              const FunctionSpace<d>& space,
              const ElementWeights<d>& weights,
              MatrixBlock matrix)
{
    // The sizes, the pattern and the partitions are the same on every rank,
    // so that all of them throw alike
    if (matrix.num_rows() != space.index_map().num_global()
        || matrix.num_columns() != space.index_map().num_global()) {
        throw std::invalid_argument(
            "assemble: "
            "the block must have the size of the space");
    }

    if (matrix.pattern() != Pattern::faces) {
        throw std::invalid_argument("assemble: "
                                    "the matrix must couple the faces");
    }

    if (weights.elements() != space.elements()) {
        throw std::invalid_argument(
            "assemble: "
            "the weights must be those of the elements of the space");
    }

    // Elements of the rank, which the space numbers as their box with
    // direction 0 fastest
    const CartesianPartition<d>& elements = space.elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();

    // Weight of each element that the rank lists: its own, and then those
    // of the layers after its box
    const double* const weight_of = weights.values().data();

    // Matrix and functions of a face, reused by every face: they are
    // allocated again only where the number of functions of a face differs
    // from that of the face before, between directions and at knots of
    // another multiplicity
    Eigen::MatrixXd face_matrix;
    std::vector<std::int32_t> dofs;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Elements of the rank that have one after them along direction k:
        // the faces between the two are those of the rank
        const auto [begin, end] = elements.owned_box_before(k);

        if constexpr (d == 1) {
            // Number of the first element among those of the rank
            std::int32_t e = begin[0] - owned.begin[0];

            // Loop over the elements e_0 before the faces
            for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                const double before = weight_of[e];
                const double after = weight_of[elements.after(e, k)];

                // A face of two weights of at least one adds nothing
                if (std::min(before, after) < 1.0) {
                    penalty.matrix_on(k, {e_0}, face_matrix);
                    space.dofs_across(e, k, dofs);
                    matrix.add(dofs, dofs, face_matrix);
                }

                ++e;
            }
        }
        else if constexpr (d == 2) {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];

            // Loop over the elements e_1 before the faces, along direction 1
            for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                // Number of the first element of the row among those of
                // the rank
                std::int32_t e = (begin[0] - owned.begin[0])
                                 + width_0 * (e_1 - owned.begin[1]);

                // Loop over the elements e_0 of the row along direction 0
                for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                    const double before = weight_of[e];
                    const double after = weight_of[elements.after(e, k)];

                    // A face of two weights of at least one adds nothing
                    if (std::min(before, after) < 1.0) {
                        penalty.matrix_on(k, {e_0, e_1}, face_matrix);
                        space.dofs_across(e, k, dofs);
                        matrix.add(dofs, dofs, face_matrix);
                    }

                    ++e;
                }
            }
        }
        else {
            const std::int32_t width_0 = owned.end[0] - owned.begin[0];
            const std::int32_t width_1 = owned.end[1] - owned.begin[1];

            // Loop over the elements e_2 before the faces, along direction 2
            for (int e_2 = begin[2]; e_2 < end[2]; ++e_2) {
                // Loop over the elements e_1 along direction 1
                for (int e_1 = begin[1]; e_1 < end[1]; ++e_1) {
                    // Number of the first element of the row among those
                    // of the rank
                    std::int32_t e =
                        (begin[0] - owned.begin[0])
                        + width_0
                              * ((e_1 - owned.begin[1])
                                 + width_1 * (e_2 - owned.begin[2]));

                    // Loop over the elements e_0 of the row along
                    // direction 0
                    for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
                        const double before = weight_of[e];
                        const double after = weight_of[elements.after(e, k)];

                        // A face of two weights of at least one adds nothing
                        if (std::min(before, after) < 1.0) {
                            penalty.matrix_on(k, {e_0, e_1, e_2}, face_matrix);
                            space.dofs_across(e, k, dofs);
                            matrix.add(dofs, dofs, face_matrix);
                        }

                        ++e;
                    }
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const MixedNitscheCondition<d>& condition,
              const MixedFunctionSpace<d>& space,
              Matrix& matrix)
{
    // The blocks of the matrix that take those of the condition. The pairs
    // of fields and the sizes are the same on every rank, so that all of
    // them throw alike, here or in Matrix::block()
    const std::size_t num_blocks =
        static_cast<std::size_t>(condition.num_blocks());
    std::vector<MatrixBlock> blocks;
    std::vector<const FunctionSpace<d>*> row_fields;
    std::vector<const FunctionSpace<d>*> column_fields;

    blocks.reserve(num_blocks);
    row_fields.reserve(num_blocks);
    column_fields.reserve(num_blocks);

    for (std::size_t b = 0; b < num_blocks; ++b) {
        const std::array<int, 2> fields =
            condition.fields_of(static_cast<int>(b));

        blocks.push_back(matrix.block(fields[0], fields[1]));
        row_fields.push_back(&space.field(fields[0]));
        column_fields.push_back(&space.field(fields[1]));

        if (blocks[b].num_rows() != row_fields[b]->index_map().num_global()
            || blocks[b].num_columns()
                   != column_fields[b]->index_map().num_global()) {
            throw std::invalid_argument(
                "assemble: "
                "the blocks must have the sizes of their fields");
        }
    }

    // Elements of the rank, which the fields number as their box with
    // direction 0 fastest, and those of them that touch the face of the
    // grid of the condition
    const CartesianPartition<d>& elements = space.field(0).elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();
    const auto [begin, end] = elements.owned_box_on(condition.face());

    // Matrices of a face and scratch memory, reused by every face
    typename MixedNitscheCondition<d>::Workspace workspace;
    std::vector<Eigen::MatrixXd> face_matrices;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on the face
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            condition.matrices_on({e_0}, workspace, face_matrices);

            // Loop over the blocks b of the condition
            for (std::size_t b = 0; b < num_blocks; ++b) {
                blocks[b].add(row_fields[b]->dofs_on(e),
                              column_fields[b]->dofs_on(e), face_matrices[b]);
            }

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
                condition.matrices_on({e_0, e_1}, workspace, face_matrices);

                // Loop over the blocks b of the condition
                for (std::size_t b = 0; b < num_blocks; ++b) {
                    blocks[b].add(row_fields[b]->dofs_on(e),
                                  column_fields[b]->dofs_on(e),
                                  face_matrices[b]);
                }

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
                    condition.matrices_on({e_0, e_1, e_2}, workspace,
                                          face_matrices);

                    // Loop over the blocks b of the condition
                    for (std::size_t b = 0; b < num_blocks; ++b) {
                        blocks[b].add(row_fields[b]->dofs_on(e),
                                      column_fields[b]->dofs_on(e),
                                      face_matrices[b]);
                    }

                    ++e;
                }
            }
        }
    }
}

template<int d> requires(d >= 1 && d <= 3)
void assemble(const MixedNitscheCondition<d>& condition,
              const MixedFunctionSpace<d>& space,
              const ConditionData& data,
              Vector& vector)
{
    // The blocks of the vector that take the vectors of the condition. The
    // fields and the sizes are the same on every rank, so that all of them
    // throw alike, here or in Vector::block()
    const std::size_t num_vectors =
        static_cast<std::size_t>(condition.num_vectors());
    std::vector<VectorBlock> blocks;
    std::vector<const FunctionSpace<d>*> fields;

    blocks.reserve(num_vectors);
    fields.reserve(num_vectors);

    for (std::size_t v = 0; v < num_vectors; ++v) {
        const int field = condition.field_of(static_cast<int>(v));

        blocks.push_back(vector.block(field));
        fields.push_back(&space.field(field));

        if (blocks[v].num_global() != fields[v]->index_map().num_global()) {
            throw std::invalid_argument(
                "assemble: "
                "the blocks must have the sizes of their fields");
        }
    }

    // Elements of the rank, which the fields number as their box with
    // direction 0 fastest, and those of them that touch the face of the
    // grid of the condition
    const CartesianPartition<d>& elements = space.field(0).elements();
    const typename CartesianPartition<d>::Box owned = elements.owned_box();
    const auto [begin, end] = elements.owned_box_on(condition.face());

    // Points, data and vectors of a face and scratch memory, reused by
    // every face
    const Eigen::Index num_imposed = condition.num_imposed();
    Eigen::MatrixXd points;
    Eigen::MatrixXd values;
    typename MixedNitscheCondition<d>::Workspace workspace;
    std::vector<Eigen::VectorXd> face_vectors;

    if constexpr (d == 1) {
        // Number of the first element among those of the rank
        std::int32_t e = begin[0] - owned.begin[0];

        // Loop over the elements e_0 on the face
        for (int e_0 = begin[0]; e_0 < end[0]; ++e_0) {
            condition.points_on({e_0}, points);
            values.resize(points.cols(), num_imposed);
            data(points, values);
            condition.vectors_on({e_0}, values, workspace, face_vectors);

            // Loop over the vectors v of the condition
            for (std::size_t v = 0; v < num_vectors; ++v) {
                blocks[v].add(fields[v]->dofs_on(e), face_vectors[v]);
            }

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
                values.resize(points.cols(), num_imposed);
                data(points, values);
                condition.vectors_on({e_0, e_1}, values, workspace,
                                     face_vectors);

                // Loop over the vectors v of the condition
                for (std::size_t v = 0; v < num_vectors; ++v) {
                    blocks[v].add(fields[v]->dofs_on(e), face_vectors[v]);
                }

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
                    values.resize(points.cols(), num_imposed);
                    data(points, values);
                    condition.vectors_on({e_0, e_1, e_2}, values, workspace,
                                         face_vectors);

                    // Loop over the vectors v of the condition
                    for (std::size_t v = 0; v < num_vectors; ++v) {
                        blocks[v].add(fields[v]->dofs_on(e), face_vectors[v]);
                    }

                    ++e;
                }
            }
        }
    }
}

template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          MatrixBlock);
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          const ElementWeights<1>&,
                          MatrixBlock);
template void assemble<1>(const SeparableBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          MatrixBlock);
template void assemble<1>(const BilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          const Coefficient&,
                          MatrixBlock);
template void assemble<1>(const LinearForm<1>&,
                          const FunctionSpace<1>&,
                          const Source&,
                          VectorBlock);
template void assemble<1>(const LinearForm<1>&,
                          const FunctionSpace<1>&,
                          const Source&,
                          const ElementWeights<1>&,
                          VectorBlock);
template void assemble<1>(const SkeletonBilinearForm<1>&,
                          const FunctionSpace<1>&,
                          const FunctionSpace<1>&,
                          const SkeletonCoefficient&,
                          MatrixBlock);
template void assemble<1>(const SkeletonLinearForm<1>&,
                          const FunctionSpace<1>&,
                          const SkeletonSource&,
                          VectorBlock);
template void assemble<1>(const NitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          MatrixBlock);
template void assemble<1>(const NitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ConditionData&,
                          VectorBlock);
template void assemble<1>(const SkeletonNitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ElementWeights<1>&,
                          MatrixBlock);
template void assemble<1>(const SkeletonNitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ConditionData&,
                          const ElementWeights<1>&,
                          VectorBlock);
template void assemble<1>(const SkeletonNitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ClosestPoints&,
                          const ElementWeights<1>&,
                          MatrixBlock);
template void assemble<1>(const SkeletonNitscheCondition<1>&,
                          const FunctionSpace<1>&,
                          const ClosestPoints&,
                          const ConditionData&,
                          const ElementWeights<1>&,
                          VectorBlock);
template void assemble<1>(const SkeletonGhostPenalty<1>&,
                          const FunctionSpace<1>&,
                          const ElementWeights<1>&,
                          MatrixBlock);
template void assemble<1>(const MixedNitscheCondition<1>&,
                          const MixedFunctionSpace<1>&,
                          Matrix&);
template void assemble<1>(const MixedNitscheCondition<1>&,
                          const MixedFunctionSpace<1>&,
                          const ConditionData&,
                          Vector&);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          MatrixBlock);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          const ElementWeights<2>&,
                          MatrixBlock);
template void assemble<2>(const SeparableBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          MatrixBlock);
template void assemble<2>(const BilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          const Coefficient&,
                          MatrixBlock);
template void assemble<2>(const LinearForm<2>&,
                          const FunctionSpace<2>&,
                          const Source&,
                          VectorBlock);
template void assemble<2>(const LinearForm<2>&,
                          const FunctionSpace<2>&,
                          const Source&,
                          const ElementWeights<2>&,
                          VectorBlock);
template void assemble<2>(const SkeletonBilinearForm<2>&,
                          const FunctionSpace<2>&,
                          const FunctionSpace<2>&,
                          const SkeletonCoefficient&,
                          MatrixBlock);
template void assemble<2>(const SkeletonLinearForm<2>&,
                          const FunctionSpace<2>&,
                          const SkeletonSource&,
                          VectorBlock);
template void assemble<2>(const NitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          MatrixBlock);
template void assemble<2>(const NitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ConditionData&,
                          VectorBlock);
template void assemble<2>(const SkeletonNitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ElementWeights<2>&,
                          MatrixBlock);
template void assemble<2>(const SkeletonNitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ConditionData&,
                          const ElementWeights<2>&,
                          VectorBlock);
template void assemble<2>(const SkeletonNitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ClosestPoints&,
                          const ElementWeights<2>&,
                          MatrixBlock);
template void assemble<2>(const SkeletonNitscheCondition<2>&,
                          const FunctionSpace<2>&,
                          const ClosestPoints&,
                          const ConditionData&,
                          const ElementWeights<2>&,
                          VectorBlock);
template void assemble<2>(const SkeletonGhostPenalty<2>&,
                          const FunctionSpace<2>&,
                          const ElementWeights<2>&,
                          MatrixBlock);
template void assemble<2>(const MixedNitscheCondition<2>&,
                          const MixedFunctionSpace<2>&,
                          Matrix&);
template void assemble<2>(const MixedNitscheCondition<2>&,
                          const MixedFunctionSpace<2>&,
                          const ConditionData&,
                          Vector&);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          MatrixBlock);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          const ElementWeights<3>&,
                          MatrixBlock);
template void assemble<3>(const SeparableBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          MatrixBlock);
template void assemble<3>(const BilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          const Coefficient&,
                          MatrixBlock);
template void assemble<3>(const LinearForm<3>&,
                          const FunctionSpace<3>&,
                          const Source&,
                          VectorBlock);
template void assemble<3>(const LinearForm<3>&,
                          const FunctionSpace<3>&,
                          const Source&,
                          const ElementWeights<3>&,
                          VectorBlock);
template void assemble<3>(const SkeletonBilinearForm<3>&,
                          const FunctionSpace<3>&,
                          const FunctionSpace<3>&,
                          const SkeletonCoefficient&,
                          MatrixBlock);
template void assemble<3>(const SkeletonLinearForm<3>&,
                          const FunctionSpace<3>&,
                          const SkeletonSource&,
                          VectorBlock);
template void assemble<3>(const NitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          MatrixBlock);
template void assemble<3>(const NitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ConditionData&,
                          VectorBlock);
template void assemble<3>(const SkeletonNitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ElementWeights<3>&,
                          MatrixBlock);
template void assemble<3>(const SkeletonNitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ConditionData&,
                          const ElementWeights<3>&,
                          VectorBlock);
template void assemble<3>(const SkeletonNitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ClosestPoints&,
                          const ElementWeights<3>&,
                          MatrixBlock);
template void assemble<3>(const SkeletonNitscheCondition<3>&,
                          const FunctionSpace<3>&,
                          const ClosestPoints&,
                          const ConditionData&,
                          const ElementWeights<3>&,
                          VectorBlock);
template void assemble<3>(const SkeletonGhostPenalty<3>&,
                          const FunctionSpace<3>&,
                          const ElementWeights<3>&,
                          MatrixBlock);
template void assemble<3>(const MixedNitscheCondition<3>&,
                          const MixedFunctionSpace<3>&,
                          Matrix&);
template void assemble<3>(const MixedNitscheCondition<3>&,
                          const MixedFunctionSpace<3>&,
                          const ConditionData&,
                          Vector&);

} // namespace iguanax

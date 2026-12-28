/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/mixed_nitsche_condition.hpp>
#include <iguanax/conditions/nitsche_condition.hpp>
#include <iguanax/dofs/index_map.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/bilinear_form.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/spaces/mixed_function_space.hpp>
#include <iguanax/tensor/global_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <mpi.h>
#include <petscmat.h>
#include <petscvec.h>

using Catch::Matchers::WithinRel;
using iguanax::assemble;
using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::divergence_conforming;
using iguanax::Face;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::ImposedField;
using iguanax::IndexMap;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::MixedFluxTerm;
using iguanax::MixedFunctionSpace;
using iguanax::MixedNitscheCondition;
using iguanax::NitscheCondition;
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::TensorBSpline;
using iguanax::Vector;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-13;

/// @brief Number of points of the rule of every direction
constexpr int num_points = 4;

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Stops every rank when a PETSc call fails
void check(PetscErrorCode code)
{
    PetscCallAbort(MPI_COMM_WORLD, code);
}

/// @brief A grid of ranks on 5 x 3 elements for each number of ranks the
///        tests run on
const std::map<int, CartesianPartition<2>::MultiIndex> grids_2d{
    {1, {1, 1}}, {2, {2, 1}}, {3, {3, 1}}, {4, {2, 2}}, {8, {4, 2}}};

/// @brief A grid of ranks on 5 x 3 x 2 elements for each number of ranks
///        the tests run on
const std::map<int, CartesianPartition<3>::MultiIndex> grids_3d{{1, {1, 1, 1}},
                                                                {2, {1, 2, 1}},
                                                                {3, {3, 1, 1}},
                                                                {4, {2, 1, 2}},
                                                                {8, {2, 2, 2}}};

/// @brief Basis of a degree over given breakpoints, each interior one
///        repeated a number of times
BSpline basis_over(int degree,
                   std::span<const double> breakpoints,
                   int multiplicity)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicity, breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Breakpoints of each direction: 8, 3 and 2 elements of unequal
///        lengths, or 5, 3 and 2 when the first direction is shortened
std::array<std::vector<double>, 3> breakpoints(bool shortened)
{
    return {shortened ? std::vector<double>{0.0, 1.0, 1.5, 3.0, 4.0, 5.0}
                      : std::vector<double>{0.0, 0.5, 1.5, 2.0, 3.0, 3.25, 4.0,
                                            6.0, 7.0},
            std::vector<double>{-1.0, 0.0, 0.25, 2.0},
            std::vector<double>{0.0, 0.5, 1.5}};
}

/// @brief Test bases of degrees 2, 1 and 1, the first with double knots
std::array<BSpline, 3> test_bases(bool shortened)
{
    const std::array<std::vector<double>, 3> points = breakpoints(shortened);

    return {basis_over(2, points[0], 2), basis_over(1, points[1], 1),
            basis_over(1, points[2], 1)};
}

/// @brief Trial bases on the same elements, of degrees 3, 2 and 1 and other
///        continuity
std::array<BSpline, 3> trial_bases(bool shortened)
{
    const std::array<std::vector<double>, 3> points = breakpoints(shortened);

    return {basis_over(3, points[0], 1), basis_over(2, points[1], 2),
            basis_over(1, points[2], 1)};
}

/// @brief Trial bases on the same elements whose first derivatives are
///        continuous, of degrees 3, 2 and 2 with simple knots: they differ
///        from the test bases in every direction
std::array<BSpline, 3> smooth_trial_bases(bool shortened)
{
    const std::array<std::vector<double>, 3> points = breakpoints(shortened);

    return {basis_over(3, points[0], 1), basis_over(2, points[1], 1),
            basis_over(2, points[2], 1)};
}

/// @brief Mass form: one term of orders zero
template<int d> std::vector<BilinearTerm<d>> mass_terms()
{
    return {BilinearTerm<d>{{}, {}, 1.0}};
}

/// @brief A form that is not symmetric: a diffusion of constant 0.5, a
///        reaction and an advection along direction 0
template<int d> std::vector<BilinearTerm<d>> general_terms()
{
    std::vector<BilinearTerm<d>> terms;

    for (int k = 0; k < d; ++k) {
        BilinearTerm<d> diffusion{{}, {}, 0.5};
        diffusion.test_orders[k] = 1;
        diffusion.trial_orders[k] = 1;
        terms.push_back(diffusion);
    }

    terms.push_back({{}, {}, 2.0});

    BilinearTerm<d> advection{{}, {}, -3.0};
    advection.trial_orders[0] = 1;
    terms.push_back(advection);

    return terms;
}

/// @brief Largest of a value over the ranks
double largest_on_any_rank(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    return value;
}

/// @brief Global matrix of a term in one direction: the integrals of every
///        test function by every trial function, each element added to the
///        rows and columns of the functions active on it
Eigen::MatrixXd univariate_matrix(const BSpline& test,
                                  const BSpline& trial,
                                  int test_order,
                                  int trial_order)
{
    const KnotVector& test_knots = test.knot_vector();
    const KnotVector& trial_knots = trial.knot_vector();
    const int num_elements = test_knots.num_elements();

    const SeparableBilinearForm<1> form(
        TensorBSpline<1>({test}), TensorBSpline<1>({trial}), {0},
        {num_elements}, Quadrature<1>({GaussLegendre(num_points)}),
        {{{test_order}, {trial_order}, 1.0}});

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(test_knots.num_functions(),
                                                   trial_knots.num_functions());
    Eigen::MatrixXd workspace;
    Eigen::MatrixXd of_element;

    for (int e = 0; e < num_elements; ++e) {
        form.matrix_on({e}, workspace, of_element);

        matrix.block(test_knots.first_active(e), trial_knots.first_active(e),
                     of_element.rows(), of_element.cols()) += of_element;
    }

    return matrix;
}

/// @brief First function of each range of functions of each direction,
///        followed by the number of functions of the direction: the cuts
///        that number the functions of a space, which start a range at the
///        first function active on the first element of a range of elements
template<int d>
std::array<std::vector<int>, d> function_cuts(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    std::array<std::vector<int>, d> cuts;

    // Rank of the second range of direction k: the ranks are numbered with
    // direction 0 fastest
    int stride = 1;

    for (int k = 0; k < d; ++k) {
        for (int range = 0; range < elements.num_ranks(k); ++range) {
            const int first_element = elements.box_of(range * stride).begin[k];

            cuts[k].push_back(knots[k].first_active(first_element));
        }

        cuts[k].push_back(knots[k].num_functions());
        stride *= elements.num_ranks(k);
    }

    return cuts;
}

/// @brief Index in each direction of every function of a space, by its
///        global index
template<int d>
std::vector<std::array<int, d>> functions_by_global_index(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    const std::array<std::vector<int>, d> cuts =
        function_cuts<d>(knots, elements);
    std::size_t num_functions = 1;

    for (int k = 0; k < d; ++k) {
        num_functions *= knots[k].num_functions();
    }

    std::vector<std::array<int, d>> functions(num_functions);

    // Loop over the functions n in their natural order, direction 0 fastest
    for (std::size_t n = 0; n < num_functions; ++n) {
        std::array<int, d> function;
        std::size_t rest = n;

        for (int k = 0; k < d; ++k) {
            function[k] = static_cast<int>(rest % knots[k].num_functions());
            rest /= knots[k].num_functions();
        }

        functions[global_index<d>(cuts, function)] = function;
    }

    return functions;
}

/// @brief A form assembled by every rank: its two spaces on a partition of
///        the elements and the rule, which give the form on the elements of
///        the rank, and the matrix, of a pattern
template<int d> struct Assembly
{
    Assembly(const std::array<KnotVector, d>& test_knots,
             const std::array<KnotVector, d>& trial_knots,
             const std::array<GaussLegendre, d>& rules,
             const CartesianPartition<d>& elements,
             Pattern pattern = Pattern::elements)
        : quadrature(rules),
          test_space(test_knots, elements),
          trial_space(trial_knots, elements),
          matrix(test_space, trial_space, pattern)
    {
    }

    /// @brief Adds a form to the matrix: its element matrices on the
    ///        elements of the rank, or the rows of the test functions that
    ///        the rank owns
    void add(std::vector<BilinearTerm<d>> terms, bool by_rows)
    {
        const SeparableBilinearForm<d> form(test_space, trial_space, quadrature,
                                            std::move(terms));

        if (by_rows) {
            assemble(form, test_space, matrix);
        }
        else {
            assemble(form, test_space, trial_space, matrix);
        }
    }

    /// @brief Rule of the elements
    Quadrature<d> quadrature;

    /// @brief Space of the test functions, the rows
    FunctionSpace<d> test_space;

    /// @brief Space of the trial functions, the columns
    FunctionSpace<d> trial_space;

    /// @brief Matrix of the two spaces
    Matrix matrix;
};

/// @brief Largest difference, over the rows of every rank, between a matrix
///        and the sum over some terms of their constants by the products of
///        one global univariate matrix per direction, relative to the
///        largest entry when it exceeds one
template<int d>
double matrix_error(const Matrix& matrix,
                    const std::array<KnotVector, d>& test_knots,
                    const std::array<KnotVector, d>& trial_knots,
                    const CartesianPartition<d>& elements,
                    const std::vector<BilinearTerm<d>>& terms,
                    const std::vector<std::array<Eigen::MatrixXd, d>>& factors)
{
    // Functions of the rows that the rank owns, in global order: in each
    // direction, from the first one active on its first element to the
    // first one of the next range of elements. And every function of the
    // columns
    const auto [begin, end] = elements.owned_box();
    std::array<int, d> first_owned;
    std::array<int, d> num_owned;

    for (int k = 0; k < d; ++k) {
        const bool last_range = end[k] == test_knots[k].num_elements();
        const int owned_end = last_range ? test_knots[k].num_functions()
                                         : test_knots[k].first_active(end[k]);

        first_owned[k] = test_knots[k].first_active(begin[k]);
        num_owned[k] = owned_end - first_owned[k];
    }

    const std::vector<std::array<int, d>> columns =
        functions_by_global_index<d>(trial_knots, elements);

    const Mat mat = matrix.mat();
    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(mat, &first_row, &last_row));

    double error = 0.0;
    double scale = 1.0;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        // Index in each direction of the function of the row, from its place
        // in the box that the rank owns, with direction 0 fastest
        std::array<int, d> i;
        PetscInt rest = row - first_row;

        for (int k = 0; k < d; ++k) {
            i[k] = first_owned[k] + static_cast<int>(rest % num_owned[k]);
            rest /= num_owned[k];
        }

        PetscInt num_columns = 0;
        const PetscInt* column_indices = nullptr;
        const PetscScalar* values = nullptr;
        check(MatGetRow(mat, row, &num_columns, &column_indices, &values));

        // Loop over the nonzeros c of the row
        for (PetscInt c = 0; c < num_columns; ++c) {
            const std::array<int, d>& j = columns[column_indices[c]];

            // sum_{t} c_t prod_{k} G_k[i_k, j_k]
            double expected = 0.0;

            for (std::size_t t = 0; t < terms.size(); ++t) {
                double product = terms[t].constant;

                for (int k = 0; k < d; ++k) {
                    product *= factors[t][k](i[k], j[k]);
                }

                expected += product;
            }

            error = std::max(error, std::abs(values[c] - expected));
            scale = std::max(scale, std::abs(expected));
        }

        check(MatRestoreRow(mat, row, &num_columns, &column_indices, &values));
    }

    return largest_on_any_rank(error) / largest_on_any_rank(scale);
}

/// @brief Largest difference, over the rows of every rank, between a form
///        assembled by elements or by rows into a matrix of a pattern and
///        the sum over its terms of the products of their global univariate
///        matrices, relative to the largest entry when it exceeds one. The
///        products are zero in the nonzeros across the faces
template<int d>
double assembly_error(const std::array<BSpline, d>& test,
                      const std::array<BSpline, d>& trial,
                      const std::array<KnotVector, d>& test_knots,
                      const std::array<KnotVector, d>& trial_knots,
                      const std::array<GaussLegendre, d>& rules,
                      const CartesianPartition<d>& elements,
                      const std::vector<BilinearTerm<d>>& terms,
                      bool by_rows,
                      Pattern pattern)
{
    Assembly<d> assembly(test_knots, trial_knots, rules, elements, pattern);

    assembly.add(terms, by_rows);
    assembly.matrix.finalize();

    // Global matrix of each term in each direction
    std::vector<std::array<Eigen::MatrixXd, d>> factors(terms.size());

    for (std::size_t t = 0; t < terms.size(); ++t) {
        for (int k = 0; k < d; ++k) {
            factors[t][k] =
                univariate_matrix(test[k], trial[k], terms[t].test_orders[k],
                                  terms[t].trial_orders[k]);
        }
    }

    return matrix_error<d>(assembly.matrix, test_knots, trial_knots, elements,
                           terms, factors);
}

/// @brief Global matrix of a term on a face of the grid, in the direction
///        normal to it: zero but for the block of the first or the last
///        element, the derivatives of the test functions at that end of the
///        grid by those of the trial functions
Eigen::MatrixXd end_matrix(const BSpline& test,
                           const BSpline& trial,
                           Side side,
                           int test_order,
                           int trial_order)
{
    const KnotVector& test_knots = test.knot_vector();
    const KnotVector& trial_knots = trial.knot_vector();
    const int element = side == Side::lower ? 0 : test_knots.num_elements() - 1;
    const int span = test_knots.element_span(element);
    const double knot =
        test_knots.knots()[side == Side::lower ? span : span + 1];

    std::vector<Eigen::MatrixXd> test_derivatives(test_order + 1);
    std::vector<Eigen::MatrixXd> trial_derivatives(trial_order + 1);
    test.derivatives_on(element, {&knot, 1}, test_derivatives);
    trial.derivatives_on(element, {&knot, 1}, trial_derivatives);

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(test_knots.num_functions(),
                                                   trial_knots.num_functions());

    matrix.block(test_knots.first_active(element),
                 trial_knots.first_active(element), test_knots.num_active(),
                 trial_knots.num_active()) =
        test_derivatives[test_order]
        * trial_derivatives[trial_order].transpose();

    return matrix;
}

/// @brief Three terms on a face normal to direction k, each with a constant
///        of its own: with l another direction, or k again in one
///        direction, their orders (test; trial) are (0; e_k), (0; 0) and
///        (e_k; e_l)
template<int d> std::vector<BilinearTerm<d>> face_terms(int k)
{
    std::vector<BilinearTerm<d>> terms(3, BilinearTerm<d>{{}, {}, 0.0});
    const int l = (k + 1) % d;

    terms[0].trial_orders[k] = 1;
    terms[0].constant = -2.5;

    terms[1].constant = 0.75;

    terms[2].test_orders[k] = 1;
    terms[2].trial_orders[l] += 1;
    terms[2].constant = -1.5;

    return terms;
}

/// @brief Largest difference, over the faces of the grid and the rows of
///        every rank, between a form on a face, assembled with a constant
///        coefficient for each term, and its reference: per term, its
///        constant and its coefficient by the product of the global
///        univariate matrices along the face and of the matrix of the end
///        of the grid across it. Two forms are assembled: that of the
///        spaces, which holds the elements of the rank on the face of the
///        grid, and one that holds that face of every element of the rank,
///        of which the assembly must take the same elements alone
template<int d>
double face_assembly_error(const std::array<BSpline, d>& test,
                           const std::array<BSpline, d>& trial,
                           const std::array<KnotVector, d>& test_knots,
                           const std::array<KnotVector, d>& trial_knots,
                           const std::array<GaussLegendre, d>& rules,
                           const CartesianPartition<d>& elements)
{
    // A coefficient for each of the three terms
    const std::array<double, 3> kappa{1.5, 0.6, -2.0};
    const auto [begin, end] = elements.owned_box();
    double error = 0.0;

    // Loop over the directions k normal to the faces. Every rank assembles
    // every face, and those away from it add nothing
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const std::vector<BilinearTerm<d>> terms = face_terms<d>(k);

            Assembly<d> of_spaces(test_knots, trial_knots, rules, elements);
            Assembly<d> of_every_element(test_knots, trial_knots, rules,
                                         elements);

            const BilinearForm<d> form(of_spaces.test_space,
                                       of_spaces.trial_space,
                                       of_spaces.quadrature, {k, side}, terms);
            const BilinearForm<d> on_every_element(
                of_spaces.test_space.basis(), of_spaces.trial_space.basis(),
                begin, end, of_spaces.quadrature, {k, side}, terms);

            const auto coefficient = [&kappa](const Eigen::MatrixXd&,
                                              Eigen::MatrixXd& values) {
                // Loop over the terms t
                for (Eigen::Index t = 0; t < values.cols(); ++t) {
                    values.col(t).setConstant(
                        kappa[static_cast<std::size_t>(t)]);
                }
            };

            assemble(form, of_spaces.test_space, of_spaces.trial_space,
                     coefficient, of_spaces.matrix);
            assemble(on_every_element, of_every_element.test_space,
                     of_every_element.trial_space, coefficient,
                     of_every_element.matrix);

            of_spaces.matrix.finalize();
            of_every_element.matrix.finalize();

            // The reference: the constant of each term by its coefficient,
            // and its global matrix in each direction
            std::vector<BilinearTerm<d>> scaled = terms;
            std::vector<std::array<Eigen::MatrixXd, d>> factors(terms.size());

            // Loop over the terms t
            for (std::size_t t = 0; t < terms.size(); ++t) {
                scaled[t].constant *= kappa[t];

                // Loop over the directions l of the term
                for (int l = 0; l < d; ++l) {
                    const int alpha = terms[t].test_orders[l];
                    const int beta = terms[t].trial_orders[l];

                    factors[t][l] =
                        l == k
                            ? end_matrix(test[l], trial[l], side, alpha, beta)
                            : univariate_matrix(test[l], trial[l], alpha, beta);
                }
            }

            error = std::max(error, matrix_error<d>(of_spaces.matrix,
                                                    test_knots, trial_knots,
                                                    elements, scaled, factors));
            error = std::max(error, matrix_error<d>(of_every_element.matrix,
                                                    test_knots, trial_knots,
                                                    elements, scaled, factors));
        }
    }

    return error;
}

/// @brief Integral of every function of a knot vector of degree p,
///        (t_{i+p+1} - t_i) / (p + 1)
std::vector<double> integrals(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> values(knot_vector.num_functions());

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        values[i] = (knots[i + degree + 1] - knots[i]) / (degree + 1);
    }

    return values;
}

/// @brief Greville abscissa of every function of a knot vector of degree p,
///        the mean of the knots t_{i+1} to t_{i+p}: the coefficients of the
///        function u in the basis
std::vector<double> greville(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int degree = knot_vector.degree();
    std::vector<double> abscissae(knot_vector.num_functions());

    for (int i = 0; i < knot_vector.num_functions(); ++i) {
        double sum = 0.0;

        for (int j = 1; j <= degree; ++j) {
            sum += knots[i + j];
        }

        abscissae[i] = sum / degree;
    }

    return abscissae;
}

/// @brief Largest difference, over the functions of every rank, between the
///        values of a vector of a space and those expected for its functions
double vector_error(
    const Vector& vector,
    const FunctionSpace<3>& space,
    const std::function<double(const std::array<int, 3>&)>& expected)
{
    const auto [begin, end] = space.owned_functions();

    const PetscScalar* owned = nullptr;
    check(VecGetArrayRead(vector.vec(), &owned));

    double error = 0.0;
    std::size_t n = 0;

    // Loop over the functions that the rank owns, in the order of their
    // global indices, with direction 0 fastest
    for (int i_2 = begin[2]; i_2 < end[2]; ++i_2) {
        for (int i_1 = begin[1]; i_1 < end[1]; ++i_1) {
            for (int i_0 = begin[0]; i_0 < end[0]; ++i_0) {
                error = std::max(
                    error, std::abs(owned[n] - expected({i_0, i_1, i_2})));
                ++n;
            }
        }
    }

    check(VecRestoreArrayRead(vector.vec(), &owned));

    return largest_on_any_rank(error);
}

/// @brief Largest difference, over the functions of every rank, between the
///        load vector of a source of one and the integrals of the functions,
///        the products of those of their directions
template<int d>
double integral_error(const std::array<KnotVector, d>& knots,
                      const Quadrature<d>& quadrature,
                      const CartesianPartition<d>& elements)
{
    const FunctionSpace<d> space(knots, elements);

    std::vector<LinearTerm<d>> terms(1);
    terms[0].test_orders.fill(0);

    const LinearForm<d> form(space, quadrature, terms);

    Vector load(space.index_map());

    assemble(
        form, space,
        [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
            values.setOnes();
        },
        load);
    load.finalize();

    std::array<std::vector<double>, d> integral;

    for (int k = 0; k < d; ++k) {
        integral[k] = integrals(knots[k]);
    }

    const auto [first, last] = space.owned_functions();

    PetscInt num_owned = 0;
    const PetscScalar* owned = nullptr;
    check(VecGetLocalSize(load.vec(), &num_owned));
    check(VecGetArrayRead(load.vec(), &owned));

    double error = 0.0;

    // Loop over the functions n that the rank owns, in the order of their
    // global indices: their box with direction 0 fastest
    for (PetscInt n = 0; n < num_owned; ++n) {
        double exact = 1.0;
        PetscInt rest = n;

        for (int k = 0; k < d; ++k) {
            const int width = last[k] - first[k];

            exact *= integral[k][first[k] + rest % width];
            rest /= width;
        }

        error = std::max(error, std::abs(owned[n] - exact));
    }

    check(VecRestoreArrayRead(load.vec(), &owned));

    return largest_on_any_rank(error);
}

/// @brief Largest difference, over the faces of the grid and the functions
///        of every rank, between the load vector of a source of one on a
///        face and the integrals of the functions over it. On a face normal
///        to direction k only the first or the last function of that
///        direction does not vanish, where it is one, so its integral is
///        the product of those of the other directions. Two forms are
///        assembled: that of the space, which holds the elements of the
///        rank on the face of the grid, and one that holds that face of
///        every element of the rank, of which the assembly must take the
///        same elements alone
template<int d>
double face_integral_error(const std::array<KnotVector, d>& knots,
                           const Quadrature<d>& quadrature,
                           const CartesianPartition<d>& elements)
{
    const FunctionSpace<d> space(knots, elements);
    const auto [owned_begin, owned_end] = elements.owned_box();

    std::vector<LinearTerm<d>> terms(1);
    terms[0].test_orders.fill(0);

    std::array<std::vector<double>, d> integral;

    for (int k = 0; k < d; ++k) {
        integral[k] = integrals(knots[k]);
    }

    const auto [first, last] = space.owned_functions();
    double error = 0.0;

    // Loop over the directions k normal to the faces. Every rank assembles
    // every face, and those away from it add nothing
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const LinearForm<d> of_space(space, quadrature, {k, side}, terms);
            const LinearForm<d> of_every_element(space.basis(), owned_begin,
                                                 owned_end, quadrature,
                                                 {k, side}, terms);

            Vector load(space.index_map());
            Vector load_of_every_element = load.duplicate();

            assemble(
                of_space, space,
                [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
                    values.setOnes();
                },
                load);
            assemble(
                of_every_element, space,
                [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
                    values.setOnes();
                },
                load_of_every_element);

            load.finalize();
            load_of_every_element.finalize();

            // The function of direction k that is one on the face
            const int on_the_face =
                side == Side::lower ? 0 : knots[k].num_functions() - 1;

            PetscInt num_owned = 0;
            const PetscScalar* owned = nullptr;
            const PetscScalar* owned_of_every_element = nullptr;
            check(VecGetLocalSize(load.vec(), &num_owned));
            check(VecGetArrayRead(load.vec(), &owned));
            check(VecGetArrayRead(load_of_every_element.vec(),
                                  &owned_of_every_element));

            // Loop over the functions n that the rank owns, in the order
            // of their global indices: their box with direction 0 fastest
            for (PetscInt n = 0; n < num_owned; ++n) {
                double exact = 1.0;
                PetscInt rest = n;

                // Loop over the directions l of the function
                for (int l = 0; l < d; ++l) {
                    const int width = last[l] - first[l];
                    const int i_l = first[l] + static_cast<int>(rest % width);

                    if (l != k) {
                        exact *= integral[l][i_l];
                    }
                    else if (i_l != on_the_face) {
                        exact = 0.0;
                    }

                    rest /= width;
                }

                error = std::max(error, std::abs(owned[n] - exact));
                error = std::max(error,
                                 std::abs(owned_of_every_element[n] - exact));
            }

            check(VecRestoreArrayRead(load.vec(), &owned));
            check(VecRestoreArrayRead(load_of_every_element.vec(),
                                      &owned_of_every_element));
        }
    }

    return largest_on_any_rank(error);
}

/// @brief Knot vectors of degrees 2, 3 and 1 on 5, 3 and 2 elements, the
///        first with double knots, or on 8 elements when the first
///        direction is not shortened. Their end elements have the lengths
///        0.5 and 1, 0.8 and 1.75, 0.4 and 1.25
std::array<KnotVector, 3> condition_knots(bool shortened)
{
    return {
        basis_over(2,
                   shortened ? std::vector<double>{0.0, 0.5, 1.5, 2.0, 3.0, 4.0}
                             : std::vector<double>{0.0, 0.5, 1.5, 2.0, 3.0,
                                                   3.25, 4.0, 6.0, 7.0},
                   2)
            .knot_vector(),
        basis_over(3, std::vector<double>{-1.0, -0.2, 0.25, 2.0}, 1)
            .knot_vector(),
        basis_over(1, std::vector<double>{0.0, 0.4, 1.65}, 1).knot_vector()};
}

/// @brief Penalty of a face of the grid for a constant of one, from the
///        knots: (p + 1)^2 / h_n with the degree and the length, along the
///        normal, of the first or the last element of that direction
double unit_penalty(const KnotVector& knot_vector, Side side)
{
    const std::span<const double> knots = knot_vector.knots();
    const int element =
        side == Side::lower ? 0 : knot_vector.num_elements() - 1;
    const int span = knot_vector.element_span(element);
    const double length = knots[span + 1] - knots[span];
    const double num_active = knot_vector.degree() + 1.0;

    return num_active * num_active / length;
}

/// @brief Flux of a conductivity tensor: every component has a derivative
///        along every direction, each with a constant of its own
template<int d> Flux<d> tensor_flux()
{
    const std::array<std::array<double, 3>, 3> conductivity{
        {{2.0, 1.0, 0.5}, {1.0, 3.0, -1.0}, {0.5, -1.0, 2.0}}};

    Flux<d> flux;

    // Loop over the components k of the flux
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the derivatives
        for (int l = 0; l < d; ++l) {
            FluxTerm<d> term{{}, conductivity[k][l]};
            term.orders[l] = 1;
            flux[k].push_back(term);
        }
    }

    return flux;
}

/// @brief Differences, relative to their norms, between the matrix and the
///        vector of the conditions of a method assembled on every face of
///        the grid, and the terms of that method written here and assembled
///        as forms on those faces. The penalty of each face is formed here
///        from the knots of its normal direction
template<int d>
std::array<double, 2> condition_assembly_errors(
    const std::array<KnotVector, d>& knots,
    const std::array<GaussLegendre, d>& rules,
    const CartesianPartition<d>& elements,
    const Flux<d>& flux,
    double theta,
    double chi)
{
    const Quadrature<d> quadrature(rules);
    const FunctionSpace<d> space(knots, elements);

    Matrix matrix(space, space);
    Matrix expected_matrix(space, space);
    Vector vector(space.index_map());
    Vector expected_vector = vector.duplicate();

    // Values to impose, no product of functions of one coordinate
    const auto data = [](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& values) {
        // Loop over the points q of the face
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            double phase = 0.3;

            // Loop over the coordinates k of the point
            for (Eigen::Index k = 0; k < points.rows(); ++k) {
                phase += static_cast<double>(k + 1) * points(k, q);
            }

            values(q, 0) = 1.5 + std::cos(phase);
        }
    };

    // A coefficient of one
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{k, side};
            const NitscheCondition<d> condition(space, quadrature, face, flux,
                                                theta, chi);

            assemble(condition, space, matrix);
            assemble(condition, space, data, vector);

            // -<F(M), N> - theta <M, F(N)> + beta <M, N> and
            // -theta <g, F(N)> + beta <g, N>, term by term, with the flux
            // F = sign sum_{j} c_j D^{gamma_j} along the outward normal
            const double sign = side == Side::lower ? -1.0 : 1.0;
            const double beta = chi * unit_penalty(knots[k], side);

            std::vector<BilinearTerm<d>> terms;
            std::vector<LinearTerm<d>> load_terms;
            std::vector<double> factors;

            // Loop over the terms of the flux along the normal
            for (const FluxTerm<d>& term : flux[k]) {
                terms.push_back({{}, term.orders, -sign * term.constant});
                terms.push_back(
                    {term.orders, {}, -theta * sign * term.constant});
                load_terms.push_back({term.orders});
                factors.push_back(-theta * sign * term.constant);
            }

            terms.push_back({{}, {}, beta});
            load_terms.push_back({{}});
            factors.push_back(beta);

            const BilinearForm<d> form(space, space, quadrature, face, terms);
            const LinearForm<d> load_form(space, quadrature, face, load_terms);

            assemble(form, space, space, one, expected_matrix);
            assemble(
                load_form, space,
                [&data, &factors](const Eigen::MatrixXd& points,
                                  Eigen::MatrixXd& values) {
                    Eigen::MatrixXd imposed(points.cols(), 1);
                    data(points, imposed);

                    // Loop over the terms t of the load
                    for (Eigen::Index t = 0; t < values.cols(); ++t) {
                        values.col(t) = factors[static_cast<std::size_t>(t)]
                                        * imposed.col(0);
                    }
                },
                expected_vector);
        }
    }

    matrix.finalize();
    expected_matrix.finalize();
    vector.finalize();
    expected_vector.finalize();

    // Differences, which every rank computes alike
    PetscReal matrix_norm = 0.0;
    PetscReal matrix_error = 0.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_error = 0.0;
    check(MatNorm(expected_matrix.mat(), NORM_FROBENIUS, &matrix_norm));
    check(MatAXPY(expected_matrix.mat(), -1.0, matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(expected_matrix.mat(), NORM_FROBENIUS, &matrix_error));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(expected_vector.vec(), -1.0, vector.vec()));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_error));

    // Terms too small to compare against would hide a difference, and so
    // would a difference that is not a number: a failing value for both
    if (matrix_norm < 1.0 || vector_norm < 1.0 || !std::isfinite(matrix_error)
        || !std::isfinite(vector_error)) {
        return {1.0, 1.0};
    }

    return {matrix_error / matrix_norm, vector_error / vector_norm};
}

/// @brief Largest of those differences over the methods: symmetric,
///        skew-symmetric with and without a penalty, incomplete, and one
///        with a factor that is none of the three
template<int d>
std::array<double, 2> largest_condition_errors(
    const std::array<KnotVector, d>& knots,
    const std::array<GaussLegendre, d>& rules,
    const CartesianPartition<d>& elements)
{
    const std::array<std::array<double, 2>, 5> methods{
        {{1.0, 2.0}, {-1.0, 0.5}, {-1.0, 0.0}, {0.0, 1.5}, {0.3, 1.0}}};

    std::array<double, 2> largest{0.0, 0.0};

    // Loop over the methods, each a factor and a constant
    for (const std::array<double, 2>& method : methods) {
        const std::array<double, 2> errors = condition_assembly_errors<d>(
            knots, rules, elements, tensor_flux<d>(), method[0], method[1]);

        largest[0] = std::max(largest[0], errors[0]);
        largest[1] = std::max(largest[1], errors[1]);
    }

    return largest;
}

/// @brief Knot vectors of the fields of a velocity and a pressure on the
///        shortened elements: the pressure has the degrees 2, 1 and 1 of the
///        test bases, with double knots in direction 0
template<int d> std::vector<std::array<KnotVector, d>> velocity_and_pressure()
{
    const std::array<BSpline, 3> bases = test_bases(true);

    if constexpr (d == 1) {
        return divergence_conforming<1>({bases[0].knot_vector()});
    }
    else if constexpr (d == 2) {
        return divergence_conforming<2>(
            {bases[0].knot_vector(), bases[1].knot_vector()});
    }
    else {
        return divergence_conforming<3>({bases[0].knot_vector(),
                                         bases[1].knot_vector(),
                                         bases[2].knot_vector()});
    }
}

/// @brief Value that the tests give to a function of a field, by its global
///        index in the space of the field: no two alike
double coefficient_of(int field, std::int64_t function)
{
    return std::sin(1.0 + 0.7 * static_cast<double>(function) + field);
}

/// @brief A function of the coordinates of a point that is no product of
///        functions of one coordinate
double value_at(const Eigen::MatrixXd& points, Eigen::Index q)
{
    double phase = 0.3;

    // Loop over the coordinates k of the point
    for (Eigen::Index k = 0; k < points.rows(); ++k) {
        phase += static_cast<double>(k + 1) * points(k, q);
    }

    return 1.5 + std::cos(phase);
}

/// @brief Difference between a matrix of several fields in which the block
///        of two fields alone took values, and the matrix of those two
///        fields with the same values, relative to the largest entry of
///        their products by a vector. The matrix of all the fields
///        multiplies a vector with a value at every function of every
///        field: the result must be, at the functions of the field of the
///        rows, that of the matrix of the two fields by the values of the
///        field of the columns, and zero at the functions of the other
///        fields. A rank finds the values of a field after those that it
///        owns of the fields before, as the space lays them out
template<int d>
double block_error(const MixedFunctionSpace<d>& mixed,
                   int f,
                   int g,
                   const Matrix& of_all,
                   const Matrix& of_two)
{
    Vector values_of_all(mixed);
    Vector product_of_all = values_of_all.duplicate();
    Vector values_of_two(mixed.field(g).index_map());
    Vector product_of_two(mixed.field(f).index_map());

    PetscScalar* owned = nullptr;
    check(VecGetArray(values_of_all.vec(), &owned));

    std::int32_t first_owned = 0;

    // Loop over the fields h
    for (int h = 0; h < mixed.num_fields(); ++h) {
        const IndexMap& map = mixed.field(h).index_map();

        // Loop over the functions r of field h that the rank owns
        for (std::int32_t r = 0; r < map.num_owned(); ++r) {
            owned[first_owned + r] =
                coefficient_of(h, map.owned_range()[0] + r);
        }

        first_owned += map.num_owned();
    }

    check(VecRestoreArray(values_of_all.vec(), &owned));
    check(VecGetArray(values_of_two.vec(), &owned));

    const IndexMap& column_map = mixed.field(g).index_map();

    // Loop over the functions r of field g that the rank owns
    for (std::int32_t r = 0; r < column_map.num_owned(); ++r) {
        owned[r] = coefficient_of(g, column_map.owned_range()[0] + r);
    }

    check(VecRestoreArray(values_of_two.vec(), &owned));

    check(MatMult(of_all.mat(), values_of_all.vec(), product_of_all.vec()));
    check(MatMult(of_two.mat(), values_of_two.vec(), product_of_two.vec()));

    const PetscScalar* held = nullptr;
    const PetscScalar* expected = nullptr;
    check(VecGetArrayRead(product_of_all.vec(), &held));
    check(VecGetArrayRead(product_of_two.vec(), &expected));

    double error = 0.0;
    double largest = 0.0;

    first_owned = 0;

    // Loop over the fields h
    for (int h = 0; h < mixed.num_fields(); ++h) {
        const std::int32_t num_owned = mixed.field(h).index_map().num_owned();

        // Loop over the functions r of field h that the rank owns
        for (std::int32_t r = 0; r < num_owned; ++r) {
            const double value = (h == f) ? expected[r] : 0.0;

            error = std::max(error, std::abs(held[first_owned + r] - value));
            largest = std::max(largest, std::abs(value));
        }

        first_owned += num_owned;
    }

    check(VecRestoreArrayRead(product_of_two.vec(), &expected));
    check(VecRestoreArrayRead(product_of_all.vec(), &held));

    error = largest_on_any_rank(error);
    largest = largest_on_any_rank(largest);

    // A product too small to compare against would hide a difference, and
    // so would a difference that is not a number: a failing value for both
    if (largest < 1e-2 || !std::isfinite(error)) {
        return 1.0;
    }

    return error / largest;
}

/// @brief Largest of those differences over some pairs of fields of a
///        space of several and over the ways of assembling into a block: a
///        form by rows, the same form by elements, a form on a face of the
///        grid and, for a field with itself, a condition on that face. Each
///        is assembled alike into the block of the pair, in a matrix with a
///        block for every pair given, and into the matrix of the two fields
template<int d>
double largest_block_error(const std::vector<std::array<KnotVector, d>>& fields,
                           const std::array<GaussLegendre, d>& rules,
                           const CartesianPartition<d>& elements,
                           const std::vector<std::array<int, 2>>& pairs)
{
    const MixedFunctionSpace<d> mixed(fields, elements);
    const Quadrature<d> quadrature(rules);

    // A coefficient that changes along the face, for each term
    const auto coefficient = [](const Eigen::MatrixXd& points,
                                Eigen::MatrixXd& values) {
        // Loop over the terms t, and over the points q of the face
        for (Eigen::Index t = 0; t < values.cols(); ++t) {
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, t) =
                    (1.0 + static_cast<double>(t)) * value_at(points, q);
            }
        }
    };

    double error = 0.0;

    // Loop over the pairs of fields f and g
    for (const auto [f, g] : pairs) {
        const FunctionSpace<d>& test = mixed.field(f);
        const FunctionSpace<d>& trial = mixed.field(g);

        // A face of the grid that changes with the pair
        const Face face{(f + g) % d, f % 2 == 0 ? Side::lower : Side::upper};

        const SeparableBilinearForm<d> form(test, trial, quadrature,
                                            general_terms<d>());
        const BilinearForm<d> face_form(test, trial, quadrature, face,
                                        face_terms<d>(face.direction));

        // Loop over the ways of assembling
        for (int way = 0; way < 4; ++way) {
            if (way == 3 && f != g) {
                continue;
            }

            Matrix of_all(mixed, pairs);
            Matrix of_two(test, trial);

            if (way == 0) {
                assemble(form, test, of_all.block(f, g));
                assemble(form, test, of_two);
            }
            else if (way == 1) {
                assemble(form, test, trial, of_all.block(f, g));
                assemble(form, test, trial, of_two);
            }
            else if (way == 2) {
                assemble(face_form, test, trial, coefficient,
                         of_all.block(f, g));
                assemble(face_form, test, trial, coefficient, of_two);
            }
            else {
                const NitscheCondition<d> condition(test, quadrature, face,
                                                    tensor_flux<d>(), 1.0, 2.0);

                assemble(condition, test, of_all.block(f, f));
                assemble(condition, test, of_two);
            }

            of_all.finalize();
            of_two.finalize();

            error =
                std::max(error, block_error<d>(mixed, f, g, of_all, of_two));
        }
    }

    return error;
}

/// @brief Largest difference, over the fields of a space of several, between
///        the loads assembled into the block of a field of a vector of the
///        space and into the vector of that field alone, relative to the
///        largest of them: a source on the elements, one on a face of the
///        grid and the data of a condition on that face. The values of the
///        other fields must stay zero
template<int d>
double largest_load_block_error(
    const std::vector<std::array<KnotVector, d>>& fields,
    const std::array<GaussLegendre, d>& rules,
    const CartesianPartition<d>& elements)
{
    const MixedFunctionSpace<d> mixed(fields, elements);
    const Quadrature<d> quadrature(rules);

    const auto source = [](const Eigen::MatrixXd& points,
                           Eigen::MatrixXd& values) {
        // Loop over the points q
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) = value_at(points, q);
        }
    };

    double error = 0.0;
    double smallest_load = 1.0;

    // Loop over the fields f
    for (int f = 0; f < mixed.num_fields(); ++f) {
        const FunctionSpace<d>& test = mixed.field(f);
        const Face face{f % d, f % 2 == 0 ? Side::upper : Side::lower};

        const LinearForm<d> load_form(test, quadrature, {LinearTerm<d>{{}}});
        const LinearForm<d> face_load_form(test, quadrature, face,
                                           {LinearTerm<d>{{}}});
        const NitscheCondition<d> condition(test, quadrature, face,
                                            tensor_flux<d>(), 1.0, 2.0);

        Vector of_all(mixed);
        Vector alone(test.index_map());

        assemble(load_form, test, source, of_all.block(f));
        assemble(load_form, test, source, alone);
        assemble(face_load_form, test, source, of_all.block(f));
        assemble(face_load_form, test, source, alone);
        assemble(condition, test, source, of_all.block(f));
        assemble(condition, test, source, alone);

        of_all.finalize();
        alone.finalize();

        const PetscScalar* held = nullptr;
        const PetscScalar* expected = nullptr;
        check(VecGetArrayRead(of_all.vec(), &held));
        check(VecGetArrayRead(alone.vec(), &expected));

        double largest = 0.0;
        double difference = 0.0;
        std::int32_t first_owned = 0;

        // Loop over the fields h
        for (int h = 0; h < mixed.num_fields(); ++h) {
            const std::int32_t num_owned =
                mixed.field(h).index_map().num_owned();

            // Loop over the functions r of field h that the rank owns
            for (std::int32_t r = 0; r < num_owned; ++r) {
                const double value = (h == f) ? expected[r] : 0.0;

                difference = std::max(difference,
                                      std::abs(held[first_owned + r] - value));
                largest = std::max(largest, std::abs(value));
            }

            first_owned += num_owned;
        }

        check(VecRestoreArrayRead(alone.vec(), &expected));
        check(VecRestoreArrayRead(of_all.vec(), &held));

        difference = largest_on_any_rank(difference);
        largest = largest_on_any_rank(largest);

        smallest_load = std::min(smallest_load, largest);
        error = std::max(error, difference / std::max(largest, 1e-300));
    }

    // Loads too small to compare against would hide a difference, and so
    // would one that is not a number: a failing value for both
    if (smallest_load < 1e-2 || !std::isfinite(error)) {
        return 1.0;
    }

    return error;
}

/// @brief Every pair of the fields of a space
std::vector<std::array<int, 2>> every_pair(int num_fields)
{
    std::vector<std::array<int, 2>> pairs;

    for (int f = 0; f < num_fields; ++f) {
        for (int g = 0; g < num_fields; ++g) {
            pairs.push_back({f, g});
        }
    }

    return pairs;
}

/// @brief The pairs of each field but the last with itself and with the
///        last one, both ways: those of a velocity and a pressure when the
///        components of the velocity are not coupled
std::vector<std::array<int, 2>> each_with_itself_and_last(int num_fields)
{
    std::vector<std::array<int, 2>> pairs;

    for (int f = 0; f + 1 < num_fields; ++f) {
        pairs.push_back({f, f});
        pairs.push_back({f, num_fields - 1});
        pairs.push_back({num_fields - 1, f});
    }

    return pairs;
}

/// @brief Viscosity of the fluid of the conditions on several fields
constexpr double viscosity = 1.5;

/// @brief The components of the velocity of a fluid, each with its flux:
///        component m of the flux of component k is mu (d_m u_k + d_k u_m)
///        - p delta_km, two terms of the velocity, which are the same one
///        when k = m, and then one of the pressure, the field after the
///        components
template<int d> std::vector<ImposedField<d>> velocity_with_traction()
{
    std::vector<ImposedField<d>> components(static_cast<std::size_t>(d));

    // Loop over the components k of the velocity
    for (int k = 0; k < d; ++k) {
        ImposedField<d>& component = components[static_cast<std::size_t>(k)];
        component.field = k;

        // Loop over the directions m of the flux
        for (int m = 0; m < d; ++m) {
            MixedFluxTerm<d> own{k, {}, viscosity};
            MixedFluxTerm<d> transposed{m, {}, viscosity};
            own.orders[m] = 1;
            transposed.orders[k] = 1;

            std::vector<MixedFluxTerm<d>>& terms =
                component.flux[static_cast<std::size_t>(m)];
            terms = {own, transposed};

            if (k == m) {
                terms.push_back(MixedFluxTerm<d>{d, {}, -1.0});
            }
        }
    }

    return components;
}

/// @brief Value to impose on component k of the velocity at a point of a
///        list, of which each column holds the coordinates of one: no two
///        components alike
double velocity_at(const Eigen::MatrixXd& points, Eigen::Index q, int k)
{
    double phase = 0.7 * k;

    for (Eigen::Index l = 0; l < points.rows(); ++l) {
        phase += (1.3 + 0.4 * static_cast<double>(l)) * points(l, q);
    }

    return 1.5 + k + std::cos(phase);
}

/// @brief Differences, relative to their norms, between the matrix and the
///        vector of the conditions on the velocity of a fluid assembled on
///        every face of the grid, with a factor theta_f for each field,
///        and the terms of those conditions written here and assembled one
///        by one into their blocks. For component k on the face normal to
///        m, with s the sign of the side:
///        - the condition of the component alone, with the flux
///          c d_m u_k, c = 2 mu when k = m and mu otherwise, and the
///          constant chi c
///        - when k != m, the form -s mu <d_k u_m, v_k> with the normal
///          component, its adjoint -theta_m s mu <u_k, d_k v_m> and the
///          load -theta_m s mu <g_k, d_k v_m>
///        - when k = m, the form s <p, v_m> with the pressure, its adjoint
///          theta_p s <q, u_m> and the load theta_p s <g_m, q>
template<int d>
std::array<double, 2> mixed_condition_assembly_errors(
    const std::array<GaussLegendre, d>& rules,
    const CartesianPartition<d>& elements,
    const std::vector<double>& theta,
    double chi)
{
    const Quadrature<d> quadrature(rules);
    const MixedFunctionSpace<d> mixed(velocity_and_pressure<d>(), elements);
    const std::vector<ImposedField<d>> imposed = velocity_with_traction<d>();

    Matrix matrix(mixed, every_pair(d + 1));
    Matrix expected_matrix(mixed, every_pair(d + 1));
    Vector vector(mixed);
    Vector expected_vector = vector.duplicate();

    // A coefficient of one
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    // Loop over the directions m normal to the faces
    for (int m = 0; m < d; ++m) {
        // Loop over the two sides of direction m
        for (const Side side : {Side::lower, Side::upper}) {
            const Face face{m, side};
            const double sign = side == Side::lower ? -1.0 : 1.0;

            std::vector<double> constants(static_cast<std::size_t>(d),
                                          chi * viscosity);
            constants[static_cast<std::size_t>(m)] *= 2.0;

            const MixedNitscheCondition<d> condition(mixed, quadrature, face,
                                                     imposed, theta, constants);

            assemble(condition, mixed, matrix);
            assemble(
                condition, mixed,
                [](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        // Loop over the components k of the velocity
                        for (int k = 0; k < d; ++k) {
                            values(q, k) = velocity_at(points, q, k);
                        }
                    }
                },
                vector);

            // Loop over the components k of the velocity
            for (int k = 0; k < d; ++k) {
                const std::size_t field_k = static_cast<std::size_t>(k);
                const FunctionSpace<d>& component = mixed.field(k);

                Flux<d> flux;
                FluxTerm<d> normal_derivative{
                    {}, k == m ? 2.0 * viscosity : viscosity};
                normal_derivative.orders[static_cast<std::size_t>(m)] = 1;
                flux[static_cast<std::size_t>(m)] = {normal_derivative};

                const NitscheCondition<d> own(component, quadrature, face, flux,
                                              theta[field_k],
                                              constants[field_k]);

                assemble(own, component, expected_matrix.block(k, k));
                assemble(
                    own, component,
                    [k](const Eigen::MatrixXd& points,
                        Eigen::MatrixXd& values) {
                        // Loop over the points q of the face
                        for (Eigen::Index q = 0; q < points.cols(); ++q) {
                            values(q, 0) = velocity_at(points, q, k);
                        }
                    },
                    expected_vector.block(k));

                // The forms between two fields: with the normal component
                // when it is another one, and with the pressure when it is
                // the same
                const int o = k != m ? m : d;
                const FunctionSpace<d>& other = mixed.field(o);
                const double factor = k != m ? -sign * viscosity : sign;
                const double adjoint_factor =
                    theta[static_cast<std::size_t>(o)] * factor;
                BilinearTerm<d> term{{}, {}, factor};
                BilinearTerm<d> adjoint_term{{}, {}, adjoint_factor};
                LinearTerm<d> load_term{{}};

                if (k != m) {
                    term.trial_orders[field_k] = 1;
                    adjoint_term.test_orders[field_k] = 1;
                    load_term.test_orders[field_k] = 1;
                }

                const BilinearForm<d> between(component, other, quadrature,
                                              face, {term});

                assemble(between, component, other, one,
                         expected_matrix.block(k, o));

                if (adjoint_factor == 0.0) {
                    continue;
                }

                const BilinearForm<d> adjoint(other, component, quadrature,
                                              face, {adjoint_term});
                const LinearForm<d> load(other, quadrature, face, {load_term});

                assemble(adjoint, other, component, one,
                         expected_matrix.block(o, k));
                assemble(
                    load, other,
                    [k, adjoint_factor](const Eigen::MatrixXd& points,
                                        Eigen::MatrixXd& values) {
                        // Loop over the points q of the face
                        for (Eigen::Index q = 0; q < points.cols(); ++q) {
                            values(q, 0) =
                                adjoint_factor * velocity_at(points, q, k);
                        }
                    },
                    expected_vector.block(o));
            }
        }
    }

    matrix.finalize();
    expected_matrix.finalize();
    vector.finalize();
    expected_vector.finalize();

    // Differences, which every rank computes alike
    PetscReal matrix_norm = 0.0;
    PetscReal matrix_error = 0.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_error = 0.0;
    check(MatNorm(expected_matrix.mat(), NORM_FROBENIUS, &matrix_norm));
    check(MatAXPY(expected_matrix.mat(), -1.0, matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(expected_matrix.mat(), NORM_FROBENIUS, &matrix_error));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(expected_vector.vec(), -1.0, vector.vec()));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_error));

    // Terms too small to compare against would hide a difference, and so
    // would a difference that is not a number: a failing value for both
    if (matrix_norm < 1.0 || vector_norm < 1.0 || !std::isfinite(matrix_error)
        || !std::isfinite(vector_error)) {
        return {1.0, 1.0};
    }

    return {matrix_error / matrix_norm, vector_error / vector_norm};
}

} // namespace

TEST_CASE("An assembled form is the sum of the Kronecker products of its "
          "global univariate matrices, also in a matrix that couples the "
          "faces",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    // By the matrices of the elements, and by the rows of the functions
    const bool by_rows = GENERATE(false, true);
    CAPTURE(by_rows);

    // Into a matrix of the functions that share an element, and into one
    // that also couples the faces, where the others stay zero
    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    SECTION("In one direction")
    {
        // 8 elements, which 3 ranks do not split evenly
        const std::array<BSpline, 3> test = test_bases(false);
        const std::array<BSpline, 3> trial = trial_bases(false);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(assembly_error<1>({test[0]}, {trial[0]},
                                  {test[0].knot_vector()},
                                  {trial[0].knot_vector()}, {rule}, elements,
                                  mass_terms<1>(), by_rows, pattern)
                <= tolerance);
        REQUIRE(assembly_error<1>({test[0]}, {trial[0]},
                                  {test[0].knot_vector()},
                                  {trial[0].knot_vector()}, {rule}, elements,
                                  general_terms<1>(), by_rows, pattern)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // 5 x 3 elements
        const std::array<BSpline, 3> test = test_bases(true);
        const std::array<BSpline, 3> trial = trial_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(assembly_error<2>(
                    {test[0], test[1]}, {trial[0], trial[1]},
                    {test[0].knot_vector(), test[1].knot_vector()},
                    {trial[0].knot_vector(), trial[1].knot_vector()},
                    {rule, rule}, elements, mass_terms<2>(), by_rows, pattern)
                <= tolerance);
        REQUIRE(
            assembly_error<2>({test[0], test[1]}, {trial[0], trial[1]},
                              {test[0].knot_vector(), test[1].knot_vector()},
                              {trial[0].knot_vector(), trial[1].knot_vector()},
                              {rule, rule}, elements, general_terms<2>(),
                              by_rows, pattern)
            <= tolerance);
    }

    SECTION("In three directions")
    {
        // 5 x 3 x 2 elements
        const std::array<BSpline, 3> test = test_bases(true);
        const std::array<BSpline, 3> trial = trial_bases(true);
        const std::array<KnotVector, 3> test_knots{test[0].knot_vector(),
                                                   test[1].knot_vector(),
                                                   test[2].knot_vector()};
        const std::array<KnotVector, 3> trial_knots{trial[0].knot_vector(),
                                                    trial[1].knot_vector(),
                                                    trial[2].knot_vector()};
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(assembly_error<3>(test, trial, test_knots, trial_knots,
                                  {rule, rule, rule}, elements, mass_terms<3>(),
                                  by_rows, pattern)
                <= tolerance);
        REQUIRE(assembly_error<3>(test, trial, test_knots, trial_knots,
                                  {rule, rule, rule}, elements,
                                  general_terms<3>(), by_rows, pattern)
                <= tolerance);
    }
}

TEST_CASE("The mass matrix adds up to the size of the domain, and the "
          "Laplacian annihilates the constants",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The same space for both functions, on 5 x 3 x 2 elements of the box
    // [0, 5] x [-1, 2] x [0, 1.5]
    const std::array<BSpline, 3> bases = test_bases(true);
    const std::array<KnotVector, 3> knots{
        bases[0].knot_vector(), bases[1].knot_vector(), bases[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));

    // By the matrices of the elements, and by the rows of the functions
    const bool by_rows = GENERATE(false, true);
    CAPTURE(by_rows);

    Assembly<3> mass(knots, knots, {rule, rule, rule}, elements);
    Assembly<3> laplacian(knots, knots, {rule, rule, rule}, elements);

    mass.add(mass_terms<3>(), by_rows);
    laplacian.add({{{1, 0, 0}, {1, 0, 0}, 1.0},
                   {{0, 1, 0}, {0, 1, 0}, 1.0},
                   {{0, 0, 1}, {0, 0, 1}, 1.0}},
                  by_rows);

    mass.matrix.finalize();
    laplacian.matrix.finalize();

    Vec ones = nullptr;
    Vec product = nullptr;
    check(MatCreateVecs(mass.matrix.mat(), &ones, &product));
    check(VecSet(ones, 1.0));

    // The functions add up to one, so the entries of the mass matrix add up
    // to the integral of one
    PetscScalar sum = 0.0;
    check(MatMult(mass.matrix.mat(), ones, product));
    check(VecSum(product, &sum));

    // A constant has no gradient
    PetscReal residual = 0.0;
    PetscReal norm = 0.0;
    check(MatMult(laplacian.matrix.mat(), ones, product));
    check(VecNorm(product, NORM_INFINITY, &residual));
    check(MatNorm(laplacian.matrix.mat(), NORM_INFINITY, &norm));

    // Both matrices are symmetric
    PetscBool mass_is_symmetric = PETSC_FALSE;
    PetscBool laplacian_is_symmetric = PETSC_FALSE;
    check(MatIsSymmetric(mass.matrix.mat(), tolerance, &mass_is_symmetric));
    check(MatIsSymmetric(laplacian.matrix.mat(), tolerance * norm,
                         &laplacian_is_symmetric));

    // Destroying PETSc objects is collective: every rank does it here, and
    // the matrices destroy their own at the end of the test
    check(VecDestroy(&ones));
    check(VecDestroy(&product));

    REQUIRE_THAT(sum, WithinRel(5.0 * 3.0 * 1.5, tolerance));
    REQUIRE(residual <= tolerance * norm);
    REQUIRE(mass_is_symmetric == PETSC_TRUE);
    REQUIRE(laplacian_is_symmetric == PETSC_TRUE);
}

TEST_CASE("Assembling two forms gives the form of all their terms, and "
          "assembling twice doubles",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Different spaces for the two functions, on 5 x 3 elements
    const std::array<BSpline, 3> test = test_bases(true);
    const std::array<BSpline, 3> trial = trial_bases(true);
    const std::array<KnotVector, 2> test_knots{test[0].knot_vector(),
                                               test[1].knot_vector()};
    const std::array<KnotVector, 2> trial_knots{trial[0].knot_vector(),
                                                trial[1].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));

    std::vector<BilinearTerm<2>> all_terms = mass_terms<2>();

    for (const BilinearTerm<2>& term : general_terms<2>()) {
        all_terms.push_back(term);
    }

    // The form of all the terms by its element matrices, as the reference
    Assembly<2> whole(test_knots, trial_knots, {rule, rule}, elements);

    whole.add(all_terms, false);
    whole.matrix.finalize();

    // The first form by its element matrices, and the second by them or by
    // its rows
    const bool by_rows = GENERATE(false, true);
    CAPTURE(by_rows);

    // The two forms, one after the other, before the rows of other ranks
    // are sent
    Assembly<2> separate(test_knots, trial_knots, {rule, rule}, elements);

    separate.add(mass_terms<2>(), false);
    separate.add(general_terms<2>(), by_rows);
    separate.matrix.finalize();

    // The whole form twice, and once more after the matrix was finalized
    Assembly<2> twice(test_knots, trial_knots, {rule, rule}, elements);

    twice.add(all_terms, by_rows);
    twice.add(all_terms, by_rows);
    twice.matrix.finalize();

    Assembly<2> again(test_knots, trial_knots, {rule, rule}, elements);

    again.add(all_terms, by_rows);
    again.matrix.finalize();
    again.add(all_terms, by_rows);
    again.matrix.finalize();

    // No nonzero was allocated beyond those of the pattern
    MatInfo info;
    check(MatGetInfo(again.matrix.mat(), MAT_GLOBAL_SUM, &info));

    // Differences with the reference, which every rank computes alike
    PetscReal norm = 0.0;
    PetscReal separate_error = 0.0;
    PetscReal twice_error = 0.0;
    PetscReal again_error = 0.0;
    check(MatNorm(whole.matrix.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(separate.matrix.mat(), -1.0, whole.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatAXPY(twice.matrix.mat(), -2.0, whole.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatAXPY(again.matrix.mat(), -2.0, whole.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(separate.matrix.mat(), NORM_FROBENIUS, &separate_error));
    check(MatNorm(twice.matrix.mat(), NORM_FROBENIUS, &twice_error));
    check(MatNorm(again.matrix.mat(), NORM_FROBENIUS, &again_error));

    REQUIRE(norm > 0.0);
    REQUIRE(separate_error <= tolerance * norm);
    REQUIRE(twice_error <= tolerance * norm);
    REQUIRE(again_error <= tolerance * norm);
    REQUIRE(info.nz_allocated == info.nz_used);
    REQUIRE(info.mallocs == 0.0);
}

TEST_CASE("A form assembled by rows keeps no values for other ranks, and "
          "PETSc inserts none, also in a matrix that couples the faces",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const Pattern pattern = GENERATE(Pattern::elements, Pattern::faces);

    // Different spaces for the two functions, on 5 x 3 x 2 elements
    const std::array<BSpline, 3> test = test_bases(true);
    const std::array<BSpline, 3> trial = trial_bases(true);
    const std::array<KnotVector, 3> test_knots{
        test[0].knot_vector(), test[1].knot_vector(), test[2].knot_vector()};
    const std::array<KnotVector, 3> trial_knots{
        trial[0].knot_vector(), trial[1].knot_vector(), trial[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));

    Assembly<3> by_elements(test_knots, trial_knots, {rule, rule, rule},
                            elements, pattern);
    Assembly<3> by_rows(test_knots, trial_knots, {rule, rule, rule}, elements,
                        pattern);

    by_elements.add(general_terms<3>(), false);
    by_rows.add(general_terms<3>(), true);

    // Values that each rank keeps for the rows of other ranks, before they
    // are sent
    PetscInt kept_by_elements = 0;
    PetscInt kept_by_rows = 0;
    check(MatStashGetInfo(by_elements.matrix.mat(), &kept_by_elements, nullptr,
                          nullptr, nullptr));
    check(MatStashGetInfo(by_rows.matrix.mat(), &kept_by_rows, nullptr, nullptr,
                          nullptr));

    // A matrix stays assembled until PETSc inserts a value into it, which
    // the rows written to its storage do not need
    PetscBool rows_bypass_petsc = PETSC_FALSE;
    check(MatAssembled(by_rows.matrix.mat(), &rows_bypass_petsc));

    by_elements.matrix.finalize();
    by_rows.matrix.finalize();

    // Both give the same matrix
    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    check(MatNorm(by_elements.matrix.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(by_rows.matrix.mat(), -1.0, by_elements.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(by_rows.matrix.mat(), NORM_FROBENIUS, &error));

    // Reduced across the ranks before asserting, so that all agree
    double most_kept_by_elements = static_cast<double>(kept_by_elements);
    double most_kept_by_rows = static_cast<double>(kept_by_rows);
    double inserted_by_petsc = rows_bypass_petsc == PETSC_TRUE ? 0.0 : 1.0;

    most_kept_by_elements = largest_on_any_rank(most_kept_by_elements);
    most_kept_by_rows = largest_on_any_rank(most_kept_by_rows);
    inserted_by_petsc = largest_on_any_rank(inserted_by_petsc);

    REQUIRE(norm > 0.0);
    REQUIRE(error <= tolerance * norm);
    REQUIRE(most_kept_by_rows == 0.0);
    REQUIRE((most_kept_by_elements > 0.0) == (size > 1));
    REQUIRE(inserted_by_petsc == 0.0);
}

TEST_CASE("The load vector of a function of the space is its mass matrix "
          "times its coefficients",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2, 1 and 1 on 5 x 3 x 2 elements
    const std::array<BSpline, 3> bases = test_bases(true);
    const std::array<KnotVector, 3> knots{
        bases[0].knot_vector(), bases[1].knot_vector(), bases[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));

    Assembly<3> mass(knots, knots, {rule, rule, rule}, elements);

    mass.add(mass_terms<3>(), true);
    mass.matrix.finalize();

    // The source f(u) = (1 + 2 u_0) (3 - u_1) (0.5 + u_2), linear in each
    // coordinate, is a function of the space
    const LinearForm<3> form(mass.test_space, mass.quadrature, {{{0, 0, 0}}});

    Vector load(mass.test_space.index_map());

    assemble(
        form, mass.test_space,
        [](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, 0) = (1.0 + 2.0 * points(0, q)) * (3.0 - points(1, q))
                               * (0.5 + points(2, q));
            }
        },
        load);
    load.finalize();

    // Its coefficients are the products of the values of the three linear
    // functions at the Greville abscissae of each direction
    const std::vector<double> u_0 = greville(knots[0]);
    const std::vector<double> u_1 = greville(knots[1]);
    const std::vector<double> u_2 = greville(knots[2]);

    Vec coefficients = nullptr;
    Vec product = nullptr;
    check(MatCreateVecs(mass.matrix.mat(), &coefficients, &product));

    const auto [first, last] = mass.test_space.owned_functions();

    PetscScalar* owned = nullptr;
    check(VecGetArray(coefficients, &owned));

    std::size_t n = 0;

    // Loop over the functions that the rank owns, with direction 0 fastest
    for (int i_2 = first[2]; i_2 < last[2]; ++i_2) {
        for (int i_1 = first[1]; i_1 < last[1]; ++i_1) {
            for (int i_0 = first[0]; i_0 < last[0]; ++i_0) {
                owned[n] = (1.0 + 2.0 * u_0[i_0]) * (3.0 - u_1[i_1])
                           * (0.5 + u_2[i_2]);
                ++n;
            }
        }
    }

    check(VecRestoreArray(coefficients, &owned));

    // The rule integrates the products of f by the functions exactly
    PetscReal difference = 0.0;
    PetscReal norm = 0.0;
    check(MatMult(mass.matrix.mat(), coefficients, product));
    check(VecAXPY(product, -1.0, load.vec()));
    check(VecNorm(product, NORM_INFINITY, &difference));
    check(VecNorm(load.vec(), NORM_INFINITY, &norm));

    check(VecDestroy(&coefficients));
    check(VecDestroy(&product));

    REQUIRE(norm > 0.0);
    REQUIRE(difference <= tolerance * norm);
}

TEST_CASE("A source of one gives the integral of every function, in one and "
          "two directions",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    SECTION("In one direction")
    {
        // Degree 2 with double knots on 8 elements, which 3 ranks do not
        // split evenly
        const std::array<BSpline, 3> all = test_bases(false);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(integral_error<1>({all[0].knot_vector()}, Quadrature<1>({rule}),
                                  elements)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // Degrees 2 and 1 on 5 x 3 elements
        const std::array<BSpline, 3> all = test_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(integral_error<2>({all[0].knot_vector(), all[1].knot_vector()},
                                  Quadrature<2>({rule, rule}), elements)
                <= tolerance);
    }
}

TEST_CASE("A source of one gives the integral of every function, and a "
          "constant vector by its gradient the values at the ends of the "
          "domain",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2, 1 and 1 on 5 x 3 x 2 elements of the box
    // [0, 5] x [-1, 2] x [0, 1.5]
    const std::array<BSpline, 3> bases = test_bases(true);
    const std::array<KnotVector, 3> knots{
        bases[0].knot_vector(), bases[1].knot_vector(), bases[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const Quadrature<3> quadrature({rule, rule, rule});
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const FunctionSpace<3> space(knots, elements);

    const LinearForm<3> load_form(space, quadrature, {{{0, 0, 0}}});
    const LinearForm<3> gradient_form(space, quadrature,
                                      {{{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}});

    Vector load(space.index_map());
    Vector flux = load.duplicate();

    // The constant vector g, one component for each term
    const std::array<double, 3> g{1.0, -2.0, 0.5};

    assemble(
        load_form, space,
        [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
            values.setOnes();
        },
        load);
    assemble(
        gradient_form, space,
        [&g](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
            for (Eigen::Index t = 0; t < 3; ++t) {
                values.col(t).setConstant(g[static_cast<std::size_t>(t)]);
            }
        },
        flux);

    load.finalize();
    flux.finalize();

    // The integral of a function is the product of those of its directions
    const std::array<std::vector<double>, 3> integral{
        integrals(knots[0]), integrals(knots[1]), integrals(knots[2])};

    const double load_error =
        vector_error(load, space, [&](const std::array<int, 3>& i) {
            return integral[0][i[0]] * integral[1][i[1]] * integral[2][i[2]];
        });

    // The integral of a derivative along a direction is the difference of
    // the function between its two ends: one for the last function of the
    // direction, minus one for the first and zero for the others
    const double flux_error =
        vector_error(flux, space, [&](const std::array<int, 3>& i) {
            double value = 0.0;

            for (int k = 0; k < 3; ++k) {
                const int last = knots[k].num_functions() - 1;
                double term = g[k] * ((i[k] == last) - (i[k] == 0));

                for (int l = 0; l < 3; ++l) {
                    if (l != k) {
                        term *= integral[l][i[l]];
                    }
                }

                value += term;
            }

            return value;
        });

    // The functions add up to one, and their gradients to zero
    PetscScalar load_sum = 0.0;
    PetscScalar flux_sum = 0.0;
    check(VecSum(load.vec(), &load_sum));
    check(VecSum(flux.vec(), &flux_sum));

    // On the faces of the grid: a source of one, and g . n with the
    // outward normal -e_k on the lower side of direction k and +e_k on the
    // upper one
    Vector boundary_load = load.duplicate();
    Vector boundary_flux = load.duplicate();

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const LinearForm<3> face_form(space, quadrature, {k, side},
                                          {{{0, 0, 0}}});
            const double normal_flux =
                (side == Side::lower ? -1.0 : 1.0) * g[k];

            assemble(
                face_form, space,
                [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
                    values.setOnes();
                },
                boundary_load);
            assemble(
                face_form, space,
                [normal_flux](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
                    values.setConstant(normal_flux);
                },
                boundary_flux);
        }
    }

    boundary_load.finalize();
    boundary_flux.finalize();

    // The functions add up to one on every face, so their integrals over
    // the faces add up to the measure of the boundary. A constant vector
    // has no divergence, so its loads on the faces are those by the
    // gradients in the volume
    PetscScalar boundary_sum = 0.0;
    PetscReal flux_norm = 0.0;
    PetscReal flux_difference = 0.0;
    check(VecSum(boundary_load.vec(), &boundary_sum));
    check(VecNorm(flux.vec(), NORM_INFINITY, &flux_norm));
    check(VecAXPY(boundary_flux.vec(), -1.0, flux.vec()));
    check(VecNorm(boundary_flux.vec(), NORM_INFINITY, &flux_difference));

    REQUIRE(load_error <= tolerance);
    REQUIRE(flux_error <= tolerance);
    REQUIRE_THAT(load_sum, WithinRel(5.0 * 3.0 * 1.5, tolerance));
    REQUIRE(std::abs(flux_sum) <= 10.0 * tolerance);
    REQUIRE_THAT(
        boundary_sum,
        WithinRel(2.0 * (5.0 * 3.0 + 5.0 * 1.5 + 3.0 * 1.5), tolerance));
    REQUIRE(flux_norm > 0.0);
    REQUIRE(flux_difference <= tolerance * flux_norm);
}

TEST_CASE("Assembling two sources adds them, and assembling twice doubles",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2 and 1 on 5 x 3 elements
    const std::array<BSpline, 3> all = test_bases(true);
    const std::array<KnotVector, 2> knots{all[0].knot_vector(),
                                          all[1].knot_vector()};
    const GaussLegendre rule(num_points);
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> space(knots, elements);
    const LinearForm<2> form(space, quadrature, {{{0, 0}}});

    const auto first = [](const Eigen::MatrixXd& points,
                          Eigen::MatrixXd& values) {
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) = std::cos(points(0, q) + 2.0 * points(1, q));
        }
    };
    const auto second = [](const Eigen::MatrixXd& points,
                           Eigen::MatrixXd& values) {
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) = points(0, q) * points(1, q) - 1.0;
        }
    };
    const auto both = [](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& values) {
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) = std::cos(points(0, q) + 2.0 * points(1, q))
                           + points(0, q) * points(1, q) - 1.0;
        }
    };

    // The sum of the two sources, as the reference
    Vector reference(space.index_map());
    assemble(form, space, both, reference);
    reference.finalize();

    // One source after the other, before the values of other ranks are sent
    Vector separate = reference.duplicate();
    assemble(form, space, first, separate);
    assemble(form, space, second, separate);
    separate.finalize();

    // The sum twice, and once more after the vector was finalized
    Vector twice = reference.duplicate();
    assemble(form, space, both, twice);
    assemble(form, space, both, twice);
    twice.finalize();

    Vector again = reference.duplicate();
    assemble(form, space, both, again);
    again.finalize();
    assemble(form, space, both, again);
    again.finalize();

    // Differences with the reference, which every rank computes alike
    PetscReal norm = 0.0;
    PetscReal separate_error = 0.0;
    PetscReal twice_error = 0.0;
    PetscReal again_error = 0.0;
    check(VecNorm(reference.vec(), NORM_INFINITY, &norm));
    check(VecAXPY(separate.vec(), -1.0, reference.vec()));
    check(VecAXPY(twice.vec(), -2.0, reference.vec()));
    check(VecAXPY(again.vec(), -2.0, reference.vec()));
    check(VecNorm(separate.vec(), NORM_INFINITY, &separate_error));
    check(VecNorm(twice.vec(), NORM_INFINITY, &twice_error));
    check(VecNorm(again.vec(), NORM_INFINITY, &again_error));

    REQUIRE(norm > 0.0);
    REQUIRE(separate_error <= tolerance * norm);
    REQUIRE(twice_error <= tolerance * norm);
    REQUIRE(again_error <= tolerance * norm);
}

TEST_CASE("A matrix or a vector of another space is refused", "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Two spaces on the same 5 x 3 elements: 11 x 4 functions of degrees 2
    // and 1 for the test functions, and 8 x 7 of degrees 3 and 2 for the
    // trial ones
    const std::array<BSpline, 3> test = test_bases(true);
    const std::array<BSpline, 3> trial = trial_bases(true);
    const std::array<KnotVector, 2> test_knots{test[0].knot_vector(),
                                               test[1].knot_vector()};
    const std::array<KnotVector, 2> trial_knots{trial[0].knot_vector(),
                                                trial[1].knot_vector()};
    const GaussLegendre rule(num_points);
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);

    const SeparableBilinearForm<2> form(test_space, trial_space, quadrature,
                                        mass_terms<2>());
    const LinearForm<2> load_form(test_space, quadrature, {{{0, 0}}});
    const BilinearForm<2> face_form(test_space, trial_space, quadrature,
                                    {0, Side::upper}, mass_terms<2>());

    // A source, or a coefficient, of one
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    // The matrix of the form has the test functions as rows and the trial
    // ones as columns. That of the trial space alone has other rows, and
    // that of the test space alone has other columns
    Matrix of_trial_space(trial_space, trial_space);
    Matrix of_test_space(test_space, test_space);
    Vector load_of_trial_space(trial_space.index_map());

    // The two spaces differ in size, so each matrix or vector below has a
    // wrong one
    REQUIRE(test_space.index_map().num_global()
            != trial_space.index_map().num_global());

    // The sizes are the same on every rank, so all the ranks throw alike,
    // before anything is added. The matrices and the vector are destroyed
    // at the end of the test, on every rank
    REQUIRE_THROWS_AS(assemble(form, test_space, trial_space, of_trial_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, test_space, trial_space, of_test_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, test_space, of_trial_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, test_space, of_test_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(load_form, test_space, one, load_of_trial_space),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        assemble(face_form, test_space, trial_space, one, of_trial_space),
        std::invalid_argument);
    REQUIRE_THROWS_AS(
        assemble(face_form, test_space, trial_space, one, of_test_space),
        std::invalid_argument);

    // A condition of the test space, with a matrix that has other columns,
    // one that has other rows, and a vector of another size
    Flux<2> flux;
    flux[0] = {FluxTerm<2>{{1, 0}, 1.0}};
    flux[1] = {FluxTerm<2>{{0, 1}, 1.0}};

    const NitscheCondition<2> condition(test_space, quadrature,
                                        {0, Side::upper}, flux, 1.0, 2.0);
    Matrix with_other_columns(test_space, trial_space);
    Matrix with_other_rows(trial_space, test_space);

    REQUIRE_THROWS_AS(assemble(condition, test_space, with_other_columns),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, test_space, with_other_rows),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, test_space, one, load_of_trial_space),
                      std::invalid_argument);
}

TEST_CASE("A source of one on a face of the grid gives the integral of every "
          "function over it",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    SECTION("In one direction")
    {
        // The faces are the two ends of 8 elements: from 3 ranks on, some
        // rank touches neither
        const std::array<BSpline, 3> all = test_bases(false);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(face_integral_error<1>({all[0].knot_vector()},
                                       Quadrature<1>({rule}), elements)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // Degrees 2 and 1 on 5 x 3 elements
        const std::array<BSpline, 3> all = test_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(
            face_integral_error<2>({all[0].knot_vector(), all[1].knot_vector()},
                                   Quadrature<2>({rule, rule}), elements)
            <= tolerance);
    }

    SECTION("In three directions")
    {
        // Degrees 2, 1 and 1 on 5 x 3 x 2 elements
        const std::array<BSpline, 3> all = test_bases(true);
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(
            face_integral_error<3>({all[0].knot_vector(), all[1].knot_vector(),
                                    all[2].knot_vector()},
                                   Quadrature<3>({rule, rule, rule}), elements)
            <= tolerance);
    }

    SECTION("With one element in a direction")
    {
        // 8 x 1 elements: the two faces of the second direction lie on
        // the same elements, each integrated from its own end
        const std::array<BSpline, 3> all = test_bases(false);
        const std::vector<double> one_element{0.25, 1.0};
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 1}, {size, 1});

        REQUIRE(face_integral_error<2>(
                    {all[0].knot_vector(),
                     basis_over(2, one_element, 1).knot_vector()},
                    Quadrature<2>({rule, rule}), elements)
                <= tolerance);
    }
}

TEST_CASE("On one element per rank, a source of one on a face of the grid "
          "gives the integral of every function over it",
          "[assemble]")
{
    if (num_ranks() != 8) {
        SKIP("Written for 8 ranks");
    }

    // 2 x 2 x 2 elements on 2 x 2 x 2 ranks: the element of each rank has a
    // face on three faces of the grid
    const std::vector<double> two_elements{0.0, 0.5, 1.5};
    const KnotVector knots = basis_over(2, two_elements, 1).knot_vector();
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {2, 2, 2}, {2, 2, 2});

    REQUIRE(face_integral_error<3>({knots, knots, knots},
                                   Quadrature<3>({rule, rule, rule}), elements)
            <= tolerance);
}

TEST_CASE("The loads of a vector field on the faces of the grid are its "
          "volume loads with its divergence",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2, 1 and 1 on 5 x 3 x 2 elements of the box
    // [0, 5] x [-1, 2] x [0, 1.5]
    const std::array<BSpline, 3> bases = test_bases(true);
    const std::array<KnotVector, 3> knots{
        bases[0].knot_vector(), bases[1].knot_vector(), bases[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const Quadrature<3> quadrature({rule, rule, rule});
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const FunctionSpace<3> space(knots, elements);

    // The field g = (u_0^2 + u_1 u_2, u_0 u_1 - 2 u_2, 1 + u_0 u_2^2), whose
    // products by the functions the rule integrates exactly
    const auto g = [](const Eigen::MatrixXd& points, Eigen::Index q, int k) {
        const double u_0 = points(0, q);
        const double u_1 = points(1, q);
        const double u_2 = points(2, q);

        return k == 0
                   ? u_0 * u_0 + u_1 * u_2
                   : (k == 1 ? u_0 * u_1 - 2.0 * u_2 : 1.0 + u_0 * u_2 * u_2);
    };

    // In the volume: the integrals of (div g) N + g . grad N, with
    // div g = 3 u_0 + 2 u_0 u_2
    const LinearForm<3> volume_form(
        space, quadrature,
        {{{0, 0, 0}}, {{1, 0, 0}}, {{0, 1, 0}}, {{0, 0, 1}}});

    Vector volume(space.index_map());
    Vector boundary = volume.duplicate();

    assemble(
        volume_form, space,
        [&g](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            // Loop over the points q of the element
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, 0) =
                    3.0 * points(0, q) + 2.0 * points(0, q) * points(2, q);
                values(q, 1) = g(points, q, 0);
                values(q, 2) = g(points, q, 1);
                values(q, 3) = g(points, q, 2);
            }
        },
        volume);
    volume.finalize();

    // On the faces: the integrals of (g . n) N, with the outward normal
    // -e_k on the lower side of direction k and +e_k on the upper one. Loop
    // over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const LinearForm<3> face_form(space, quadrature, {k, side},
                                          {{{0, 0, 0}}});
            const double sign = side == Side::lower ? -1.0 : 1.0;

            assemble(
                face_form, space,
                [&g, k, sign](const Eigen::MatrixXd& points,
                              Eigen::MatrixXd& values) {
                    // Loop over the points q of the face
                    for (Eigen::Index q = 0; q < points.cols(); ++q) {
                        values(q, 0) = sign * g(points, q, k);
                    }
                },
                boundary);
        }
    }

    boundary.finalize();

    PetscReal norm = 0.0;
    PetscReal boundary_norm = 0.0;
    PetscReal difference = 0.0;
    check(VecNorm(volume.vec(), NORM_INFINITY, &norm));
    check(VecNorm(boundary.vec(), NORM_INFINITY, &boundary_norm));
    check(VecAXPY(boundary.vec(), -1.0, volume.vec()));
    check(VecNorm(boundary.vec(), NORM_INFINITY, &difference));

    REQUIRE(norm > 1.0);
    REQUIRE(boundary_norm > 1.0);
    REQUIRE(difference <= tolerance * norm);
}

TEST_CASE("A form on faces built on every element of the rank assembles as "
          "the form of the space",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Degrees 2, 1 and 1 on 5 x 3 x 2 elements
    const std::array<BSpline, 3> bases = test_bases(true);
    const std::array<KnotVector, 3> knots{
        bases[0].knot_vector(), bases[1].knot_vector(), bases[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const Quadrature<3> quadrature({rule, rule, rule});
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const FunctionSpace<3> space(knots, elements);
    const auto [begin, end] = elements.owned_box();

    const int k = GENERATE(0, 1, 2);
    const Side side = GENERATE(Side::lower, Side::upper);
    CAPTURE(k, side == Side::upper);

    // The form of the space holds the elements of the rank on the face of
    // the grid. The other holds that face of every element of the rank,
    // and the assembly still takes those of the face of the grid alone
    const std::vector<LinearTerm<3>> terms{{{0, 0, 0}}, {{1, 0, 1}}};
    const LinearForm<3> of_space(space, quadrature, {k, side}, terms);
    const LinearForm<3> of_every_element(TensorBSpline<3>(bases), begin, end,
                                         quadrature, {k, side}, terms);

    const auto source = [](const Eigen::MatrixXd& points,
                           Eigen::MatrixXd& values) {
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) =
                std::cos(points(0, q) + 2.0 * points(1, q)) - points(2, q);
            values(q, 1) = points(0, q) * points(1, q) + 0.5;
        }
    };

    Vector expected(space.index_map());
    Vector computed = expected.duplicate();

    assemble(of_space, space, source, expected);
    assemble(of_every_element, space, source, computed);

    expected.finalize();
    computed.finalize();

    PetscReal norm = 0.0;
    PetscReal difference = 0.0;
    check(VecNorm(expected.vec(), NORM_INFINITY, &norm));
    check(VecAXPY(computed.vec(), -1.0, expected.vec()));
    check(VecNorm(computed.vec(), NORM_INFINITY, &difference));

    REQUIRE(norm > 0.0);
    REQUIRE(difference <= tolerance * norm);
}

TEST_CASE("A form assembled on a face of the grid is the sum of the "
          "Kronecker products of its global univariate matrices and of the "
          "matrix of the end of the grid",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    SECTION("In one direction")
    {
        // The faces are the two ends of 8 elements: from 3 ranks on, some
        // rank touches neither
        const std::array<BSpline, 3> test = test_bases(false);
        const std::array<BSpline, 3> trial = smooth_trial_bases(false);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(face_assembly_error<1>(
                    {test[0]}, {trial[0]}, {test[0].knot_vector()},
                    {trial[0].knot_vector()}, {rule}, elements)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // 5 x 3 elements
        const std::array<BSpline, 3> test = test_bases(true);
        const std::array<BSpline, 3> trial = smooth_trial_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(face_assembly_error<2>(
                    {test[0], test[1]}, {trial[0], trial[1]},
                    {test[0].knot_vector(), test[1].knot_vector()},
                    {trial[0].knot_vector(), trial[1].knot_vector()},
                    {rule, rule}, elements)
                <= tolerance);
    }

    SECTION("In three directions")
    {
        // 5 x 3 x 2 elements
        const std::array<BSpline, 3> test = test_bases(true);
        const std::array<BSpline, 3> trial = smooth_trial_bases(true);
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(face_assembly_error<3>(
                    test, trial,
                    {test[0].knot_vector(), test[1].knot_vector(),
                     test[2].knot_vector()},
                    {trial[0].knot_vector(), trial[1].knot_vector(),
                     trial[2].knot_vector()},
                    {rule, rule, rule}, elements)
                <= tolerance);
    }

    SECTION("With one element in a direction")
    {
        // 8 x 1 elements: the two faces of the second direction lie on
        // the same elements, each integrated from its own end
        const std::array<BSpline, 3> test = test_bases(false);
        const std::array<BSpline, 3> trial = smooth_trial_bases(false);
        const std::vector<double> one_element{0.25, 1.0};
        const BSpline test_1 = basis_over(2, one_element, 1);
        const BSpline trial_1 = basis_over(3, one_element, 1);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 1}, {size, 1});

        REQUIRE(face_assembly_error<2>(
                    {test[0], test_1}, {trial[0], trial_1},
                    {test[0].knot_vector(), test_1.knot_vector()},
                    {trial[0].knot_vector(), trial_1.knot_vector()},
                    {rule, rule}, elements)
                <= tolerance);
    }
}

TEST_CASE("The rows of a form and the blocks of its faces, added in either "
          "order before the values are sent, give the sum of the two",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // Different spaces for the two functions, on 5 x 3 x 2 elements
    const std::array<BSpline, 3> test = test_bases(true);
    const std::array<BSpline, 3> trial = smooth_trial_bases(true);
    const std::array<KnotVector, 3> test_knots{
        test[0].knot_vector(), test[1].knot_vector(), test[2].knot_vector()};
    const std::array<KnotVector, 3> trial_knots{
        trial[0].knot_vector(), trial[1].knot_vector(), trial[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));

    // The form on the elements alone, that on the six faces alone, and
    // both in one matrix: the rows first, or the faces first
    Assembly<3> of_elements(test_knots, trial_knots, {rule, rule, rule},
                            elements);
    Assembly<3> of_faces(test_knots, trial_knots, {rule, rule, rule}, elements);
    Assembly<3> rows_first(test_knots, trial_knots, {rule, rule, rule},
                           elements);
    Assembly<3> faces_first(test_knots, trial_knots, {rule, rule, rule},
                            elements);

    // A coefficient that varies along the faces, one column per term
    const auto coefficient = [](const Eigen::MatrixXd& points,
                                Eigen::MatrixXd& values) {
        // Loop over the points q of the face
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            const double kappa =
                1.0 + points(0, q) - 0.5 * points(1, q) * points(2, q);

            // Loop over the terms t
            for (Eigen::Index t = 0; t < values.cols(); ++t) {
                values(q, t) = kappa + static_cast<double>(t);
            }
        }
    };

    of_elements.add(general_terms<3>(), true);
    rows_first.add(general_terms<3>(), true);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            const BilinearForm<3> form(
                of_faces.test_space, of_faces.trial_space, of_faces.quadrature,
                {k, side}, face_terms<3>(k));

            assemble(form, of_faces.test_space, of_faces.trial_space,
                     coefficient, of_faces.matrix);
            assemble(form, rows_first.test_space, rows_first.trial_space,
                     coefficient, rows_first.matrix);
            assemble(form, faces_first.test_space, faces_first.trial_space,
                     coefficient, faces_first.matrix);
        }
    }

    faces_first.add(general_terms<3>(), true);

    of_elements.matrix.finalize();
    of_faces.matrix.finalize();
    rows_first.matrix.finalize();
    faces_first.matrix.finalize();

    // Differences with the sum, which every rank computes alike
    PetscReal norm_of_elements = 0.0;
    PetscReal norm_of_faces = 0.0;
    PetscReal rows_first_error = 0.0;
    PetscReal faces_first_error = 0.0;
    check(MatNorm(of_elements.matrix.mat(), NORM_FROBENIUS, &norm_of_elements));
    check(MatNorm(of_faces.matrix.mat(), NORM_FROBENIUS, &norm_of_faces));
    check(MatAXPY(of_elements.matrix.mat(), 1.0, of_faces.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatAXPY(rows_first.matrix.mat(), -1.0, of_elements.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatAXPY(faces_first.matrix.mat(), -1.0, of_elements.matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(rows_first.matrix.mat(), NORM_FROBENIUS, &rows_first_error));
    check(
        MatNorm(faces_first.matrix.mat(), NORM_FROBENIUS, &faces_first_error));

    REQUIRE(norm_of_elements > 1.0);
    REQUIRE(norm_of_faces > 1.0);
    REQUIRE(rows_first_error <= tolerance * norm_of_elements);
    REQUIRE(faces_first_error <= tolerance * norm_of_elements);
}

TEST_CASE("The fluxes of the trial functions through the faces of the grid "
          "are their stiffness and their Laplacians by the test functions",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // On 5 x 3 x 2 elements, trial functions with continuous first
    // derivatives, so that their Laplacian has no part at the knots, and
    // test functions that are only continuous
    const std::array<BSpline, 3> test = test_bases(true);
    const std::array<BSpline, 3> trial = smooth_trial_bases(true);
    const std::array<KnotVector, 3> test_knots{
        test[0].knot_vector(), test[1].knot_vector(), test[2].knot_vector()};
    const std::array<KnotVector, 3> trial_knots{
        trial[0].knot_vector(), trial[1].knot_vector(), trial[2].knot_vector()};
    const GaussLegendre rule(num_points);
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));

    // Green's identity for a test function N and a trial function M:
    // int grad N . grad M + int N Laplacian M = int_boundary N d_n M
    std::vector<BilinearTerm<3>> volume_terms;

    for (int k = 0; k < 3; ++k) {
        BilinearTerm<3> stiffness{{}, {}, 1.0};
        stiffness.test_orders[k] = 1;
        stiffness.trial_orders[k] = 1;
        volume_terms.push_back(stiffness);

        BilinearTerm<3> laplacian{{}, {}, 1.0};
        laplacian.trial_orders[k] = 2;
        volume_terms.push_back(laplacian);
    }

    Assembly<3> volume(test_knots, trial_knots, {rule, rule, rule}, elements);
    Assembly<3> identity(test_knots, trial_knots, {rule, rule, rule}, elements);

    volume.add(volume_terms, true);
    identity.add(volume_terms, true);

    // A coefficient of one
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 3; ++k) {
        // Loop over the two sides of direction k
        for (const Side side : {Side::lower, Side::upper}) {
            // Minus the flux N d_n M, with d_n = -d_k on the lower side
            // and +d_k on the upper one
            BilinearTerm<3> flux{{}, {}, side == Side::lower ? 1.0 : -1.0};
            flux.trial_orders[k] = 1;

            const BilinearForm<3> form(identity.test_space,
                                       identity.trial_space,
                                       identity.quadrature, {k, side}, {flux});

            assemble(form, identity.test_space, identity.trial_space, one,
                     identity.matrix);
        }
    }

    volume.matrix.finalize();
    identity.matrix.finalize();

    PetscReal norm = 0.0;
    PetscReal residual = 0.0;
    check(MatNorm(volume.matrix.mat(), NORM_INFINITY, &norm));
    check(MatNorm(identity.matrix.mat(), NORM_INFINITY, &residual));

    INFO("residual " << residual << " against " << norm);
    REQUIRE(norm > 1.0);
    REQUIRE(residual <= tolerance * norm);
}

TEST_CASE("A condition assembled on the faces of the grid gives the terms of "
          "its method, assembled as forms on those faces",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // A different degree in every direction, a rule that integrates its
    // products exactly, and end elements of six different lengths
    const std::array<KnotVector, 3> knots = condition_knots(true);
    const std::array<GaussLegendre, 3> rules{GaussLegendre(3), GaussLegendre(4),
                                             GaussLegendre(2)};

    SECTION("The penalty of a face is that of no other degree or length")
    {
        // The square of the number of functions of each degree over the
        // length of each end element: the penalty of a face is one of
        // them, and a penalty with the degree or the length of another
        // direction or of the other end is another
        std::vector<double> candidates;

        // Loop over the directions k of the degree
        for (int k = 0; k < 3; ++k) {
            const double num_active_k = knots[k].degree() + 1.0;

            // Loop over the directions l of the length
            for (int l = 0; l < 3; ++l) {
                const double num_active_l = knots[l].degree() + 1.0;

                // Loop over the two ends of direction l
                for (const Side side : {Side::lower, Side::upper}) {
                    candidates.push_back(num_active_k * num_active_k
                                         * unit_penalty(knots[l], side)
                                         / (num_active_l * num_active_l));
                }
            }
        }

        std::ranges::sort(candidates);

        bool distinct = true;

        // Loop over the candidates n, each against the one before it
        for (std::size_t n = 1; n < candidates.size(); ++n) {
            distinct =
                distinct
                && candidates[n] - candidates[n - 1] > 1e-3 * candidates[n];
        }

        REQUIRE(candidates.size() == 18);
        REQUIRE(distinct);
    }

    SECTION("In one direction")
    {
        // The faces are the two ends of 8 elements: from 3 ranks on, some
        // rank touches neither
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});
        const std::array<double, 2> errors = largest_condition_errors<1>(
            {condition_knots(false)[0]}, {rules[0]}, elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In two directions")
    {
        // 5 x 3 elements
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const std::array<double, 2> errors = largest_condition_errors<2>(
            {knots[0], knots[1]}, {rules[0], rules[1]}, elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("In three directions")
    {
        // 5 x 3 x 2 elements
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const std::array<double, 2> errors =
            largest_condition_errors<3>(knots, rules, elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }

    SECTION("With one element in a direction")
    {
        // 8 x 1 elements: the two faces of the second direction lie on
        // the same elements, each with the flux of its own side
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {8, 1}, {size, 1});
        const std::array<double, 2> errors = largest_condition_errors<2>(
            {condition_knots(false)[0],
             basis_over(3, std::vector<double>{0.25, 1.0}, 1).knot_vector()},
            {rules[0], rules[1]}, elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("A form assembled into a block of a matrix of several fields is "
          "the form in the matrix of its two fields",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    SECTION("In one direction")
    {
        // The 5 elements of the shortened direction, cut as evenly as the
        // ranks allow, with more ranks than elements left out
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        REQUIRE(largest_block_error<1>(velocity_and_pressure<1>(), {rule},
                                       elements, every_pair(2))
                <= tolerance);
    }

    SECTION("In two directions, with every pair of fields")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(largest_block_error<2>(velocity_and_pressure<2>(), {rule, rule},
                                       elements, every_pair(3))
                <= tolerance);
    }

    SECTION("In three directions, without the pairs of different components")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(largest_block_error<3>(velocity_and_pressure<3>(),
                                       {rule, rule, rule}, elements,
                                       each_with_itself_and_last(4))
                <= tolerance);
    }
}

TEST_CASE("A load assembled into a block of a vector of several fields is "
          "the load in the vector of its field",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(largest_load_block_error<2>(velocity_and_pressure<2>(),
                                            {rule, rule}, elements)
                <= tolerance);
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(largest_load_block_error<3>(velocity_and_pressure<3>(),
                                            {rule, rule, rule}, elements)
                <= tolerance);
    }
}

TEST_CASE("The blocks of a matrix of several fields take rows, elements and "
          "faces in any order, and rows keep no values for other ranks",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // A velocity and a pressure on 5 x 3 x 2 elements
    const GaussLegendre rule(num_points);
    const Quadrature<3> quadrature({rule, rule, rule});
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const MixedFunctionSpace<3> mixed(velocity_and_pressure<3>(), elements);
    const std::vector<std::array<int, 2>> pairs = each_with_itself_and_last(4);

    Matrix by_rows(mixed, pairs);
    Matrix by_elements(mixed, pairs);
    Matrix forwards(mixed, pairs);
    Matrix backwards(mixed, pairs);

    // A form on a face of the grid between the first component of the
    // velocity and the pressure, with a coefficient that changes along it
    const FunctionSpace<3>& component = mixed.field(0);
    const FunctionSpace<3>& pressure = mixed.field(3);
    const BilinearForm<3> face_form(component, pressure, quadrature,
                                    {0, Side::lower}, face_terms<3>(0));
    const auto coefficient = [](const Eigen::MatrixXd& points,
                                Eigen::MatrixXd& values) {
        // Loop over the terms t, and over the points q of the face
        for (Eigen::Index t = 0; t < values.cols(); ++t) {
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                values(q, t) =
                    (1.0 + static_cast<double>(t)) * value_at(points, q);
            }
        }
    };

    // Loop over the pairs, by their place in the list
    for (std::size_t pair = 0; pair < pairs.size(); ++pair) {
        const auto [f, g] = pairs[pair];
        const FunctionSpace<3>& test = mixed.field(f);
        const FunctionSpace<3>& trial = mixed.field(g);
        const SeparableBilinearForm<3> form(test, trial, quadrature,
                                            general_terms<3>());

        assemble(form, test, by_rows.block(f, g));
        assemble(form, test, trial, by_elements.block(f, g));

        // Rows and elements in turn
        if (pair % 2 == 0) {
            assemble(form, test, forwards.block(f, g));
        }
        else {
            assemble(form, test, trial, forwards.block(f, g));
        }
    }

    // The faces first, and then the same blocks from the last to the
    // first, with rows where the elements were
    assemble(face_form, component, pressure, coefficient,
             backwards.block(0, 3));

    for (std::size_t pair = pairs.size(); pair-- > 0;) {
        const auto [f, g] = pairs[pair];
        const FunctionSpace<3>& test = mixed.field(f);
        const FunctionSpace<3>& trial = mixed.field(g);
        const SeparableBilinearForm<3> form(test, trial, quadrature,
                                            general_terms<3>());

        if (pair % 2 == 0) {
            assemble(form, test, trial, backwards.block(f, g));
        }
        else {
            assemble(form, test, backwards.block(f, g));
        }
    }

    // Values that each rank keeps for the rows of other ranks, before they
    // are sent
    PetscInt kept_by_elements = 0;
    PetscInt kept_by_rows = 0;
    check(MatStashGetInfo(by_elements.mat(), &kept_by_elements, nullptr,
                          nullptr, nullptr));
    check(MatStashGetInfo(by_rows.mat(), &kept_by_rows, nullptr, nullptr,
                          nullptr));

    // A matrix stays assembled until PETSc inserts a value into it, which
    // the rows written to its storage do not need
    PetscBool rows_bypass_petsc = PETSC_FALSE;
    check(MatAssembled(by_rows.mat(), &rows_bypass_petsc));

    // The faces after the rows and the elements
    assemble(face_form, component, pressure, coefficient, by_rows.block(0, 3));
    assemble(face_form, component, pressure, coefficient,
             by_elements.block(0, 3));
    assemble(face_form, component, pressure, coefficient, forwards.block(0, 3));

    by_rows.finalize();
    by_elements.finalize();
    forwards.finalize();
    backwards.finalize();

    // All four give the same matrix. The matrices share their pattern,
    // built alike, so their values are compared in place
    PetscReal norm = 0.0;
    PetscReal error_of_rows = 0.0;
    PetscReal error_forwards = 0.0;
    PetscReal error_backwards = 0.0;
    check(MatNorm(by_elements.mat(), NORM_FROBENIUS, &norm));
    check(
        MatAXPY(by_rows.mat(), -1.0, by_elements.mat(), SAME_NONZERO_PATTERN));
    check(
        MatAXPY(forwards.mat(), -1.0, by_elements.mat(), SAME_NONZERO_PATTERN));
    check(MatAXPY(backwards.mat(), -1.0, by_elements.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(by_rows.mat(), NORM_FROBENIUS, &error_of_rows));
    check(MatNorm(forwards.mat(), NORM_FROBENIUS, &error_forwards));
    check(MatNorm(backwards.mat(), NORM_FROBENIUS, &error_backwards));

    // Reduced across the ranks before asserting, so that all agree
    double most_kept_by_elements = static_cast<double>(kept_by_elements);
    double most_kept_by_rows = static_cast<double>(kept_by_rows);
    double inserted_by_petsc = rows_bypass_petsc == PETSC_TRUE ? 0.0 : 1.0;

    most_kept_by_elements = largest_on_any_rank(most_kept_by_elements);
    most_kept_by_rows = largest_on_any_rank(most_kept_by_rows);
    inserted_by_petsc = largest_on_any_rank(inserted_by_petsc);

    REQUIRE(norm > 0.0);
    REQUIRE(error_of_rows <= tolerance * norm);
    REQUIRE(error_forwards <= tolerance * norm);
    REQUIRE(error_backwards <= tolerance * norm);
    REQUIRE(most_kept_by_rows == 0.0);
    REQUIRE((most_kept_by_elements > 0.0) == (size > 1));
    REQUIRE(inserted_by_petsc == 0.0);
}

TEST_CASE("A block of other fields, or a matrix or a vector of several "
          "fields taken whole, is refused",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // A velocity and a pressure on 5 x 3 elements, whose three fields have
    // different numbers of functions
    const GaussLegendre rule(num_points);
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const MixedFunctionSpace<2> mixed(velocity_and_pressure<2>(), elements);
    const FunctionSpace<2>& velocity = mixed.field(0);
    const FunctionSpace<2>& pressure = mixed.field(2);

    REQUIRE(velocity.index_map().num_global()
            != pressure.index_map().num_global());
    REQUIRE(mixed.field(1).index_map().num_global()
            != pressure.index_map().num_global());

    const SeparableBilinearForm<2> form(velocity, pressure, quadrature,
                                        mass_terms<2>());
    const BilinearForm<2> face_form(velocity, pressure, quadrature,
                                    {0, Side::upper}, mass_terms<2>());
    const LinearForm<2> load_form(velocity, quadrature, {{{0, 0}}});

    Flux<2> flux;
    flux[0] = {FluxTerm<2>{{1, 0}, 1.0}};
    flux[1] = {FluxTerm<2>{{0, 1}, 1.0}};

    const NitscheCondition<2> condition(velocity, quadrature, {0, Side::upper},
                                        flux, 1.0, 2.0);

    // A source, or a coefficient, of one
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    Matrix matrix(mixed, every_pair(3));
    Vector vector(mixed);

    // The sizes and the blocks are the same on every rank, so all the ranks
    // throw alike, before anything is added

    // The block of the two fields the other way, and blocks with one field
    // that is not of the form
    REQUIRE_THROWS_AS(assemble(form, velocity, pressure, matrix.block(2, 0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, velocity, pressure, matrix.block(0, 0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, velocity, pressure, matrix.block(2, 2)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, velocity, matrix.block(2, 0)),
                      std::invalid_argument);

    // By rows, a block with the rows of the form and other columns, to
    // which a row would be written past its nonzeros
    REQUIRE_THROWS_AS(assemble(form, velocity, matrix.block(0, 0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, velocity, matrix.block(0, 1)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        assemble(face_form, velocity, pressure, one, matrix.block(2, 0)),
        std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, velocity, matrix.block(0, 2)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, velocity, matrix.block(2, 0)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(load_form, velocity, one, vector.block(2)),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, velocity, one, vector.block(2)),
                      std::invalid_argument);

    // A matrix or a vector of several blocks, given where one is expected
    REQUIRE_THROWS_AS(assemble(form, velocity, pressure, matrix),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, velocity, matrix), std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(face_form, velocity, pressure, one, matrix),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, velocity, matrix),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(load_form, velocity, one, vector),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, velocity, one, vector),
                      std::invalid_argument);

    // The right blocks are taken
    REQUIRE_NOTHROW(assemble(form, velocity, pressure, matrix.block(0, 2)));
    REQUIRE_NOTHROW(assemble(load_form, velocity, one, vector.block(0)));

    matrix.finalize();
    vector.finalize();
}

TEST_CASE("A condition on several fields assembled on the faces of the grid "
          "gives its terms, assembled one by one into their blocks",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size) || !grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // The velocity of a fluid on every face, with the symmetric method, the
    // skew-symmetric one with the pressure left out of the test side, and a
    // different factor for each field, which tells the factor of a field
    // from that of another
    const GaussLegendre rule(num_points);

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Five elements hold five ranks at most");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const std::vector<std::vector<double>> factors{
            {1.0, 1.0}, {-1.0, 0.0}, {1.0, 0.4}};

        for (const std::vector<double>& theta : factors) {
            const std::array<double, 2> errors =
                mixed_condition_assembly_errors<1>({rule}, elements, theta,
                                                   2.0);

            CAPTURE(theta[0], theta[1], errors[0], errors[1]);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
    }

    SECTION("In two directions")
    {
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const std::vector<std::vector<double>> factors{
            {1.0, 1.0, 1.0}, {-1.0, -1.0, 0.0}, {1.0, 0.4, -0.2}};

        for (const std::vector<double>& theta : factors) {
            const std::array<double, 2> errors =
                mixed_condition_assembly_errors<2>({rule, rule}, elements,
                                                   theta, 2.0);

            CAPTURE(theta[0], theta[1], theta[2], errors[0], errors[1]);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
    }

    SECTION("In three directions")
    {
        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const std::vector<std::vector<double>> factors{{1.0, 1.0, 1.0, 1.0},
                                                       {-1.0, -1.0, -1.0, 0.0},
                                                       {1.0, 0.4, -0.2, -0.8}};

        for (const std::vector<double>& theta : factors) {
            const std::array<double, 2> errors =
                mixed_condition_assembly_errors<3>({rule, rule, rule}, elements,
                                                   theta, 2.0);

            CAPTURE(theta[0], theta[1], theta[2], theta[3], errors[0],
                    errors[1]);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
    }
}

TEST_CASE("A condition on several fields is refused by a matrix without the "
          "block of one of its pairs, by a vector without one of its fields, "
          "and by those of a space of other sizes",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const GaussLegendre rule(num_points);
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const MixedFunctionSpace<2> mixed(velocity_and_pressure<2>(), elements);
    const std::vector<ImposedField<2>> imposed = velocity_with_traction<2>();
    const std::vector<double> constants{6.0, 3.0};
    const Face face{0, Side::upper};

    // On a face normal to direction 0, the pressure on the test side needs
    // the block of the rows of the pressure and the columns of component 0
    const MixedNitscheCondition<2> condition(mixed, quadrature, face, imposed,
                                             std::vector<double>{1.0, 1.0, 1.0},
                                             constants);
    const MixedNitscheCondition<2> pressure_free(
        mixed, quadrature, face, imposed, std::vector<double>{1.0, 1.0, 0.0},
        constants);

    std::vector<std::array<int, 2>> pairs = every_pair(3);
    std::erase(pairs, std::array<int, 2>{2, 0});

    Matrix without_block(mixed, pairs);
    Matrix of_one_field(mixed.field(0), mixed.field(0));
    Vector vector(mixed);
    Vector of_one_field_vector(mixed.field(0).index_map());

    // The same fields with the two components exchanged: a space with the
    // same pairs, whose blocks have other sizes
    const std::vector<std::array<KnotVector, 2>> fields =
        velocity_and_pressure<2>();
    const MixedFunctionSpace<2> exchanged({fields[1], fields[0], fields[2]},
                                          elements);

    REQUIRE(mixed.field(0).index_map().num_global()
            != mixed.field(1).index_map().num_global());

    Matrix of_other_sizes(exchanged, every_pair(3));
    Vector vector_of_other_sizes(exchanged);

    // The values of the two components
    const auto data = [](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& values) {
        // Loop over the points q of the face
        for (Eigen::Index q = 0; q < points.cols(); ++q) {
            values(q, 0) = velocity_at(points, q, 0);
            values(q, 1) = velocity_at(points, q, 1);
        }
    };

    // The blocks are the same on every rank, so all the ranks throw alike,
    // before anything is added
    REQUIRE_THROWS_AS(assemble(condition, mixed, without_block),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, mixed, of_one_field),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, mixed, data, of_one_field_vector),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, mixed, of_other_sizes),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, mixed, data, vector_of_other_sizes),
                      std::invalid_argument);

    // With the pressure left out of the test side that block is not needed
    REQUIRE_NOTHROW(assemble(pressure_free, mixed, without_block));
    REQUIRE_NOTHROW(assemble(condition, mixed, data, vector));

    without_block.finalize();
    of_one_field.finalize();
    of_other_sizes.finalize();
    vector.finalize();
    of_one_field_vector.finalize();
    vector_of_other_sizes.finalize();
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/linalg/vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>
#include <iguanax/tensor/global_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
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

/// @brief Mass form: one term of orders zero
template<int d> std::vector<BilinearTerm<d>> mass_terms()
{
    return {BilinearTerm<d>{{}, {}, 1.0}};
}

/// @brief A form that is not symmetric: a diffusion of coefficient 0.5, a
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
///        the elements, their bases and the rule, which give the form on
///        the box of the rank, and the matrix
template<int d> struct Assembly
{
    Assembly(const std::array<BSpline, d>& test,
             const std::array<BSpline, d>& trial,
             const std::array<KnotVector, d>& test_knots,
             const std::array<KnotVector, d>& trial_knots,
             const std::array<GaussLegendre, d>& rules,
             const CartesianPartition<d>& elements)
        : test_basis(test),
          trial_basis(trial),
          quadrature(rules),
          test_space(test_knots, elements),
          trial_space(trial_knots, elements),
          matrix(test_space, trial_space)
    {
    }

    /// @brief Adds a form to the matrix: its element matrices on the
    ///        elements of the rank, or the rows of the test functions that
    ///        the rank owns
    void add(std::vector<BilinearTerm<d>> terms, bool by_rows)
    {
        const auto [begin, end] = test_space.elements().owned_box();
        const SeparableBilinearForm<d> form(test_basis, trial_basis, begin, end,
                                            quadrature, std::move(terms));

        if (by_rows) {
            assemble(form, test_space, matrix);
        }
        else {
            assemble(form, test_space, trial_space, matrix);
        }
    }

    /// @brief Basis of the test functions, which the forms evaluate
    TensorBSpline<d> test_basis;

    /// @brief Basis of the trial functions, which the forms evaluate
    TensorBSpline<d> trial_basis;

    /// @brief Rule of the elements
    Quadrature<d> quadrature;

    /// @brief Space of the test functions, the rows
    FunctionSpace<d> test_space;

    /// @brief Space of the trial functions, the columns
    FunctionSpace<d> trial_space;

    /// @brief Matrix of the two spaces
    Matrix matrix;
};

/// @brief Largest difference, over the rows of every rank, between a form
///        assembled by elements or by rows and the sum over its terms of
///        the products of their global univariate matrices, relative to the
///        largest entry when it exceeds one
template<int d>
double assembly_error(const std::array<BSpline, d>& test,
                      const std::array<BSpline, d>& trial,
                      const std::array<KnotVector, d>& test_knots,
                      const std::array<KnotVector, d>& trial_knots,
                      const std::array<GaussLegendre, d>& rules,
                      const CartesianPartition<d>& elements,
                      const std::vector<BilinearTerm<d>>& terms,
                      bool by_rows)
{
    Assembly<d> assembly(test, trial, test_knots, trial_knots, rules, elements);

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

    const Mat mat = assembly.matrix.mat();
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
                double product = terms[t].coefficient;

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
double integral_error(const std::array<BSpline, d>& bases,
                      const std::array<KnotVector, d>& knots,
                      const Quadrature<d>& quadrature,
                      const CartesianPartition<d>& elements)
{
    const TensorBSpline<d> basis(bases);
    const FunctionSpace<d> space(knots, elements);
    const auto [begin, end] = elements.owned_box();

    std::vector<LinearTerm<d>> terms(1);
    terms[0].test_orders.fill(0);

    const LinearForm<d> form(basis, begin, end, quadrature, terms);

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

} // namespace

TEST_CASE("An assembled form is the sum of the Kronecker products of its "
          "global univariate matrices",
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

    SECTION("In one direction")
    {
        // 8 elements, which 3 ranks do not split evenly
        const std::array<BSpline, 3> test = test_bases(false);
        const std::array<BSpline, 3> trial = trial_bases(false);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {8}, {size});

        REQUIRE(assembly_error<1>({test[0]}, {trial[0]},
                                  {test[0].knot_vector()},
                                  {trial[0].knot_vector()}, {rule}, elements,
                                  mass_terms<1>(), by_rows)
                <= tolerance);
        REQUIRE(assembly_error<1>({test[0]}, {trial[0]},
                                  {test[0].knot_vector()},
                                  {trial[0].knot_vector()}, {rule}, elements,
                                  general_terms<1>(), by_rows)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // 5 x 3 elements
        const std::array<BSpline, 3> test = test_bases(true);
        const std::array<BSpline, 3> trial = trial_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(
            assembly_error<2>({test[0], test[1]}, {trial[0], trial[1]},
                              {test[0].knot_vector(), test[1].knot_vector()},
                              {trial[0].knot_vector(), trial[1].knot_vector()},
                              {rule, rule}, elements, mass_terms<2>(), by_rows)
            <= tolerance);
        REQUIRE(assembly_error<2>(
                    {test[0], test[1]}, {trial[0], trial[1]},
                    {test[0].knot_vector(), test[1].knot_vector()},
                    {trial[0].knot_vector(), trial[1].knot_vector()},
                    {rule, rule}, elements, general_terms<2>(), by_rows)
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
                                  by_rows)
                <= tolerance);
        REQUIRE(assembly_error<3>(test, trial, test_knots, trial_knots,
                                  {rule, rule, rule}, elements,
                                  general_terms<3>(), by_rows)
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

    Assembly<3> mass(bases, bases, knots, knots, {rule, rule, rule}, elements);
    Assembly<3> laplacian(bases, bases, knots, knots, {rule, rule, rule},
                          elements);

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
    Assembly<2> whole({test[0], test[1]}, {trial[0], trial[1]}, test_knots,
                      trial_knots, {rule, rule}, elements);

    whole.add(all_terms, false);
    whole.matrix.finalize();

    // The first form by its element matrices, and the second by them or by
    // its rows
    const bool by_rows = GENERATE(false, true);
    CAPTURE(by_rows);

    // The two forms, one after the other, before the rows of other ranks
    // are sent
    Assembly<2> separate({test[0], test[1]}, {trial[0], trial[1]}, test_knots,
                         trial_knots, {rule, rule}, elements);

    separate.add(mass_terms<2>(), false);
    separate.add(general_terms<2>(), by_rows);
    separate.matrix.finalize();

    // The whole form twice, and once more after the matrix was finalized
    Assembly<2> twice({test[0], test[1]}, {trial[0], trial[1]}, test_knots,
                      trial_knots, {rule, rule}, elements);

    twice.add(all_terms, by_rows);
    twice.add(all_terms, by_rows);
    twice.matrix.finalize();

    Assembly<2> again({test[0], test[1]}, {trial[0], trial[1]}, test_knots,
                      trial_knots, {rule, rule}, elements);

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
          "PETSc inserts none",
          "[assemble]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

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

    Assembly<3> by_elements(test, trial, test_knots, trial_knots,
                            {rule, rule, rule}, elements);
    Assembly<3> by_rows(test, trial, test_knots, trial_knots,
                        {rule, rule, rule}, elements);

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

    Assembly<3> mass(bases, bases, knots, knots, {rule, rule, rule}, elements);

    mass.add(mass_terms<3>(), true);
    mass.matrix.finalize();

    // The source f(u) = (1 + 2 u_0) (3 - u_1) (0.5 + u_2), linear in each
    // coordinate, is a function of the space
    const auto [begin, end] = elements.owned_box();
    const LinearForm<3> form(mass.test_basis, begin, end, mass.quadrature,
                             {{{0, 0, 0}}});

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

        REQUIRE(integral_error<1>({all[0]}, {all[0].knot_vector()},
                                  Quadrature<1>({rule}), elements)
                <= tolerance);
    }

    SECTION("In two directions")
    {
        // Degrees 2 and 1 on 5 x 3 elements
        const std::array<BSpline, 3> all = test_bases(true);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(integral_error<2>({all[0], all[1]},
                                  {all[0].knot_vector(), all[1].knot_vector()},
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
    const TensorBSpline<3> basis(bases);
    const Quadrature<3> quadrature({rule, rule, rule});
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const FunctionSpace<3> space(knots, elements);
    const auto [begin, end] = elements.owned_box();

    const LinearForm<3> load_form(basis, begin, end, quadrature, {{{0, 0, 0}}});
    const LinearForm<3> gradient_form(basis, begin, end, quadrature,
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

    REQUIRE(load_error <= tolerance);
    REQUIRE(flux_error <= tolerance);
    REQUIRE_THAT(load_sum, WithinRel(5.0 * 3.0 * 1.5, tolerance));
    REQUIRE(std::abs(flux_sum) <= 10.0 * tolerance);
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
    const std::array<BSpline, 2> bases{all[0], all[1]};
    const std::array<KnotVector, 2> knots{bases[0].knot_vector(),
                                          bases[1].knot_vector()};
    const GaussLegendre rule(num_points);
    const TensorBSpline<2> basis(bases);
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> space(knots, elements);
    const auto [begin, end] = elements.owned_box();
    const LinearForm<2> form(basis, begin, end, quadrature, {{{0, 0}}});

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
    const TensorBSpline<2> test_basis({test[0], test[1]});
    const TensorBSpline<2> trial_basis({trial[0], trial[1]});
    const Quadrature<2> quadrature({rule, rule});
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);
    const auto [begin, end] = elements.owned_box();

    const SeparableBilinearForm<2> form(test_basis, trial_basis, begin, end,
                                        quadrature, mass_terms<2>());
    const LinearForm<2> load_form(test_basis, begin, end, quadrature,
                                  {{{0, 0}}});

    // A source of one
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
    REQUIRE_THROWS_AS(assemble(load_form, test_space, one, load_of_trial_space),
                      std::invalid_argument);
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/skeleton_ghost_penalty.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/forms/skeleton_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/element_weights.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/linalg/matrix.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>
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
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <mpi.h>
#include <petscmat.h>

using iguanax::assemble;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::ElementWeights;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::Matrix;
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonGhostPenalty;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-12;

/// @brief Points of the rules, enough for every product of the bases of
///        the tests
constexpr int num_points = 5;

/// @brief Constant of the penalties of the tests
constexpr double kappa = 1.5;

/// @brief The two sides of a face: the element before it and the one after
constexpr std::array<Side, 2> sides{Side::lower, Side::upper};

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

/// @brief Largest value of a number over the ranks
double largest_on_any_rank(double value)
{
    MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

    return value;
}

/// @brief Sum of a count over the ranks
int sum_over_ranks(int count)
{
    MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    return count;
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
///        repeated its own number of times
BSpline basis_over(int degree,
                   const std::vector<double>& breakpoints,
                   const std::vector<int>& multiplicities)
{
    std::vector<double> knots(degree + 1, breakpoints.front());

    for (std::size_t b = 1; b + 1 < breakpoints.size(); ++b) {
        knots.insert(knots.end(), multiplicities[b - 1], breakpoints[b]);
    }

    knots.insert(knots.end(), degree + 1, breakpoints.back());

    return BSpline(KnotVector(degree, knots));
}

/// @brief Bases of degrees 2, 3 and 2 on 5, 3 and 2 elements of unequal
///        lengths, smooth at some knots, only continuous at others and
///        discontinuous at one: the derivatives that jump change from a
///        face to the next
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0, 3.5}, {2, 1, 3, 1}),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, {1, 4}),
            basis_over(2, {0.0, 0.5, 1.5}, {2})};
}

/// @brief Knot vectors of the first d bases of a list of three
template<int d>
std::array<KnotVector, d> knots_of(const std::array<BSpline, 3>& bases)
{
    if constexpr (d == 1) {
        return {bases[0].knot_vector()};
    }
    else if constexpr (d == 2) {
        return {bases[0].knot_vector(), bases[1].knot_vector()};
    }
    else {
        return {bases[0].knot_vector(), bases[1].knot_vector(),
                bases[2].knot_vector()};
    }
}

/// @brief The rule of the tests in every direction
template<int d> Quadrature<d> quadrature_of()
{
    const GaussLegendre rule(num_points);

    if constexpr (d == 1) {
        return Quadrature<1>({rule});
    }
    else if constexpr (d == 2) {
        return Quadrature<2>({rule, rule});
    }
    else {
        return Quadrature<3>({rule, rule, rule});
    }
}

/// @brief Breakpoints of a direction: where its elements start, and where
///        the last one ends
std::vector<double> breakpoints_of(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int num_elements = knot_vector.num_elements();
    std::vector<double> breakpoints;

    for (int e = 0; e < num_elements; ++e) {
        breakpoints.push_back(knots[knot_vector.element_span(e)]);
    }

    breakpoints.push_back(
        knots[knot_vector.element_span(num_elements - 1) + 1]);

    return breakpoints;
}

/// @brief Weight of an element from its index in each direction: one, a
///        value above one, zero, a fraction, and the largest number below
///        one. Along every direction of the grids of the tests, some
///        neighbours both have at least one, and a penalty leaves out their
///        face. Of the faces that it takes, some have an element below one
///        before them and one of at least one after them, and others the
///        opposite
template<int d> double scattered_weight(const std::array<int, d>& element)
{
    constexpr std::array<double, 8> values{
        1.0, 1.75, 0.0, 1.0, 0.35, 0.0, 0x1.fffffffffffffp-1, 1.0};
    int sum = 0;

    for (int k = 0; k < d; ++k) {
        sum += (2 * k + 1) * element[k];
    }

    return values[static_cast<std::size_t>(sum % 8)];
}

/// @brief Weights that the calling rank gives of its own elements, in the
///        order of their global indices, the box of the rank with
///        direction 0 fastest, from the weight of an element given its
///        index in each direction
template<int d>
std::vector<double> owned_weights(
    const CartesianPartition<d>& elements,
    const std::function<double(const std::array<int, d>&)>& weight)
{
    const auto [begin, end] = elements.owned_box();
    std::vector<double> owned(static_cast<std::size_t>(elements.num_owned()));

    // Loop over the elements e of the rank
    for (std::int32_t e = 0; e < elements.num_owned(); ++e) {
        std::array<int, d> element;
        std::int32_t rest = e;

        // Loop over the directions k of the element
        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];

            element[k] = begin[k] + rest % width;
            rest /= width;
        }

        owned[static_cast<std::size_t>(e)] = weight(element);
    }

    return owned;
}

/// @brief Mean of the lengths of the element before a face and of the one
///        after it, along the normal of the face, from the coordinate of
///        its points along that normal: a breakpoint of the direction
double mean_length_at(const std::vector<double>& breakpoints, double coordinate)
{
    const std::size_t b = static_cast<std::size_t>(
        std::lower_bound(breakpoints.begin(), breakpoints.end(), coordinate)
        - breakpoints.begin());

    return 0.5 * (breakpoints[b + 1] - breakpoints[b - 1]);
}

/// @brief Constant of the derivatives of an order, kappa / ((l!)^2 (2l + 1)),
///        by the power 2l - 1 of a length
double scaling_of(int order, double length)
{
    const double factorial = std::tgamma(order + 1.0);

    return kappa / (factorial * factorial * (2 * order + 1))
           * std::pow(length, 2 * order - 1);
}

/// @brief What the assembly of a penalty with the scattered weights gives
///        against the forms on the faces between two elements
struct AssemblyError
{
    /// @brief Norm of the difference between the two matrices, relative to
    ///        that of the matrix of the forms
    double error;

    /// @brief Norm of the matrix of the forms
    double norm;

    /// @brief Number of faces, over every rank, that the rule takes
    int num_taken;

    /// @brief Number of faces, over every rank, that the rule leaves out
    int num_left_out;
};

/// @brief Difference between a penalty assembled with the scattered weights
///        and its terms assembled through the forms on the faces between
///        two elements, with the rule of the faces and the scaling written
///        here. The forms take the jumps of the derivatives of every order
///        at every face: one that is continuous at a knot has no jump there
template<int d>
AssemblyError assembly_error(const CartesianPartition<d>& elements)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const ElementWeights<d> weights(
        elements, owned_weights<d>(elements, scattered_weight<d>));
    const std::span<const double> weight_of = weights.values();

    const SkeletonGhostPenalty<d> penalty(space, quadrature, kappa);

    Matrix matrix(space, space, Pattern::faces);
    Matrix expected(space, space, Pattern::faces);

    assemble(penalty, space, weights, matrix);

    int num_taken = 0;
    int num_left_out = 0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::vector<double> breakpoints = breakpoints_of(knots[k]);
        const int degree = knots[k].degree();

        // The derivatives of each order along the normal of the two
        // functions, for the four pairs of sides: a jump is the function of
        // the element after less that of the element before, so two equal
        // sides have the sign plus and two other sides the sign minus
        std::vector<SkeletonBilinearTerm<d>> terms;

        // Loop over the orders l of the derivatives
        for (int l = 0; l <= degree; ++l) {
            std::array<int, d> orders{};

            orders[k] = l;

            // Loop over the sides of the test function
            for (const Side test_side : sides) {
                // Loop over the sides of the trial function
                for (const Side trial_side : sides) {
                    terms.push_back({test_side, orders, trial_side, orders,
                                     test_side == trial_side ? 1.0 : -1.0});
                }
            }
        }

        const SkeletonBilinearForm<d> form(space, space, quadrature, k, terms);

        assemble(
            form, space, space,
            [&](std::int32_t before, std::int32_t after,
                const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                // The rule: a face is left out between two elements that
                // are both full, or more
                if (weight_of[before] >= 1.0 && weight_of[after] >= 1.0) {
                    ++num_left_out;

                    return false;
                }

                ++num_taken;

                const double length = mean_length_at(breakpoints, points(k, 0));

                // Loop over the orders l, four terms each
                for (int l = 0; l <= degree; ++l) {
                    values.middleCols(4 * l, 4).setConstant(
                        scaling_of(l, length));
                }

                return true;
            },
            expected);
    }

    matrix.finalize();
    expected.finalize();

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    check(MatNorm(expected.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(matrix.mat(), -1.0, expected.mat(), SAME_NONZERO_PATTERN));
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &error));

    return {error / norm, norm, sum_over_ranks(num_taken),
            sum_over_ranks(num_left_out)};
}

/// @brief Global mass matrix of a direction: the integrals over its
///        elements of every test function by every trial function
Eigen::MatrixXd mass_matrix(const BSpline& basis)
{
    const KnotVector& knots = basis.knot_vector();
    const SeparableBilinearForm<1> form(
        TensorBSpline<1>({basis}), TensorBSpline<1>({basis}), {0},
        {knots.num_elements()}, Quadrature<1>({GaussLegendre(num_points)}),
        {{{0}, {0}, 1.0}});

    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(knots.num_functions(), knots.num_functions());
    Eigen::MatrixXd workspace;
    Eigen::MatrixXd of_element;

    for (int e = 0; e < knots.num_elements(); ++e) {
        form.matrix_on({e}, workspace, of_element);

        matrix.block(knots.first_active(e), knots.first_active(e),
                     of_element.rows(), of_element.cols()) += of_element;
    }

    return matrix;
}

/// @brief Global matrix of the jumps of a direction, without the forms on
///        the faces: at each knot between two elements, the jumps of the
///        derivatives of each order that jumps there of every function,
///        read from the two elements, by the scaling of the order with the
///        mean of the two lengths
Eigen::MatrixXd jump_matrix(const BSpline& basis)
{
    const KnotVector& knots = basis.knot_vector();
    const std::vector<double> breakpoints = breakpoints_of(knots);
    const int degree = knots.degree();
    const Eigen::Index num_active = knots.num_active();

    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(knots.num_functions(), knots.num_functions());
    std::vector<Eigen::MatrixXd> before(static_cast<std::size_t>(degree) + 1);
    std::vector<Eigen::MatrixXd> after(static_cast<std::size_t>(degree) + 1);

    // Loop over the elements e that have one after them
    for (int e = 0; e + 1 < knots.num_elements(); ++e) {
        const std::size_t b = static_cast<std::size_t>(e) + 1;
        const double knot = breakpoints[b];
        const double length = 0.5 * (breakpoints[b + 1] - breakpoints[b - 1]);

        // The element after the knot has as many functions that the one
        // before has not as the knot is repeated, and as many derivatives
        // jump there, from that of the degree down
        const int multiplicity =
            knots.first_active(e + 1) - knots.first_active(e);

        basis.derivatives_on(e, {&knot, 1}, before);
        basis.derivatives_on(e + 1, {&knot, 1}, after);

        // Loop over the orders l that jump at the knot
        for (int l = std::max(degree - multiplicity + 1, 0); l <= degree; ++l) {
            const std::size_t order = static_cast<std::size_t>(l);
            Eigen::VectorXd jump = Eigen::VectorXd::Zero(knots.num_functions());

            jump.segment(knots.first_active(e + 1), num_active) +=
                after[order].col(0);
            jump.segment(knots.first_active(e), num_active) -=
                before[order].col(0);

            matrix += scaling_of(l, length) * jump * jump.transpose();
        }
    }

    return matrix;
}

/// @brief First function of each range of functions of each direction,
///        followed by the number of functions of the direction: the cuts
///        that number the functions of a space
template<int d>
std::array<std::vector<int>, d> function_cuts(
    const std::array<KnotVector, d>& knots,
    const CartesianPartition<d>& elements)
{
    std::array<std::vector<int>, d> cuts;

    // Rank of the second range of direction k: the ranks are numbered with
    // direction 0 fastest
    int stride = 1;

    // Loop over the directions k
    for (int k = 0; k < d; ++k) {
        // Loop over the ranges of the direction, one per rank along it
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

        // Loop over the directions k of the function
        for (int k = 0; k < d; ++k) {
            function[k] = static_cast<int>(rest % knots[k].num_functions());
            rest /= knots[k].num_functions();
        }

        functions[global_index<d>(cuts, function)] = function;
    }

    return functions;
}

/// @brief Largest difference, over the rows of every rank, between a matrix
///        and the sum of some Kronecker products of one global matrix per
///        direction, relative to the largest entry of that sum. Every
///        nonzero that the matrix holds is compared
template<int d>
double matrix_error(const Matrix& matrix,
                    const std::array<KnotVector, d>& knots,
                    const CartesianPartition<d>& elements,
                    const std::vector<std::array<Eigen::MatrixXd, d>>& factors)
{
    const std::vector<std::array<int, d>> functions =
        functions_by_global_index<d>(knots, elements);

    const Mat mat = matrix.mat();
    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(mat, &first_row, &last_row));

    double error = 0.0;
    double scale = 0.0;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        const std::array<int, d>& i = functions[row];

        PetscInt num_columns = 0;
        const PetscInt* column_indices = nullptr;
        const PetscScalar* values = nullptr;
        check(MatGetRow(mat, row, &num_columns, &column_indices, &values));

        // Loop over the nonzeros c of the row
        for (PetscInt c = 0; c < num_columns; ++c) {
            const std::array<int, d>& j = functions[column_indices[c]];

            // sum_{t} prod_{k} G_k[i_k, j_k]
            double expected = 0.0;

            // Loop over the products t
            for (const std::array<Eigen::MatrixXd, d>& of_term : factors) {
                double product = 1.0;

                // Loop over the directions k of the product
                for (int k = 0; k < d; ++k) {
                    product *= of_term[k](i[k], j[k]);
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

/// @brief Difference between a penalty assembled where every element has
///        one weight below one, so that it takes every face of the grid,
///        and the Kronecker products that the faces normal to each
///        direction add up to: the global matrix of the jumps along the
///        normal by the global mass matrices along the other directions.
///        Relative to the largest entry
template<int d>
double error_on_every_face(const CartesianPartition<d>& elements, double weight)
{
    const std::array<BSpline, 3> bases = test_bases();
    const std::array<KnotVector, d> knots = knots_of<d>(bases);
    const FunctionSpace<d> space(knots, elements);
    const SkeletonGhostPenalty<d> penalty(space, quadrature_of<d>(), kappa);
    const ElementWeights<d> weights(
        elements, std::vector<double>(
                      static_cast<std::size_t>(elements.num_owned()), weight));

    Matrix matrix(space, space, Pattern::faces);

    assemble(penalty, space, weights, matrix);
    matrix.finalize();

    std::vector<std::array<Eigen::MatrixXd, d>> factors;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        std::array<Eigen::MatrixXd, d> of_direction;

        // Loop over the directions l of the product
        for (int l = 0; l < d; ++l) {
            of_direction[l] =
                l == k ? jump_matrix(bases[l]) : mass_matrix(bases[l]);
        }

        factors.push_back(of_direction);
    }

    return matrix_error<d>(matrix, knots, elements, factors);
}

/// @brief Norm of what a penalty adds where the elements have the weights
///        one and another one, in turn along direction 0
template<int d>
double norm_added(const CartesianPartition<d>& elements, double other)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const SkeletonGhostPenalty<d> penalty(space, quadrature_of<d>(), kappa);
    const ElementWeights<d> weights(
        elements,
        owned_weights<d>(elements, [other](const std::array<int, d>& element) {
            return element[0] % 2 == 0 ? 1.0 : other;
        }));

    Matrix matrix(space, space, Pattern::faces);

    assemble(penalty, space, weights, matrix);
    matrix.finalize();

    PetscReal norm = 1.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    return norm;
}

} // namespace

TEST_CASE("A penalty assembled next to the elements that are not full is its "
          "jumps assembled on the faces where the smaller of two weights is "
          "below one",
          "[ghost_penalty]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const AssemblyError result = assembly_error<1>(elements);

        CAPTURE(result.error, result.num_taken, result.num_left_out);
        REQUIRE(result.num_taken == 3);
        REQUIRE(result.num_left_out == 1);
        REQUIRE(result.norm > 1.0);
        REQUIRE(result.error <= tolerance);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const AssemblyError result = assembly_error<2>(elements);

        CAPTURE(result.error, result.num_taken, result.num_left_out);
        REQUIRE(result.num_taken + result.num_left_out == 22);
        REQUIRE(result.num_left_out > 0);
        REQUIRE(result.norm > 1.0);
        REQUIRE(result.error <= tolerance);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const AssemblyError result = assembly_error<3>(elements);

        CAPTURE(result.error, result.num_taken, result.num_left_out);
        REQUIRE(result.num_taken + result.num_left_out == 59);
        REQUIRE(result.num_left_out > 0);
        REQUIRE(result.norm > 1.0);
        REQUIRE(result.error <= tolerance);
    }

    SECTION("In two directions, on a communicator with the same ranks in the "
            "opposite order")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        // The box of a rank is that of its rank in the communicator of the
        // partition, not in that of the world
        int rank = 0;
        MPI_Comm_rank(MPI_COMM_WORLD, &rank);

        MPI_Comm reversed = MPI_COMM_NULL;
        MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - rank, &reversed);

        AssemblyError result{};

        {
            const CartesianPartition<2> elements(reversed, {5, 3},
                                                 grids_2d.at(size));

            result = assembly_error<2>(elements);
        }

        MPI_Comm_free(&reversed);

        CAPTURE(result.error, result.num_taken, result.num_left_out);
        REQUIRE(result.num_taken + result.num_left_out == 22);
        REQUIRE(result.num_left_out > 0);
        REQUIRE(result.norm > 1.0);
        REQUIRE(result.error <= tolerance);
    }
}

TEST_CASE("Where no element is full a penalty takes every face of the grid, "
          "and adds the jumps along each direction by the mass matrices "
          "along the others",
          "[ghost_penalty]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        // The same weight on every element: zero, a fraction, and the
        // largest number below one
        const double weight = GENERATE(0.0, 0.35, 0x1.fffffffffffffp-1);
        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        CAPTURE(weight);
        REQUIRE(error_on_every_face<1>(elements, weight) <= tolerance);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const double weight = GENERATE(0.0, 0.35, 0x1.fffffffffffffp-1);
        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        CAPTURE(weight);
        REQUIRE(error_on_every_face<2>(elements, weight) <= tolerance);
    }

    SECTION("In three directions, with every element empty")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(error_on_every_face<3>(elements, 0.0) <= tolerance);
    }
}

TEST_CASE("Where every element is full, or more, a penalty adds nothing",
          "[ghost_penalty]")
{
    const int size = num_ranks();

    // One on every element, and one and a weight above it in turn
    const double other = GENERATE(1.0, 1.75);

    CAPTURE(other);

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        REQUIRE(norm_added<1>(elements, other) == 0.0);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(norm_added<2>(elements, other) == 0.0);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(norm_added<3>(elements, other) == 0.0);
    }
}

TEST_CASE("A penalty is refused by a matrix that does not couple the faces, "
          "by weights of another partition, and by a block of other sizes",
          "[ghost_penalty]")
{
    const int size = num_ranks();
    const MPI_Comm comm = MPI_COMM_WORLD;

    // Uniform elements, as many as the ranks and two or three more, cut
    // along direction 0
    const int num_0 = size + 2;
    const int num_1 = size + 3;
    std::vector<double> ends_0(static_cast<std::size_t>(num_0) + 1);
    std::vector<double> ends_1(static_cast<std::size_t>(num_1) + 1);

    for (std::size_t b = 0; b < ends_0.size(); ++b) {
        ends_0[b] = static_cast<double>(b);
    }

    for (std::size_t b = 0; b < ends_1.size(); ++b) {
        ends_1[b] = static_cast<double>(b);
    }

    const std::vector<int> simple_0(static_cast<std::size_t>(num_0) - 1, 1);
    const std::vector<int> simple_1(static_cast<std::size_t>(num_1) - 1, 1);
    const std::array<KnotVector, 2> knots{
        basis_over(2, ends_0, simple_0).knot_vector(),
        basis_over(1, ends_1, simple_1).knot_vector()};
    const std::array<KnotVector, 2> other_knots{
        basis_over(1, ends_0, simple_0).knot_vector(),
        basis_over(1, ends_1, simple_1).knot_vector()};

    const CartesianPartition<2> elements(comm, {num_0, num_1}, {size, 1});
    const CartesianPartition<2> longer(comm, {num_0, num_1 + 1}, {size, 1});
    const CartesianPartition<2> other_cut(comm, {num_0, num_1}, {1, size});

    const FunctionSpace<2> space(knots, elements);
    const FunctionSpace<2> other_space(other_knots, elements);
    const SkeletonGhostPenalty<2> penalty(space, quadrature_of<2>(), kappa);

    // Weights with elements that are not full, so that faces are added
    const ElementWeights<2> weights(
        elements, owned_weights<2>(elements, scattered_weight<2>));
    const ElementWeights<2> of_longer(
        longer, owned_weights<2>(longer, scattered_weight<2>));
    const ElementWeights<2> of_other_cut(
        other_cut, owned_weights<2>(other_cut, scattered_weight<2>));

    Matrix matrix(space, space, Pattern::faces);
    Matrix narrow(space, space);
    Matrix of_other(other_space, other_space, Pattern::faces);
    Matrix other_rows(other_space, space, Pattern::faces);
    Matrix other_columns(space, other_space, Pattern::faces);

    // The pattern, the partitions and the sizes are replicated data, so
    // every rank throws alike, before anything is added
    REQUIRE_THROWS_AS(assemble(penalty, space, weights, narrow),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(penalty, space, of_longer, matrix),
                      std::invalid_argument);

    // The same elements, cut among the ranks along the other direction: on
    // one rank the two partitions are the same
    if (size > 1) {
        REQUIRE_THROWS_AS(assemble(penalty, space, of_other_cut, matrix),
                          std::invalid_argument);
    }

    REQUIRE_THROWS_AS(assemble(penalty, space, weights, of_other),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(penalty, space, weights, other_rows),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(penalty, space, weights, other_columns),
                      std::invalid_argument);

    REQUIRE_NOTHROW(assemble(penalty, space, weights, matrix));

    matrix.finalize();

    PetscReal norm = 0.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 0.0);
}

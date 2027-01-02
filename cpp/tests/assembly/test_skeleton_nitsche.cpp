/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/conditions/flux.hpp>
#include <iguanax/conditions/skeleton_nitsche_condition.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
#include <iguanax/forms/skeleton_bilinear_form.hpp>
#include <iguanax/forms/skeleton_linear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/element_weights.hpp>
#include <iguanax/grid/face.hpp>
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
#include <petscvec.h>

using iguanax::assemble;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::ElementWeights;
using iguanax::Flux;
using iguanax::FluxTerm;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::Matrix;
using iguanax::MatrixBlock;
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonLinearForm;
using iguanax::SkeletonLinearTerm;
using iguanax::SkeletonNitscheCondition;
using iguanax::TensorBSpline;
using iguanax::Vector;
using iguanax::VectorBlock;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-12;

/// @brief Points of the rules, enough for every product of the bases of
///        the tests
constexpr int num_points = 5;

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

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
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
///        discontinuous at one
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

/// @brief Flux of a full tensor: component k has the derivative along every
///        direction l, each with a constant of its own. The last component
///        has one term more than the others, a second derivative along
///        direction 0, so that the faces normal to the last direction have
///        more terms than those normal to the first
template<int d> Flux<d> tensor_flux()
{
    Flux<d> flux;

    // Loop over the components k of the flux
    for (int k = 0; k < d; ++k) {
        // Loop over the directions l of the derivatives
        for (int l = 0; l < d; ++l) {
            FluxTerm<d> term{{}, k == l ? 2.0 + k : 0.3 + 0.2 * k - 0.1 * l};

            term.orders[l] = 1;
            flux[k].push_back(term);
        }
    }

    FluxTerm<d> second{{}, 0.15};

    second.orders[0] = 2;
    flux[d - 1].push_back(second);

    return flux;
}

/// @brief Weight of an element from its index in each direction: zero on
///        some elements, one on others, a fraction and a value above one.
///        Along every direction some neighbours have the same weight, and
///        their face adds nothing
template<int d> double scattered_weight(const std::array<int, d>& element)
{
    constexpr std::array<double, 6> values{1.0, 1.0, 0.0, 1.0, 1.75, 0.35};
    int sum = 0;

    for (int k = 0; k < d; ++k) {
        sum += (2 * k + 1) * element[k];
    }

    return values[static_cast<std::size_t>(sum % 6)];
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

        for (int k = 0; k < d; ++k) {
            const int width = end[k] - begin[k];

            element[k] = begin[k] + rest % width;
            rest /= width;
        }

        owned[static_cast<std::size_t>(e)] = weight(element);
    }

    return owned;
}

/// @brief Values to impose at some points: a smooth function of their
///        coordinates
void imposed_at(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double sum = 0.0;

        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            sum += static_cast<double>(k + 1) * points(k, q);
        }

        values(q, 0) = 0.5 + std::cos(sum);
    }
}

/// @brief Lengths of the element before a face and of the one after it,
///        along the normal of the face, from the coordinate of its points
///        along that normal: a breakpoint of the direction
std::array<double, 2> lengths_at(const std::vector<double>& breakpoints,
                                 double coordinate)
{
    const std::size_t b = static_cast<std::size_t>(
        std::lower_bound(breakpoints.begin(), breakpoints.end(), coordinate)
        - breakpoints.begin());

    return {breakpoints[b] - breakpoints[b - 1],
            breakpoints[b + 1] - breakpoints[b]};
}

/// @brief What a face between two elements of given weights takes of the
///        method: the jump of the weights, the shares of the two sides, and
///        the inverse of the length of the penalty
struct FaceFactors
{
    /// @brief Jump of the weights, that of the element before less that of
    ///        the element after
    double jump;

    /// @brief Share of the element before and of the element after in the
    ///        mean of a quantity
    std::array<double, 2> shares;

    /// @brief Mean of the inverses of the lengths of the two elements
    ///        along the normal
    double inverse_length;
};

/// @brief Factors of the face of some points between two elements of given
///        weights, normal to a direction with given breakpoints
FaceFactors factors_of(double before,
                       double after,
                       const std::vector<double>& breakpoints,
                       double coordinate)
{
    const double share = before / (before + after);
    const std::array<double, 2> lengths = lengths_at(breakpoints, coordinate);

    return {before - after,
            {share, 1.0 - share},
            share / lengths[0] + (1.0 - share) / lengths[1]};
}

/// @brief Differences between a condition assembled on the faces where the
///        scattered weights differ, and the terms of its method assembled
///        through the forms on the faces between two elements, with the
///        coefficients of every face written here: of the matrix and of the
///        vector, relative to their norms, and those norms
template<int d>
std::array<double, 4> assembly_errors(const CartesianPartition<d>& elements,
                                      const Flux<d>& flux,
                                      double theta,
                                      double chi)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const ElementWeights<d> weights(
        elements, owned_weights<d>(elements, scattered_weight<d>));
    const std::span<const double> weight_of = weights.values();

    const SkeletonNitscheCondition<d> condition(space, quadrature, flux, theta,
                                                chi);

    Matrix matrix(space, space, Pattern::faces);
    Matrix expected(space, space, Pattern::faces);
    Vector vector(space.index_map());
    Vector expected_vector(space.index_map());

    assemble(condition, space, weights, matrix);
    assemble(
        condition, space,
        [](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            imposed_at(points, values);
        },
        weights, vector);

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::vector<FluxTerm<d>>& normal_flux = flux[k];
        const std::vector<double> breakpoints = breakpoints_of(knots[k]);
        const int num_active = knots[k].num_active();
        const double beta = chi * num_active * num_active;
        const std::size_t num_flux = normal_flux.size();

        // The consistency term and the adjoint term of each term of the
        // flux, and then the penalty, each for the four pairs of sides.
        // The adjoint term is written out: the flux of the test function
        // by the trial function
        std::vector<SkeletonBilinearTerm<d>> terms;
        std::vector<SkeletonLinearTerm<d>> tests;

        for (const FluxTerm<d>& term : normal_flux) {
            for (const Side test_side : sides) {
                tests.push_back({test_side, term.orders});

                for (const Side trial_side : sides) {
                    terms.push_back({test_side,
                                     {},
                                     trial_side,
                                     term.orders,
                                     -term.constant});
                    terms.push_back({test_side,
                                     term.orders,
                                     trial_side,
                                     {},
                                     -theta * term.constant});
                }
            }
        }

        for (const Side test_side : sides) {
            tests.push_back({test_side, {}});

            for (const Side trial_side : sides) {
                terms.push_back({test_side, {}, trial_side, {}, beta});
            }
        }

        const SkeletonBilinearForm<d> form(space, space, quadrature, k, terms);
        const SkeletonLinearForm<d> linear_form(space, quadrature, k, tests);

        assemble(
            form, space, space,
            [&](std::int32_t before, std::int32_t after,
                const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                if (weight_of[before] == weight_of[after]) {
                    return false;
                }

                const FaceFactors face =
                    factors_of(weight_of[before], weight_of[after], breakpoints,
                               points(k, 0));
                Eigen::Index t = 0;

                // Loop over the terms of the flux, each with the pairs of
                // sides of its consistency term and of its adjoint term
                for (std::size_t j = 0; j < num_flux; ++j) {
                    for (const double test_share : face.shares) {
                        for (const double trial_share : face.shares) {
                            const double coefficient =
                                face.jump * test_share * trial_share;

                            values.col(t++).setConstant(coefficient);
                            values.col(t++).setConstant(coefficient);
                        }
                    }
                }

                for (const double test_share : face.shares) {
                    for (const double trial_share : face.shares) {
                        values.col(t++).setConstant(std::abs(face.jump)
                                                    * face.inverse_length
                                                    * test_share * trial_share);
                    }
                }

                return true;
            },
            expected);

        assemble(
            linear_form, space,
            [&](std::int32_t before, std::int32_t after,
                const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
                if (weight_of[before] == weight_of[after]) {
                    return false;
                }

                const FaceFactors face =
                    factors_of(weight_of[before], weight_of[after], breakpoints,
                               points(k, 0));
                Eigen::MatrixXd imposed(points.cols(), 1);
                Eigen::Index t = 0;

                imposed_at(points, imposed);

                // Loop over the terms of the flux, each with the two sides
                // of the test function
                for (std::size_t j = 0; j < num_flux; ++j) {
                    for (const double share : face.shares) {
                        values.col(t++) = (-theta * face.jump
                                           * normal_flux[j].constant * share)
                                          * imposed.col(0);
                    }
                }

                for (const double share : face.shares) {
                    values.col(t++) = (beta * std::abs(face.jump)
                                       * face.inverse_length * share)
                                      * imposed.col(0);
                }

                return true;
            },
            expected_vector);
    }

    matrix.finalize();
    expected.finalize();
    vector.finalize();
    expected_vector.finalize();

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_error = 0.0;
    check(MatNorm(expected.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(matrix.mat(), -1.0, expected.mat(), SAME_NONZERO_PATTERN));
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &error));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(vector.vec(), -1.0, expected_vector.vec()));
    check(VecNorm(vector.vec(), NORM_2, &vector_error));

    return {error / norm, vector_error / vector_norm, norm, vector_norm};
}

/// @brief Global matrix of a term in one direction over a range of its
///        elements: the integrals over those elements of a derivative of
///        every test function by a derivative of every trial function
Eigen::MatrixXd univariate_matrix(
    const BSpline& basis, int test_order, int trial_order, int begin, int end)
{
    const KnotVector& knots = basis.knot_vector();
    const SeparableBilinearForm<1> form(
        TensorBSpline<1>({basis}), TensorBSpline<1>({basis}), {begin}, {end},
        Quadrature<1>({GaussLegendre(num_points)}),
        {{{test_order}, {trial_order}, 1.0}});

    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(knots.num_functions(), knots.num_functions());
    Eigen::MatrixXd of_element;

    for (int e = begin; e < end; ++e) {
        form.matrix_on({e}, of_element);

        matrix.block(knots.first_active(e), knots.first_active(e),
                     of_element.rows(), of_element.cols()) += of_element;
    }

    return matrix;
}

/// @brief Global matrix of a term at one end of an element of a direction:
///        there, a derivative of every test function by a derivative of
///        every trial function, both taken from that element, outside which
///        a function is zero
Eigen::MatrixXd end_matrix(const BSpline& basis,
                           int element,
                           Side side,
                           int test_order,
                           int trial_order)
{
    const KnotVector& knots = basis.knot_vector();
    const std::size_t span =
        static_cast<std::size_t>(knots.element_span(element));
    const double end = knots.knots()[side == Side::lower ? span : span + 1];

    std::vector<Eigen::MatrixXd> derivatives(
        static_cast<std::size_t>(std::max(test_order, trial_order)) + 1);

    basis.derivatives_on(element, {&end, 1}, derivatives);

    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(knots.num_functions(), knots.num_functions());

    matrix.block(knots.first_active(element), knots.first_active(element),
                 knots.num_active(), knots.num_active()) =
        derivatives[static_cast<std::size_t>(test_order)]
        * derivatives[static_cast<std::size_t>(trial_order)].transpose();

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

/// @brief Largest difference, over the rows of every rank, between a matrix
///        and the sum of some Kronecker products of one global matrix per
///        direction, relative to the largest entry when it exceeds one.
///        Every nonzero that the matrix holds is compared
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
    double scale = 1.0;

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

            for (const std::array<Eigen::MatrixXd, d>& of_term : factors) {
                double product = 1.0;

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

/// @brief What a condition adds where every element has the same weight:
///        the norms of its matrix and of its vector, and whether a rank
///        evaluated its data, as one or zero
template<int d>
std::array<double, 3> added_with_equal_weights(
    const CartesianPartition<d>& elements, double weight)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const SkeletonNitscheCondition<d> condition(space, quadrature_of<d>(),
                                                tensor_flux<d>(), 1.0, 2.0);
    const ElementWeights<d> weights(
        elements, std::vector<double>(
                      static_cast<std::size_t>(elements.num_owned()), weight));

    Matrix matrix(space, space, Pattern::faces);
    Vector vector(space.index_map());
    bool evaluated = false;

    assemble(condition, space, weights, matrix);
    assemble(
        condition, space,
        [&evaluated](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
            evaluated = true;
            values.setOnes();
        },
        weights, vector);
    matrix.finalize();
    vector.finalize();

    PetscReal norm = 1.0;
    PetscReal vector_norm = 1.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));
    check(VecNorm(vector.vec(), NORM_2, &vector_norm));

    return {norm, vector_norm, on_every_rank(!evaluated) ? 0.0 : 1.0};
}

/// @brief Closest points of the tests to some points: each moved along every
///        direction by a smooth function of its coordinates, to either side
void moved_from(const Eigen::MatrixXd& points, Eigen::MatrixXd& closest)
{
    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double sum = 0.0;

        // Loop over the directions k, for a sum of the coordinates
        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            sum += static_cast<double>(k + 1) * points(k, q);
        }

        // Loop over the directions k, each moved on its own
        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            closest(k, q) =
                points(k, q)
                + 0.4
                      * std::sin(2.0 * sum + 0.7 * static_cast<double>(k)
                                 + 0.3);
        }
    }
}

/// @brief What the assemblies of a condition with its values at the closest
///        points give against its faces added here one by one, each with
///        the closest points of its own points and the data there: the
///        differences of the matrix and of the vector, relative to their
///        norms, those norms, and whether on every rank the closest points
///        were asked once per face where the weights differ for the matrix,
///        and they and the data once for the vector, as one or zero
template<int d>
std::array<double, 5> shifted_assembly_errors(
    const CartesianPartition<d>& elements,
    const Flux<d>& flux,
    double theta,
    double chi)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const ElementWeights<d> weights(
        elements, owned_weights<d>(elements, scattered_weight<d>));
    const std::span<const double> weight_of = weights.values();

    const SkeletonNitscheCondition<d> condition(space, quadrature, flux, theta,
                                                chi);

    Matrix matrix(space, space, Pattern::faces);
    Matrix expected(space, space, Pattern::faces);
    Vector vector(space.index_map());
    Vector expected_vector(space.index_map());

    // Calls of the closest points for the matrix, of them for the vector
    // and of the data
    std::array<int, 3> num_calls{0, 0, 0};

    assemble(
        condition, space,
        [&num_calls](const Eigen::MatrixXd& points, Eigen::MatrixXd& closest) {
            ++num_calls[0];
            moved_from(points, closest);
        },
        weights, matrix);
    assemble(
        condition, space,
        [&num_calls](const Eigen::MatrixXd& points, Eigen::MatrixXd& closest) {
            ++num_calls[1];
            moved_from(points, closest);
        },
        [&num_calls](const Eigen::MatrixXd& points, Eigen::MatrixXd& values) {
            ++num_calls[2];
            imposed_at(points, values);
        },
        weights, vector);

    MatrixBlock block = expected;
    VectorBlock vector_block = expected_vector;

    typename SkeletonNitscheCondition<d>::Workspace workspace;
    Eigen::MatrixXd points;
    Eigen::MatrixXd closest;
    Eigen::MatrixXd values;
    Eigen::MatrixXd face_matrix;
    Eigen::VectorXd face_vector;
    std::vector<std::int32_t> dofs;

    const auto [begin, end] = elements.owned_box();
    int num_faces = 0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const typename CartesianPartition<d>::Box box =
            elements.owned_box_before(k);
        int count = 1;

        // Loop over the directions l, for the number of faces of the rank
        for (int l = 0; l < d; ++l) {
            count *= box.end[l] - box.begin[l];
        }

        // Loop over the faces n of the rank normal to direction k
        for (int n = 0; n < count; ++n) {
            // The element before the face, and its number among those of
            // the rank, which are numbered as their box with direction 0
            // fastest
            std::array<int, d> element;
            std::int32_t e = 0;
            std::int32_t stride = 1;
            int rest = n;

            // Loop over the directions l, direction 0 fastest
            for (int l = 0; l < d; ++l) {
                const int width = box.end[l] - box.begin[l];

                element[l] = box.begin[l] + rest % width;
                rest /= width;
                e += stride * (element[l] - begin[l]);
                stride *= end[l] - begin[l];
            }

            const double before = weight_of[static_cast<std::size_t>(e)];
            const double after =
                weight_of[static_cast<std::size_t>(elements.after(e, k))];

            if (before == after) {
                continue;
            }

            ++num_faces;

            condition.points_on(k, element, points);
            closest.resize(points.rows(), points.cols());
            moved_from(points, closest);
            values.resize(points.cols(), 1);
            imposed_at(closest, values);

            condition.matrix_on(k, element, before, after, closest, workspace,
                                face_matrix);
            condition.vector_on(k, element, before, after, closest, values,
                                workspace, face_vector);
            space.dofs_across(e, k, dofs);
            block.add(dofs, dofs, face_matrix);
            vector_block.add(dofs, face_vector);
        }
    }

    matrix.finalize();
    vector.finalize();
    expected.finalize();
    expected_vector.finalize();

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_error = 0.0;
    check(MatNorm(expected.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(matrix.mat(), -1.0, expected.mat(), SAME_NONZERO_PATTERN));
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &error));
    check(VecNorm(expected_vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(vector.vec(), -1.0, expected_vector.vec()));
    check(VecNorm(vector.vec(), NORM_2, &vector_error));

    const bool asked_once =
        on_every_rank(num_calls[0] == num_faces && num_calls[1] == num_faces
                      && num_calls[2] == num_faces);

    return {error / norm, vector_error / vector_norm, norm, vector_norm,
            asked_once ? 1.0 : 0.0};
}

/// @brief What a condition with its values at the closest points adds where
///        every element has the same weight: the norms of its matrix and of
///        its vector, and whether a rank asked for closest points or for
///        data, as one or zero
template<int d>
std::array<double, 3> shifted_added_with_equal_weights(
    const CartesianPartition<d>& elements, double weight)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const SkeletonNitscheCondition<d> condition(space, quadrature_of<d>(),
                                                tensor_flux<d>(), 1.0, 2.0);
    const ElementWeights<d> weights(
        elements, std::vector<double>(
                      static_cast<std::size_t>(elements.num_owned()), weight));

    Matrix matrix(space, space, Pattern::faces);
    Vector vector(space.index_map());
    bool asked = false;

    const auto closest = [&asked](const Eigen::MatrixXd& points,
                                  Eigen::MatrixXd& moved) {
        asked = true;
        moved = points;
    };

    assemble(condition, space, closest, weights, matrix);
    assemble(
        condition, space, closest,
        [&asked](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
            asked = true;
            values.setOnes();
        },
        weights, vector);
    matrix.finalize();
    vector.finalize();

    PetscReal norm = 1.0;
    PetscReal vector_norm = 1.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));
    check(VecNorm(vector.vec(), NORM_2, &vector_norm));

    return {norm, vector_norm, on_every_rank(!asked) ? 0.0 : 1.0};
}

} // namespace

TEST_CASE("A condition assembled on the faces where the weights of two "
          "elements differ is the terms of its method assembled on those "
          "faces, with the weights of both elements of each",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    // The symmetric method, the skew-symmetric one without a penalty, and
    // one between the incomplete and the symmetric
    const std::array<std::array<double, 2>, 3> methods{
        {{1.0, 3.0}, {-1.0, 0.0}, {0.5, 2.0}}};

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 4> errors = assembly_errors<1>(
                elements, tensor_flux<1>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 4> errors = assembly_errors<2>(
                elements, tensor_flux<2>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 4> errors = assembly_errors<3>(
                elements, tensor_flux<3>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
        }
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

        std::array<double, 4> errors{};

        {
            const CartesianPartition<2> elements(reversed, {5, 3},
                                                 grids_2d.at(size));

            errors = assembly_errors<2>(elements, tensor_flux<2>(), 1.0, 3.0);
        }

        MPI_Comm_free(&reversed);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(errors[2] > 1.0);
        REQUIRE(errors[3] > 0.1);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
    }
}

TEST_CASE("With weights of one in a box of elements and zero elsewhere, the "
          "condition between two elements is the fitted method on the faces "
          "of that box",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<BSpline, 3> bases = test_bases();
    const std::array<KnotVector, 2> knots = knots_of<2>(bases);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> space(knots, elements);

    // The box of the elements 1 to 3 of direction 0 and the element 1 of
    // direction 1, which some grids of ranks cut
    const std::array<int, 2> box_begin{1, 1};
    const std::array<int, 2> box_end{4, 2};

    const ElementWeights<2> weights(
        elements,
        owned_weights<2>(elements, [&](const std::array<int, 2>& element) {
            const bool inside =
                box_begin[0] <= element[0] && element[0] < box_end[0]
                && box_begin[1] <= element[1] && element[1] < box_end[1];

            return inside ? 1.0 : 0.0;
        }));

    const Flux<2> flux = tensor_flux<2>();
    const double theta = 0.5;
    const double chi = 2.0;
    const SkeletonNitscheCondition<2> condition(space, quadrature, flux, theta,
                                                chi);

    Matrix matrix(space, space, Pattern::faces);

    assemble(condition, space, weights, matrix);
    matrix.finalize();

    // The terms of the fitted method on the faces of the box: minus the
    // flux of the trial function along the outward normal by the test
    // function, theta times its transpose, and the penalty over the length
    // of the element of the box along the normal. Each is the product of
    // the matrix of an end of that element along the normal and of the
    // matrix of the elements of the box along the face
    std::vector<std::array<Eigen::MatrixXd, 2>> factors;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 2; ++k) {
        const int l = 1 - k;
        const std::size_t normal = static_cast<std::size_t>(k);
        const std::size_t along = static_cast<std::size_t>(l);
        const int num_active = knots[normal].num_active();
        const std::vector<double> breakpoints = breakpoints_of(knots[normal]);

        // Loop over the two faces of the box normal to k: its lower one,
        // at the start of its first elements, and its upper one, at the end
        // of its last elements
        for (const Side side : sides) {
            const int element =
                side == Side::lower ? box_begin[normal] : box_end[normal] - 1;
            const double sign = side == Side::lower ? -1.0 : 1.0;
            const double length =
                breakpoints[static_cast<std::size_t>(element) + 1]
                - breakpoints[static_cast<std::size_t>(element)];

            // Loop over the terms of the flux along the normal
            for (const FluxTerm<2>& term : flux[normal]) {
                std::array<Eigen::MatrixXd, 2> consistency;

                consistency[normal] = -sign * term.constant
                                      * end_matrix(bases[normal], element, side,
                                                   0, term.orders[normal]);
                consistency[along] =
                    univariate_matrix(bases[along], 0, term.orders[along],
                                      box_begin[along], box_end[along]);

                std::array<Eigen::MatrixXd, 2> adjoint;

                adjoint[normal] = theta * consistency[normal].transpose();
                adjoint[along] = consistency[along].transpose();

                factors.push_back(consistency);
                factors.push_back(adjoint);
            }

            std::array<Eigen::MatrixXd, 2> penalty;

            penalty[normal] = chi * num_active * num_active / length
                              * end_matrix(bases[normal], element, side, 0, 0);
            penalty[along] = univariate_matrix(
                bases[along], 0, 0, box_begin[along], box_end[along]);
            factors.push_back(penalty);
        }
    }

    PetscReal norm = 0.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 1.0);
    REQUIRE(matrix_error<2>(matrix, knots, elements, factors) <= tolerance);
}

TEST_CASE("Where the weights of the elements are all equal, a condition "
          "between two elements adds nothing, and its data are not "
          "evaluated",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    // The same weight on every element: one, zero, and a fraction
    const double weight = GENERATE(1.0, 0.0, 0.35);

    CAPTURE(weight);

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const std::array<double, 3> added =
            added_with_equal_weights<1>(elements, weight);

        REQUIRE(added[0] == 0.0);
        REQUIRE(added[1] == 0.0);
        REQUIRE(added[2] == 0.0);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const std::array<double, 3> added =
            added_with_equal_weights<2>(elements, weight);

        REQUIRE(added[0] == 0.0);
        REQUIRE(added[1] == 0.0);
        REQUIRE(added[2] == 0.0);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const std::array<double, 3> added =
            added_with_equal_weights<3>(elements, weight);

        REQUIRE(added[0] == 0.0);
        REQUIRE(added[1] == 0.0);
        REQUIRE(added[2] == 0.0);
    }
}

TEST_CASE("With every weight multiplied by a small power of two, a condition "
          "between two elements gives its matrix and its vector multiplied "
          "by it, to the last bit",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 2> knots = knots_of<2>(test_bases());
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> space(knots, elements);
    const SkeletonNitscheCondition<2> condition(space, quadrature_of<2>(),
                                                tensor_flux<2>(), 0.5, 2.0);

    // Weights whose differences are far below one, but not zero: no face
    // where they differ is left out. A power of two multiplies every number
    // without rounding, and the shares of the two sides stay the same
    const double scale = 0x1p-40;
    const std::vector<double> owned =
        owned_weights<2>(elements, scattered_weight<2>);
    std::vector<double> scaled = owned;

    for (double& weight : scaled) {
        weight *= scale;
    }

    const ElementWeights<2> weights(elements, owned);
    const ElementWeights<2> small_weights(elements, scaled);
    const auto imposed = [](const Eigen::MatrixXd& points,
                            Eigen::MatrixXd& values) {
        imposed_at(points, values);
    };

    Matrix matrix(space, space, Pattern::faces);
    Matrix small_matrix(space, space, Pattern::faces);
    Vector vector(space.index_map());
    Vector small_vector(space.index_map());

    assemble(condition, space, weights, matrix);
    assemble(condition, space, small_weights, small_matrix);
    assemble(condition, space, imposed, weights, vector);
    assemble(condition, space, imposed, small_weights, small_vector);
    matrix.finalize();
    small_matrix.finalize();
    vector.finalize();
    small_vector.finalize();

    PetscReal norm = 0.0;
    PetscReal difference = 1.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_difference = 1.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(small_matrix.mat(), -scale, matrix.mat(),
                  SAME_NONZERO_PATTERN));
    check(MatNorm(small_matrix.mat(), NORM_FROBENIUS, &difference));
    check(VecNorm(vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(small_vector.vec(), -scale, vector.vec()));
    check(VecNorm(small_vector.vec(), NORM_2, &vector_difference));

    REQUIRE(norm > 1.0);
    REQUIRE(vector_norm > 0.1);
    REQUIRE(difference == 0.0);
    REQUIRE(vector_difference == 0.0);
}

TEST_CASE("A condition assembled with its values at the closest points is "
          "its faces where the weights differ, each with the closest points "
          "of its own points and the data at them",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    // The skew-symmetric method without a penalty, the symmetric one, and
    // one between the incomplete and the symmetric
    const std::array<std::array<double, 2>, 3> methods{
        {{-1.0, 0.0}, {1.0, 3.0}, {0.5, 2.0}}};

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 5> errors = shifted_assembly_errors<1>(
                elements, tensor_flux<1>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
            REQUIRE(errors[4] == 1.0);
        }
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 5> errors = shifted_assembly_errors<2>(
                elements, tensor_flux<2>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
            REQUIRE(errors[4] == 1.0);
        }
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        for (const std::array<double, 2>& method : methods) {
            const std::array<double, 5> errors = shifted_assembly_errors<3>(
                elements, tensor_flux<3>(), method[0], method[1]);

            CAPTURE(method[0], method[1], errors[0], errors[1]);
            REQUIRE(errors[2] > 1.0);
            REQUIRE(errors[3] > 0.1);
            REQUIRE(errors[0] <= tolerance);
            REQUIRE(errors[1] <= tolerance);
            REQUIRE(errors[4] == 1.0);
        }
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

        std::array<double, 5> errors{};

        {
            const CartesianPartition<2> elements(reversed, {5, 3},
                                                 grids_2d.at(size));

            errors = shifted_assembly_errors<2>(elements, tensor_flux<2>(),
                                                -1.0, 0.0);
        }

        MPI_Comm_free(&reversed);

        CAPTURE(errors[0], errors[1]);
        REQUIRE(errors[2] > 1.0);
        REQUIRE(errors[3] > 0.1);
        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] <= tolerance);
        REQUIRE(errors[4] == 1.0);
    }
}

TEST_CASE("With the closest points at the points of the faces, a condition "
          "assembled with them is the one with its values at those points",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    if (!grids_3d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 3> knots = knots_of<3>(test_bases());
    const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                         grids_3d.at(size));
    const FunctionSpace<3> space(knots, elements);
    const SkeletonNitscheCondition<3> condition(space, quadrature_of<3>(),
                                                tensor_flux<3>(), 0.5, 2.0);
    const ElementWeights<3> weights(
        elements, owned_weights<3>(elements, scattered_weight<3>));

    const auto same = [](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& closest) { closest = points; };
    const auto imposed = [](const Eigen::MatrixXd& points,
                            Eigen::MatrixXd& values) {
        imposed_at(points, values);
    };

    Matrix matrix(space, space, Pattern::faces);
    Matrix shifted(space, space, Pattern::faces);
    Vector vector(space.index_map());
    Vector shifted_vector(space.index_map());

    assemble(condition, space, weights, matrix);
    assemble(condition, space, same, weights, shifted);
    assemble(condition, space, imposed, weights, vector);
    assemble(condition, space, same, imposed, weights, shifted_vector);
    matrix.finalize();
    shifted.finalize();
    vector.finalize();
    shifted_vector.finalize();

    PetscReal norm = 0.0;
    PetscReal difference = 1.0;
    PetscReal vector_norm = 0.0;
    PetscReal vector_difference = 1.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(shifted.mat(), -1.0, matrix.mat(), SAME_NONZERO_PATTERN));
    check(MatNorm(shifted.mat(), NORM_FROBENIUS, &difference));
    check(VecNorm(vector.vec(), NORM_2, &vector_norm));
    check(VecAXPY(shifted_vector.vec(), -1.0, vector.vec()));
    check(VecNorm(shifted_vector.vec(), NORM_2, &vector_difference));

    REQUIRE(norm > 1.0);
    REQUIRE(vector_norm > 0.1);
    REQUIRE(difference <= tolerance * norm);
    REQUIRE(vector_difference <= tolerance * vector_norm);
}

TEST_CASE("Where the weights of the elements are all equal, a condition with "
          "its values at the closest points adds nothing, and neither the "
          "closest points nor the data are asked",
          "[skeleton_nitsche]")
{
    const int size = num_ranks();

    // The same weight on every element: one, zero, and a fraction
    const double weight = GENERATE(1.0, 0.0, 0.35);

    CAPTURE(weight);

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const std::array<double, 3> added =
            shifted_added_with_equal_weights<1>(elements, weight);

        REQUIRE(added[0] == 0.0);
        REQUIRE(added[1] == 0.0);
        REQUIRE(added[2] == 0.0);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const std::array<double, 3> added =
            shifted_added_with_equal_weights<3>(elements, weight);

        REQUIRE(added[0] == 0.0);
        REQUIRE(added[1] == 0.0);
        REQUIRE(added[2] == 0.0);
    }
}

TEST_CASE("A condition between two elements is refused by a matrix that "
          "does not couple the faces, by weights of another partition, and "
          "by a block or a vector of other sizes",
          "[skeleton_nitsche]")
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

    const FunctionSpace<2> space(knots, elements);
    const FunctionSpace<2> other_space(other_knots, elements);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const SkeletonNitscheCondition<2> condition(space, quadrature,
                                                tensor_flux<2>(), 1.0, 2.0);
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    // Weights that differ between neighbours, so that faces are added
    const auto weights_on = [](const CartesianPartition<2>& partition) {
        return ElementWeights<2>(
            partition, owned_weights<2>(partition, scattered_weight<2>));
    };

    const ElementWeights<2> weights = weights_on(elements);
    const ElementWeights<2> of_longer = weights_on(longer);

    Matrix matrix(space, space, Pattern::faces);
    Matrix narrow(space, space);
    Matrix of_other(other_space, other_space, Pattern::faces);
    Matrix other_rows(other_space, space, Pattern::faces);
    Matrix other_columns(space, other_space, Pattern::faces);
    Vector vector(space.index_map());
    Vector of_other_vector(other_space.index_map());

    // The pattern, the partitions and the sizes are replicated data, so
    // every rank throws alike, before anything is added
    REQUIRE_THROWS_AS(assemble(condition, space, weights, narrow),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, of_longer, matrix),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, one, of_longer, vector),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, weights, of_other),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, weights, other_rows),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, weights, other_columns),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, one, weights, of_other_vector),
                      std::invalid_argument);

    // The same with the values at the closest points
    const auto same = [](const Eigen::MatrixXd& points,
                         Eigen::MatrixXd& closest) { closest = points; };

    REQUIRE_THROWS_AS(assemble(condition, space, same, weights, narrow),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, same, of_longer, matrix),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, same, one, of_longer, vector),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, same, weights, of_other),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, same, weights, other_rows),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(condition, space, same, weights, other_columns),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(
        assemble(condition, space, same, one, weights, of_other_vector),
        std::invalid_argument);

    REQUIRE_NOTHROW(assemble(condition, space, weights, matrix));
    REQUIRE_NOTHROW(assemble(condition, space, one, weights, vector));
    REQUIRE_NOTHROW(assemble(condition, space, same, weights, matrix));
    REQUIRE_NOTHROW(assemble(condition, space, same, one, weights, vector));

    matrix.finalize();
    vector.finalize();

    PetscReal norm = 0.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 0.0);
}

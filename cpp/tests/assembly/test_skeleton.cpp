/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/dofs/pattern.hpp>
#include <iguanax/forms/bilinear_form.hpp>
#include <iguanax/forms/bilinear_term.hpp>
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
#include <iguanax/spaces/mixed_function_space.hpp>
#include <iguanax/tensor/global_index.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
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
using iguanax::BilinearForm;
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::ElementWeights;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::Matrix;
using iguanax::MixedFunctionSpace;
using iguanax::Pattern;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonLinearForm;
using iguanax::SkeletonLinearTerm;
using iguanax::TensorBSpline;
using iguanax::Vector;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-12;

/// @brief Points of the rules, enough for every product of the bases of
///        the tests
constexpr int num_points = 5;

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

/// @brief Test bases of degrees 2, 3 and 2 on 5, 3 and 2 elements of
///        unequal lengths. The knots of the first are double, simple,
///        triple and simple, so that it is continuous at some, smooth at
///        others and discontinuous at one. The other two are discontinuous
///        or only continuous at a knot as well
std::array<BSpline, 3> test_bases()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0, 3.5}, {2, 1, 3, 1}),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0}, {1, 4}),
            basis_over(2, {0.0, 0.5, 1.5}, {2})};
}

/// @brief Trial bases on the same elements, of degrees 3, 2 and 3, with
///        other multiplicities
std::array<BSpline, 3> trial_bases()
{
    return {basis_over(3, {0.0, 0.5, 1.5, 2.0, 3.0, 3.5}, {1, 4, 2, 3}),
            basis_over(2, {-1.0, 0.0, 0.25, 2.0}, {3, 1}),
            basis_over(3, {0.0, 0.5, 1.5}, {1})};
}

/// @brief Bases of degree 0 on the same elements: one function on each
std::array<BSpline, 3> constant_bases()
{
    return {basis_over(0, {0.0, 0.5, 1.5, 2.0, 3.0, 3.5}, {1, 1, 1, 1}),
            basis_over(0, {-1.0, 0.0, 0.25, 2.0}, {1, 1}),
            basis_over(0, {0.0, 0.5, 1.5}, {1})};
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

/// @brief Global matrix of a term in one direction over a range of its
///        elements: the integrals over those elements of a derivative of
///        every test function by a derivative of every trial function
Eigen::MatrixXd univariate_matrix(const BSpline& test,
                                  const BSpline& trial,
                                  int test_order,
                                  int trial_order,
                                  int begin,
                                  int end)
{
    const KnotVector& test_knots = test.knot_vector();
    const KnotVector& trial_knots = trial.knot_vector();

    const SeparableBilinearForm<1> form(
        TensorBSpline<1>({test}), TensorBSpline<1>({trial}), {begin}, {end},
        Quadrature<1>({GaussLegendre(num_points)}),
        {{{test_order}, {trial_order}, 1.0}});

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(test_knots.num_functions(),
                                                   trial_knots.num_functions());
    Eigen::MatrixXd workspace;
    Eigen::MatrixXd of_element;

    for (int e = begin; e < end; ++e) {
        form.matrix_on({e}, workspace, of_element);

        matrix.block(test_knots.first_active(e), trial_knots.first_active(e),
                     of_element.rows(), of_element.cols()) += of_element;
    }

    return matrix;
}

/// @brief Global matrix of a term in the direction normal to its faces,
///        over the faces after a range of elements: at the knot after each
///        of them, a derivative of every test function by a derivative of
///        every trial function, each taken from the element of its side of
///        the face, where a function that is not active is zero
Eigen::MatrixXd breakpoint_matrix(const BSpline& test,
                                  Side test_side,
                                  int test_order,
                                  const BSpline& trial,
                                  Side trial_side,
                                  int trial_order,
                                  int begin,
                                  int end)
{
    const KnotVector& test_knots = test.knot_vector();
    const KnotVector& trial_knots = trial.knot_vector();

    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(test_knots.num_functions(),
                                                   trial_knots.num_functions());
    std::vector<Eigen::MatrixXd> test_derivatives(test_order + 1);
    std::vector<Eigen::MatrixXd> trial_derivatives(trial_order + 1);

    // Loop over the faces, each after an element e
    for (int e = begin; e < end; ++e) {
        const double knot = test_knots.knots()[test_knots.element_span(e) + 1];
        const int test_element = test_side == Side::lower ? e : e + 1;
        const int trial_element = trial_side == Side::lower ? e : e + 1;

        test.derivatives_on(test_element, {&knot, 1}, test_derivatives);
        trial.derivatives_on(trial_element, {&knot, 1}, trial_derivatives);

        matrix.block(test_knots.first_active(test_element),
                     trial_knots.first_active(trial_element),
                     test_knots.num_active(), trial_knots.num_active()) +=
            test_derivatives[test_order]
            * trial_derivatives[trial_order].transpose();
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
                    const std::array<KnotVector, d>& test_knots,
                    const std::array<KnotVector, d>& trial_knots,
                    const CartesianPartition<d>& elements,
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

/// @brief Terms on the faces normal to direction k that take the two
///        functions from every pair of sides, with derivatives across the
///        face and along it, each with a constant of its own
template<int d> std::vector<SkeletonBilinearTerm<d>> terms_on(int k)
{
    std::vector<SkeletonBilinearTerm<d>> terms(
        4, SkeletonBilinearTerm<d>{Side::lower, {}, Side::lower, {}, 0.0});

    // A direction along the face, or in one direction the normal again
    const int l = (k + 1) % d;

    terms[0].trial_side = Side::upper;
    terms[0].trial_orders[k] = 1;
    terms[0].constant = -2.5;

    terms[1].test_side = Side::upper;
    terms[1].test_orders[l] += 1;
    terms[1].constant = 0.75;

    terms[2].test_side = Side::upper;
    terms[2].test_orders[k] = 1;
    terms[2].trial_side = Side::upper;
    terms[2].trial_orders[l] += 1;
    terms[2].constant = -1.5;

    terms[3].test_orders[k] = 2;
    terms[3].trial_orders[k] = 1;
    terms[3].constant = 2.0;

    return terms;
}

/// @brief Factors of the Kronecker products of some terms on the faces
///        normal to direction k after the elements of a box: in direction
///        k the matrix of the breakpoints of those faces, with the constant
///        of the term, and in the others the global matrix of the elements
///        of the box. They are appended to a list
template<int d>
void append_factors(const std::array<BSpline, 3>& test,
                    const std::array<BSpline, 3>& trial,
                    int k,
                    const std::vector<SkeletonBilinearTerm<d>>& terms,
                    const std::array<int, d>& begin,
                    const std::array<int, d>& end,
                    std::vector<std::array<Eigen::MatrixXd, d>>& factors)
{
    for (const SkeletonBilinearTerm<d>& term : terms) {
        std::array<Eigen::MatrixXd, d> of_term;

        for (int l = 0; l < d; ++l) {
            if (l == k) {
                of_term[l] = term.constant
                             * breakpoint_matrix(
                                 test[l], term.test_side, term.test_orders[l],
                                 trial[l], term.trial_side,
                                 term.trial_orders[l], begin[l], end[l]);
            }
            else {
                of_term[l] =
                    univariate_matrix(test[l], trial[l], term.test_orders[l],
                                      term.trial_orders[l], begin[l], end[l]);
            }
        }

        factors.push_back(of_term);
    }
}

/// @brief Largest difference between a form of some terms assembled over
///        the faces normal to every direction, with coefficients of one,
///        and the Kronecker products of its global matrices, relative to
///        the largest entry
template<int d>
double assembly_error(const CartesianPartition<d>& elements,
                      const std::array<BSpline, 3>& test,
                      const std::array<BSpline, 3>& trial)
{
    const std::array<KnotVector, d> test_knots = knots_of<d>(test);
    const std::array<KnotVector, d> trial_knots = knots_of<d>(trial);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const FunctionSpace<d> test_space(test_knots, elements);
    const FunctionSpace<d> trial_space(trial_knots, elements);

    Matrix matrix(test_space, trial_space, Pattern::faces);

    // A coefficient of one on every face
    const auto one = [](std::int32_t, std::int32_t, const Eigen::MatrixXd&,
                        Eigen::MatrixXd& values) {
        values.setOnes();

        return true;
    };

    std::vector<std::array<Eigen::MatrixXd, d>> factors;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const std::vector<SkeletonBilinearTerm<d>> terms = terms_on<d>(k);
        const SkeletonBilinearForm<d> form(test_space, trial_space, quadrature,
                                           k, terms);

        assemble(form, test_space, trial_space, one, matrix);

        // Every element that has one after it along k
        std::array<int, d> begin{};
        std::array<int, d> end;

        for (int l = 0; l < d; ++l) {
            end[l] = elements.num_elements(l) - (l == k ? 1 : 0);
        }

        append_factors<d>(test, trial, k, terms, begin, end, factors);
    }

    matrix.finalize();

    return matrix_error<d>(matrix, test_knots, trial_knots, elements, factors);
}

/// @brief Index in each direction of every element that the calling rank
///        lists: its own with direction 0 fastest and then, for each
///        direction in order where the grid goes on after its box, those
///        just after the box along it, with the lowest of the other
///        directions fastest
template<int d>
std::vector<std::array<int, d>> listed_elements(
    const CartesianPartition<d>& elements)
{
    using Box = typename CartesianPartition<d>::Box;

    const auto [begin, end] = elements.owned_box();
    std::vector<Box> boxes{{begin, end}};

    for (int k = 0; k < d; ++k) {
        if (end[k] < elements.num_elements(k)) {
            Box layer{begin, end};

            layer.begin[k] = end[k];
            layer.end[k] = end[k] + 1;
            boxes.push_back(layer);
        }
    }

    std::vector<std::array<int, d>> listed;

    // Loop over the boxes
    for (const Box& box : boxes) {
        int num_in_box = 1;

        for (int k = 0; k < d; ++k) {
            num_in_box *= box.end[k] - box.begin[k];
        }

        // Loop over the elements n of the box, with direction 0 fastest
        for (int n = 0; n < num_in_box; ++n) {
            std::array<int, d> element;
            int rest = n;

            for (int k = 0; k < d; ++k) {
                const int width = box.end[k] - box.begin[k];

                element[k] = box.begin[k] + rest % width;
                rest /= width;
            }

            listed.push_back(element);
        }
    }

    return listed;
}

/// @brief A linear form and the bilinear form of the same test functions
///        by trial functions that add up to one, assembled over the faces
///        normal to every direction with the same sources. The faces after
///        the elements whose indices add up to a multiple of three are left
///        out, with values that must not be added. It gives the difference
///        between the vector and the matrix by a vector of ones, relative
///        to the vector, and whether every call of the source and of the
///        coefficient was given the two elements of a face of the rank, by
///        their numbers in its list, and the points of that face
template<int d>
std::array<double, 2> vector_errors(const CartesianPartition<d>& elements)
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<KnotVector, d> test_knots = knots_of<d>(test);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const FunctionSpace<d> test_space(test_knots, elements);
    const FunctionSpace<d> trial_space(knots_of<d>(trial), elements);

    const std::vector<std::array<int, d>> listed = listed_elements<d>(elements);
    const std::int32_t num_listed = static_cast<std::int32_t>(listed.size());
    const std::int32_t num_owned = elements.num_owned();

    // Direction of the form being assembled, and whether the elements and
    // the points given so far were those of a face
    int direction = 0;
    bool faces_right = true;

    const auto source = [&](std::int32_t before, std::int32_t after,
                            const Eigen::MatrixXd& points,
                            Eigen::MatrixXd& values) {
        const int k = direction;

        // The element before is one of the rank, the element after is the
        // next one along the direction, and the points lie on the knot
        // between them and inside the element along the other directions
        bool right = 0 <= before && before < num_owned && 0 <= after
                     && after < num_listed;

        if (right) {
            std::array<int, d> expected = listed[before];
            ++expected[k];
            right = listed[after] == expected;

            // Loop over the points q, and over their coordinates l
            for (Eigen::Index q = 0; right && q < points.cols(); ++q) {
                for (int l = 0; l < d; ++l) {
                    const KnotVector& knots = test_knots[l];
                    const int span = knots.element_span(listed[before][l]);
                    const double start = knots.knots()[span];
                    const double end = knots.knots()[span + 1];

                    right = right
                            && (l == k ? points(l, q) == end
                                       : start < points(l, q)
                                             && points(l, q) < end);
                }
            }
        }

        faces_right = faces_right && right;

        if (!right) {
            return false;
        }

        int sum = 0;

        for (int l = 0; l < d; ++l) {
            sum += listed[before][l];
        }

        if (sum % 3 == 0) {
            values.setOnes();

            return false;
        }

        // Loop over the terms t, and over the points q
        for (Eigen::Index t = 0; t < values.cols(); ++t) {
            for (Eigen::Index q = 0; q < points.cols(); ++q) {
                double phase = 0.3 + static_cast<double>(t);

                for (int l = 0; l < d; ++l) {
                    phase += static_cast<double>(l + 1) * points(l, q);
                }

                values(q, t) = 1.5 + std::cos(phase);
            }
        }

        return true;
    };

    Matrix matrix(test_space, trial_space, Pattern::faces);
    Vector vector(test_space.index_map());

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const int l = (k + 1) % d;

        // Test functions from both sides, with derivatives across the face
        // and along it, or in one direction a second one across it
        std::vector<SkeletonLinearTerm<d>> terms(
            3, SkeletonLinearTerm<d>{Side::lower, {}});
        terms[1].test_side = Side::upper;
        terms[1].test_orders[k] = 1;
        terms[2].test_side = Side::upper;
        terms[2].test_orders[l] += 1;

        // The same test functions by the values of the trial functions
        // from one side, which add up to one at every point
        std::vector<SkeletonBilinearTerm<d>> bilinear_terms;

        for (std::size_t t = 0; t < terms.size(); ++t) {
            bilinear_terms.push_back({terms[t].test_side,
                                      terms[t].test_orders,
                                      t == 1 ? Side::lower : Side::upper,
                                      {},
                                      1.0});
        }

        const SkeletonLinearForm<d> form(test_space, quadrature, k, terms);
        const SkeletonBilinearForm<d> bilinear(test_space, trial_space,
                                               quadrature, k, bilinear_terms);

        direction = k;
        assemble(form, test_space, source, vector);
        assemble(bilinear, test_space, trial_space, source, matrix);
    }

    vector.finalize();
    matrix.finalize();

    Vec ones = nullptr;
    Vec product = nullptr;
    check(MatCreateVecs(matrix.mat(), &ones, &product));
    check(VecSet(ones, 1.0));
    check(MatMult(matrix.mat(), ones, product));

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    check(VecNorm(vector.vec(), NORM_2, &norm));
    check(VecAXPY(product, -1.0, vector.vec()));
    check(VecNorm(product, NORM_2, &error));

    // Destroying PETSc objects is collective: every rank does it here
    check(VecDestroy(&ones));
    check(VecDestroy(&product));

    // Reduced across the ranks, so that all agree
    const double wrong = largest_on_any_rank(faces_right ? 0.0 : 1.0);

    return {norm > 1.0 ? error / norm : 1.0, wrong};
}

} // namespace

TEST_CASE("A form assembled over the faces between the elements is the sum "
          "of the Kronecker products of the global matrices of the "
          "directions of its faces and of the matrix of its breakpoints",
          "[skeleton]")
{
    const int size = num_ranks();

    SECTION("In one direction, where a face is a point")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        REQUIRE(assembly_error<1>(elements, test_bases(), trial_bases())
                <= tolerance);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(assembly_error<2>(elements, test_bases(), trial_bases())
                <= tolerance);

        // With functions of degree 0, one on each element, which a face
        // pairs with those of the element beside it
        REQUIRE(assembly_error<2>(elements, constant_bases(), trial_bases())
                <= tolerance);
        REQUIRE(assembly_error<2>(elements, test_bases(), constant_bases())
                <= tolerance);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(assembly_error<3>(elements, test_bases(), trial_bases())
                <= tolerance);
    }
}

TEST_CASE("In spaces that are discontinuous across some faces, the stiffness "
          "and the Laplacian by the test functions are the fluxes from each "
          "side through the faces between the elements, with those through "
          "the faces of the grid",
          "[skeleton]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    // On 5 x 3 elements, bases that are discontinuous at some knots and
    // only continuous at others, where the gradient of the trial functions
    // jumps
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<KnotVector, 2> test_knots = knots_of<2>(test);
    const std::array<KnotVector, 2> trial_knots = knots_of<2>(trial);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);

    // Green's identity on each element, for a test function N and a trial
    // function M: int grad N . grad M + int N Laplacian M = int N d_n M
    // over its faces
    std::vector<BilinearTerm<2>> volume_terms;

    for (int k = 0; k < 2; ++k) {
        BilinearTerm<2> stiffness{{}, {}, 1.0};
        stiffness.test_orders[k] = 1;
        stiffness.trial_orders[k] = 1;
        volume_terms.push_back(stiffness);

        BilinearTerm<2> laplacian{{}, {}, 1.0};
        laplacian.trial_orders[k] = 2;
        volume_terms.push_back(laplacian);
    }

    Matrix volume(test_space, trial_space, Pattern::faces);
    Matrix identity(test_space, trial_space, Pattern::faces);

    const SeparableBilinearForm<2> volume_form(test_space, trial_space,
                                               quadrature, volume_terms);

    assemble(volume_form, test_space, trial_space, volume);
    assemble(volume_form, test_space, trial_space, identity);

    // Coefficients of one, on the faces of the grid and between elements
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };
    const auto one_between = [](std::int32_t, std::int32_t,
                                const Eigen::MatrixXd&,
                                Eigen::MatrixXd& values) {
        values.setOnes();

        return true;
    };

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 2; ++k) {
        // Loop over the two sides of the grid along k: minus the flux
        // N d_n M, with d_n = -d_k on the lower side and +d_k on the upper
        for (const Side side : {Side::lower, Side::upper}) {
            BilinearTerm<2> flux{{}, {}, side == Side::lower ? 1.0 : -1.0};
            flux.trial_orders[k] = 1;

            const BilinearForm<2> form(test_space, trial_space, quadrature,
                                       {k, side}, {flux});

            assemble(form, test_space, trial_space, one, identity);
        }

        // Between two elements, minus the flux of the element before the
        // face, whose normal is +e_k, and minus that of the element after
        // it, whose normal is -e_k
        SkeletonBilinearTerm<2> before{Side::lower, {}, Side::lower, {}, -1.0};
        SkeletonBilinearTerm<2> after{Side::upper, {}, Side::upper, {}, 1.0};
        before.trial_orders[k] = 1;
        after.trial_orders[k] = 1;

        const SkeletonBilinearForm<2> form(test_space, trial_space, quadrature,
                                           k, {before, after});

        assemble(form, test_space, trial_space, one_between, identity);
    }

    volume.finalize();
    identity.finalize();

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    check(MatNorm(volume.mat(), NORM_FROBENIUS, &norm));
    check(MatNorm(identity.mat(), NORM_FROBENIUS, &error));

    REQUIRE(norm > 1.0);
    REQUIRE(error <= tolerance * norm);
}

TEST_CASE("With weights of one in a box of elements and zero elsewhere, the "
          "terms of the side of weight one, on the faces where the weights "
          "differ, are those of the faces of that box",
          "[skeleton]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<KnotVector, 2> test_knots = knots_of<2>(test);
    const std::array<KnotVector, 2> trial_knots = knots_of<2>(trial);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);

    // The box of the elements 1 to 3 of direction 0 and the element 1 of
    // direction 1. On some grids of ranks its faces lie between two ranks,
    // and the weight across them is that of an element of a layer
    const std::array<int, 2> box_begin{1, 1};
    const std::array<int, 2> box_end{4, 2};

    // Weight of each element of the rank, in the order of their global
    // indices. The weights of the elements of its layers come from the
    // ranks that own them
    const auto [owned_begin, owned_end] = elements.owned_box();
    std::vector<double> owned;

    // Loop over the elements e_1 of the rank along direction 1
    for (int e_1 = owned_begin[1]; e_1 < owned_end[1]; ++e_1) {
        // Loop over the elements e_0 of the rank along direction 0
        for (int e_0 = owned_begin[0]; e_0 < owned_end[0]; ++e_0) {
            const bool inside = box_begin[0] <= e_0 && e_0 < box_end[0]
                                && box_begin[1] <= e_1 && e_1 < box_end[1];

            owned.push_back(inside ? 1.0 : 0.0);
        }
    }

    const ElementWeights<2> element_weights(elements, owned);
    const std::span<const double> weights = element_weights.values();

    // The flux of the element of weight one by the values of its test
    // functions, from each side. A face of equal weights is left out: the
    // ones that it fills must not be added
    const auto of_full_side = [weights](std::int32_t before, std::int32_t after,
                                        const Eigen::MatrixXd&,
                                        Eigen::MatrixXd& values) {
        const double w_before = weights[before];
        const double w_after = weights[after];

        if (w_before == w_after) {
            values.setOnes();

            return false;
        }

        values.col(0).setConstant(w_before * (1.0 - w_after));
        values.col(1).setConstant(w_after * (1.0 - w_before));

        return true;
    };

    Matrix matrix(test_space, trial_space, Pattern::faces);
    std::vector<std::array<Eigen::MatrixXd, 2>> factors;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 2; ++k) {
        SkeletonBilinearTerm<2> before{Side::lower, {}, Side::lower, {}, 1.0};
        SkeletonBilinearTerm<2> after{Side::upper, {}, Side::upper, {}, 1.0};
        before.trial_orders[k] = 1;
        after.trial_orders[k] = 1;

        const SkeletonBilinearForm<2> form(test_space, trial_space, quadrature,
                                           k, {before, after});

        assemble(form, test_space, trial_space, of_full_side, matrix);

        // The faces of the box normal to k: the one after its last
        // elements, with the term of the element before, and the one
        // before its first elements, with the term of the element after
        std::array<int, 2> begin = box_begin;
        std::array<int, 2> end = box_end;

        begin[k] = box_end[k] - 1;
        append_factors<2>(test, trial, k, {before}, begin, end, factors);

        begin[k] = box_begin[k] - 1;
        end[k] = box_begin[k];
        append_factors<2>(test, trial, k, {after}, begin, end, factors);
    }

    matrix.finalize();

    PetscReal norm = 0.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 1.0);
    REQUIRE(matrix_error<2>(matrix, test_knots, trial_knots, elements, factors)
            <= tolerance);
}

TEST_CASE("The vector of a form assembled over the faces between the "
          "elements is the matrix of the same test functions by trial "
          "functions that add up to one, and both are given the two "
          "elements of every face",
          "[skeleton]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const std::array<double, 2> errors = vector_errors<1>(elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] == 0.0);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const std::array<double, 2> errors = vector_errors<2>(elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] == 0.0);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const std::array<double, 2> errors = vector_errors<3>(elements);

        REQUIRE(errors[0] <= tolerance);
        REQUIRE(errors[1] == 0.0);
    }
}

TEST_CASE("A form on the faces between two elements is refused by a matrix "
          "that does not couple the faces, and by a block or a vector of "
          "other sizes",
          "[skeleton]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const Quadrature<2> quadrature = quadrature_of<2>();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(knots_of<2>(test), elements);
    const FunctionSpace<2> trial_space(knots_of<2>(trial), elements);

    const SkeletonBilinearForm<2> form(
        test_space, trial_space, quadrature, 0,
        {{Side::lower, {0, 0}, Side::upper, {0, 0}, 1.0}});
    const SkeletonLinearForm<2> linear_form(test_space, quadrature, 0,
                                            {{Side::lower, {0, 0}}});

    const auto one = [](std::int32_t, std::int32_t, const Eigen::MatrixXd&,
                        Eigen::MatrixXd& values) {
        values.setOnes();

        return true;
    };

    Matrix narrow(test_space, trial_space);
    Matrix transposed(trial_space, test_space, Pattern::faces);
    Matrix wide(test_space, trial_space, Pattern::faces);
    Vector of_test(test_space.index_map());
    Vector of_trial(trial_space.index_map());

    // The pattern and the sizes are replicated data, so every rank throws
    // alike, before anything is added
    REQUIRE_THROWS_AS(assemble(form, test_space, trial_space, one, narrow),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(form, test_space, trial_space, one, transposed),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(linear_form, test_space, one, of_trial),
                      std::invalid_argument);
    REQUIRE_NOTHROW(assemble(form, test_space, trial_space, one, wide));
    REQUIRE_NOTHROW(assemble(linear_form, test_space, one, of_test));

    wide.finalize();
    of_test.finalize();

    // A block of a matrix of several fields has the pattern of its matrix
    const MixedFunctionSpace<2> mixed({knots_of<2>(test), knots_of<2>(trial)},
                                      elements);
    const std::vector<std::array<int, 2>> pairs{{0, 0}, {0, 1}, {1, 1}};
    const SkeletonBilinearForm<2> of_fields(
        mixed.field(0), mixed.field(1), quadrature, 1,
        {{Side::upper, {0, 0}, Side::lower, {0, 0}, 1.0}});

    Matrix mixed_narrow(mixed, pairs);
    Matrix mixed_wide(mixed, pairs, Pattern::faces);

    REQUIRE_THROWS_AS(assemble(of_fields, mixed.field(0), mixed.field(1), one,
                               mixed_narrow.block(0, 1)),
                      std::invalid_argument);
    REQUIRE_NOTHROW(assemble(of_fields, mixed.field(0), mixed.field(1), one,
                             mixed_wide.block(0, 1)));

    mixed_wide.finalize();

    PetscReal norm = 0.0;
    check(MatNorm(mixed_wide.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 0.0);
}

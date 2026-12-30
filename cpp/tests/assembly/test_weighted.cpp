/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/assembly/assemble.hpp>
#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/forms/bilinear_term.hpp>
#include <iguanax/forms/linear_form.hpp>
#include <iguanax/forms/separable_bilinear_form.hpp>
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
#include <optional>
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
using iguanax::BilinearTerm;
using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::ElementWeights;
using iguanax::Face;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::global_index;
using iguanax::KnotVector;
using iguanax::LinearForm;
using iguanax::LinearTerm;
using iguanax::Matrix;
using iguanax::Quadrature;
using iguanax::SeparableBilinearForm;
using iguanax::Side;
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

/// @brief Test bases of degrees 2, 3 and 2 on 5, 3 and 2 elements of
///        unequal lengths, smooth at some knots, only continuous at others
///        and discontinuous at one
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

/// @brief Field of weights that is a product of one factor per direction:
///        the weight of an element is the product of the factors of its
///        index in each direction
using Factors = std::array<std::vector<double>, 3>;

/// @brief Two such fields on 5 x 3 x 2 elements, with zeros and with values
///        above one. Their sum is not a product of factors
const std::array<Factors, 2> product_fields{
    Factors{std::vector<double>{0.5, 0.0, 1.0, 0.25, 2.0},
            std::vector<double>{1.0, 0.75, 0.0}, std::vector<double>{0.5, 1.5}},
    Factors{std::vector<double>{1.0, 0.5, 0.0, 0.0, 0.25},
            std::vector<double>{0.0, 2.0, 1.0}, std::vector<double>{1.0, 0.0}}};

/// @brief Weight of an element in the sum of some fields of products
template<int d>
double sum_of_products(std::span<const Factors> fields,
                       const std::array<int, d>& element)
{
    double weight = 0.0;

    for (const Factors& field : fields) {
        double product = 1.0;

        for (int k = 0; k < d; ++k) {
            product *= field[k][element[k]];
        }

        weight += product;
    }

    return weight;
}

/// @brief Weight of an element that is no product of factors of its
///        indices: zero on some elements scattered over the grid, in any
///        number of directions and on some faces of the grid, and above one
///        on others
template<int d> double scattered_weight(const std::array<int, d>& element)
{
    int sum = 0;

    for (int k = 0; k < d; ++k) {
        sum += (k + 1) * element[k];
    }

    return sum % 4 == 1 ? 0.0 : 0.25 + 0.25 * (sum % 7);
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

/// @brief Global matrix of a term in one direction with a factor for each
///        of its elements: the sum over the elements of the factor of the
///        element by the integrals over it of a derivative of every test
///        function by a derivative of every trial function
Eigen::MatrixXd weighted_univariate_matrix(const BSpline& test,
                                           const BSpline& trial,
                                           int test_order,
                                           int trial_order,
                                           const std::vector<double>& factor)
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
                     of_element.rows(), of_element.cols()) +=
            factor[static_cast<std::size_t>(e)] * of_element;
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
    const std::vector<std::array<int, d>> rows =
        functions_by_global_index<d>(test_knots, elements);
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
        const std::array<int, d>& i = rows[row];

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

/// @brief Terms of the bilinear forms of the tests: the mass, the stiffness
///        of each direction with a constant of its own, and a term with a
///        derivative of the test function alone
template<int d> std::vector<BilinearTerm<d>> bilinear_terms()
{
    std::vector<BilinearTerm<d>> terms{BilinearTerm<d>{{}, {}, 1.5}};

    for (int k = 0; k < d; ++k) {
        BilinearTerm<d> stiffness{{}, {}, 0.5 + k};

        stiffness.test_orders[k] = 1;
        stiffness.trial_orders[k] = 1;
        terms.push_back(stiffness);
    }

    BilinearTerm<d> advection{{}, {}, -2.0};

    advection.test_orders[0] = 1;
    terms.push_back(advection);

    return terms;
}

/// @brief Terms of the linear forms of the tests: the test function, and
///        its derivatives along the first direction and along the last one
template<int d> std::vector<LinearTerm<d>> linear_terms()
{
    std::vector<LinearTerm<d>> terms(3, LinearTerm<d>{{}});

    terms[1].test_orders[0] = 1;
    terms[2].test_orders[d - 1] = 1;

    return terms;
}

/// @brief Sources of the terms of a linear form at some points: a smooth
///        function of the coordinates, another one for each term
void smooth_sources(const Eigen::MatrixXd& points, Eigen::MatrixXd& values)
{
    // Loop over the points q
    for (Eigen::Index q = 0; q < points.cols(); ++q) {
        double sum = 0.0;

        for (Eigen::Index k = 0; k < points.rows(); ++k) {
            sum += static_cast<double>(k + 1) * points(k, q);
        }

        // Loop over the terms t
        for (Eigen::Index t = 0; t < values.cols(); ++t) {
            values(q, t) = std::cos(sum + static_cast<double>(t)) + 0.25;
        }
    }
}

/// @brief Breakpoints of each direction: where its elements start, and
///        where the last one ends
template<int d>
std::array<std::vector<double>, d> breakpoints_of(
    const std::array<KnotVector, d>& knot_vectors)
{
    std::array<std::vector<double>, d> breakpoints;

    for (int k = 0; k < d; ++k) {
        const std::span<const double> knots = knot_vectors[k].knots();
        const int num_elements = knot_vectors[k].num_elements();

        for (int e = 0; e < num_elements; ++e) {
            breakpoints[k].push_back(knots[knot_vectors[k].element_span(e)]);
        }

        breakpoints[k].push_back(
            knots[knot_vectors[k].element_span(num_elements - 1) + 1]);
    }

    return breakpoints;
}

/// @brief Index in each direction of the element of the points of a call:
///        they all lie inside one element, or on one face of the grid of
///        it, so the first one tells it
template<int d>
std::array<int, d> element_of(
    const std::array<std::vector<double>, d>& breakpoints,
    const Eigen::MatrixXd& points)
{
    std::array<int, d> element;

    for (int k = 0; k < d; ++k) {
        const std::vector<double>& ends = breakpoints[k];
        const int num_elements = static_cast<int>(ends.size()) - 1;
        const auto next =
            std::upper_bound(ends.begin(), ends.end(), points(k, 0));

        // A point on the last breakpoint is of the last element
        element[k] = std::clamp(static_cast<int>(next - ends.begin()) - 1, 0,
                                num_elements - 1);
    }

    return element;
}

/// @brief Largest difference between a form of several terms assembled
///        with the weights of a sum of fields of products, and the sum of
///        the Kronecker products of its global matrices weighted element by
///        element, relative to the largest entry
template<int d>
double weighted_matrix_error(const CartesianPartition<d>& elements,
                             std::span<const Factors> fields)
{
    const std::array<BSpline, 3> test = test_bases();
    const std::array<BSpline, 3> trial = trial_bases();
    const std::array<KnotVector, d> test_knots = knots_of<d>(test);
    const std::array<KnotVector, d> trial_knots = knots_of<d>(trial);
    const FunctionSpace<d> test_space(test_knots, elements);
    const FunctionSpace<d> trial_space(trial_knots, elements);
    const std::vector<BilinearTerm<d>> terms = bilinear_terms<d>();
    const SeparableBilinearForm<d> form(test_space, trial_space,
                                        quadrature_of<d>(), terms);

    const ElementWeights<d> weights(
        elements,
        owned_weights<d>(elements, [fields](const std::array<int, d>& element) {
            return sum_of_products<d>(fields, element);
        }));

    Matrix matrix(test_space, trial_space);

    assemble(form, test_space, trial_space, weights, matrix);
    matrix.finalize();

    // For each field and each term, the product of the global matrices of
    // the directions, each weighted by the factors of the field along it
    std::vector<std::array<Eigen::MatrixXd, d>> factors;

    for (const Factors& field : fields) {
        for (const BilinearTerm<d>& term : terms) {
            std::array<Eigen::MatrixXd, d> of_term;

            for (int k = 0; k < d; ++k) {
                of_term[k] = weighted_univariate_matrix(
                    test[k], trial[k], term.test_orders[k],
                    term.trial_orders[k], field[k]);
            }

            of_term[0] *= term.constant;
            factors.push_back(of_term);
        }
    }

    return matrix_error<d>(matrix, test_knots, trial_knots, elements, factors);
}

/// @brief What the weighted assembly of a vector gives against the plain
///        assembly of the sources multiplied by the weights
struct VectorComparison
{
    /// @brief Norm of the difference of the two vectors, relative to the
    ///        norm of the one of the plain assembly
    double error;

    /// @brief Norm of the vector of the plain assembly
    double norm;

    /// @brief Whether a rank evaluated the sources of the weighted
    ///        assembly on an element of weight zero
    bool evaluated_on_zero;
};

/// @brief Assembles a linear form, on the elements or on a face of the
///        grid, with weights that are no products, and with the sources
///        multiplied at the points of each element by its weight in their
///        place
template<int d>
VectorComparison weighted_vector_comparison(
    const CartesianPartition<d>& elements, const std::optional<Face>& face)
{
    const std::array<KnotVector, d> knots = knots_of<d>(test_bases());
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = quadrature_of<d>();
    const LinearForm<d> form =
        face ? LinearForm<d>(space, quadrature, *face, linear_terms<d>())
             : LinearForm<d>(space, quadrature, linear_terms<d>());

    const ElementWeights<d> weights(
        elements, owned_weights<d>(elements, scattered_weight<d>));
    const std::array<std::vector<double>, d> breakpoints =
        breakpoints_of<d>(knots);

    // The sources by the weight of the element of the points, for the
    // plain assembly
    const auto weighted_sources = [&breakpoints](const Eigen::MatrixXd& points,
                                                 Eigen::MatrixXd& values) {
        smooth_sources(points, values);
        values *= scattered_weight<d>(element_of<d>(breakpoints, points));
    };

    // The sources alone, for the weighted assembly, which must not
    // evaluate them on an element of weight zero
    bool evaluated_on_zero = false;

    const auto sources = [&breakpoints,
                          &evaluated_on_zero](const Eigen::MatrixXd& points,
                                              Eigen::MatrixXd& values) {
        smooth_sources(points, values);

        if (scattered_weight<d>(element_of<d>(breakpoints, points)) == 0.0) {
            evaluated_on_zero = true;
        }
    };

    Vector expected(space.index_map());
    Vector weighted(space.index_map());

    assemble(form, space, weighted_sources, expected);
    assemble(form, space, sources, weights, weighted);
    expected.finalize();
    weighted.finalize();

    PetscReal norm = 0.0;
    PetscReal error = 0.0;
    check(VecNorm(expected.vec(), NORM_2, &norm));
    check(VecAXPY(weighted.vec(), -1.0, expected.vec()));
    check(VecNorm(weighted.vec(), NORM_2, &error));

    return {error / norm, norm, !on_every_rank(!evaluated_on_zero)};
}

/// @brief Whether a function of one direction is active on an element of a
///        range of them
bool is_active_on(const KnotVector& knots, int function, int begin, int end)
{
    for (int e = begin; e < end; ++e) {
        const int first = knots.first_active(e);

        if (first <= function && function < first + knots.num_active()) {
            return true;
        }
    }

    return false;
}

} // namespace

TEST_CASE("A form assembled with weights that are products of one factor "
          "per direction, or sums of such products, is the sum of the "
          "Kronecker products of its global matrices weighted element by "
          "element",
          "[weighted]")
{
    const int size = num_ranks();
    const std::span<const Factors> one_field(product_fields.data(), 1);
    const std::span<const Factors> two_fields(product_fields);

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        REQUIRE(weighted_matrix_error<1>(elements, one_field) <= tolerance);
        REQUIRE(weighted_matrix_error<1>(elements, two_fields) <= tolerance);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        REQUIRE(weighted_matrix_error<2>(elements, one_field) <= tolerance);
        REQUIRE(weighted_matrix_error<2>(elements, two_fields) <= tolerance);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        REQUIRE(weighted_matrix_error<3>(elements, one_field) <= tolerance);
        REQUIRE(weighted_matrix_error<3>(elements, two_fields) <= tolerance);
    }
}

TEST_CASE("The vector of a form assembled with weights is that of its "
          "sources multiplied, on each element, by the weight of the "
          "element, and no source is evaluated on an element of weight zero",
          "[weighted]")
{
    const int size = num_ranks();

    SECTION("In one direction")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});
        const VectorComparison comparison =
            weighted_vector_comparison<1>(elements, std::nullopt);

        REQUIRE(comparison.norm > 0.1);
        REQUIRE(comparison.error <= tolerance);
        REQUIRE_FALSE(comparison.evaluated_on_zero);
    }

    SECTION("In two directions")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));
        const VectorComparison comparison =
            weighted_vector_comparison<2>(elements, std::nullopt);

        REQUIRE(comparison.norm > 0.1);
        REQUIRE(comparison.error <= tolerance);
        REQUIRE_FALSE(comparison.evaluated_on_zero);
    }

    SECTION("In three directions")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));
        const VectorComparison comparison =
            weighted_vector_comparison<3>(elements, std::nullopt);

        REQUIRE(comparison.norm > 0.1);
        REQUIRE(comparison.error <= tolerance);
        REQUIRE_FALSE(comparison.evaluated_on_zero);
    }

    SECTION("On each face of the grid in one direction, by the weight of "
            "the element of the face")
    {
        if (size > 5) {
            SKIP("Written for at most 5 ranks");
        }

        const CartesianPartition<1> elements(MPI_COMM_WORLD, {5}, {size});

        for (const Side side : {Side::lower, Side::upper}) {
            const VectorComparison comparison =
                weighted_vector_comparison<1>(elements, Face{0, side});

            CAPTURE(side == Side::upper);
            REQUIRE(comparison.norm > 0.1);
            REQUIRE(comparison.error <= tolerance);
            REQUIRE_FALSE(comparison.evaluated_on_zero);
        }
    }

    SECTION("On each face of the grid in two directions, by the weight of "
            "the element of each face")
    {
        if (!grids_2d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                             grids_2d.at(size));

        // Loop over the directions k normal to the faces
        for (int k = 0; k < 2; ++k) {
            for (const Side side : {Side::lower, Side::upper}) {
                const VectorComparison comparison =
                    weighted_vector_comparison<2>(elements, Face{k, side});

                CAPTURE(k, side == Side::upper);
                REQUIRE(comparison.norm > 0.1);
                REQUIRE(comparison.error <= tolerance);
                REQUIRE_FALSE(comparison.evaluated_on_zero);
            }
        }
    }

    SECTION("On each face of the grid in three directions, by the weight of "
            "the element of each face")
    {
        if (!grids_3d.contains(size)) {
            SKIP("Written for 1 to 4 and for 8 ranks");
        }

        const CartesianPartition<3> elements(MPI_COMM_WORLD, {5, 3, 2},
                                             grids_3d.at(size));

        // Loop over the directions k normal to the faces
        for (int k = 0; k < 3; ++k) {
            for (const Side side : {Side::lower, Side::upper}) {
                const VectorComparison comparison =
                    weighted_vector_comparison<3>(elements, Face{k, side});

                CAPTURE(k, side == Side::upper);
                REQUIRE(comparison.norm > 0.1);
                REQUIRE(comparison.error <= tolerance);
                REQUIRE_FALSE(comparison.evaluated_on_zero);
            }
        }
    }
}

TEST_CASE("With the same weight on every element, a form is assembled as "
          "without weights and multiplied by that weight",
          "[weighted]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 2> test_knots = knots_of<2>(test_bases());
    const std::array<KnotVector, 2> trial_knots = knots_of<2>(trial_bases());
    const Quadrature<2> quadrature = quadrature_of<2>();
    const CartesianPartition<2> elements(MPI_COMM_WORLD, {5, 3},
                                         grids_2d.at(size));
    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);
    const SeparableBilinearForm<2> form(test_space, trial_space, quadrature,
                                        bilinear_terms<2>());
    const LinearForm<2> linear_form(test_space, quadrature, linear_terms<2>());

    // One, a weight far below one and a weight above one. They are powers
    // of two, which multiply every number without rounding, so the entries
    // agree to the last bit
    const double weight = GENERATE(1.0, 0x1p-30, 4.0);

    CAPTURE(weight);

    const ElementWeights<2> uniform(
        elements, std::vector<double>(
                      static_cast<std::size_t>(elements.num_owned()), weight));

    Matrix weighted(test_space, trial_space);
    Matrix plain(test_space, trial_space);

    assemble(form, test_space, trial_space, uniform, weighted);
    assemble(form, test_space, trial_space, plain);
    weighted.finalize();
    plain.finalize();

    PetscReal norm = 0.0;
    PetscReal difference = 0.0;
    check(MatNorm(plain.mat(), NORM_FROBENIUS, &norm));
    check(MatAXPY(weighted.mat(), -weight, plain.mat(), SAME_NONZERO_PATTERN));
    check(MatNorm(weighted.mat(), NORM_FROBENIUS, &difference));

    REQUIRE(norm > 1.0);
    REQUIRE(difference == 0.0);

    Vector weighted_vector(test_space.index_map());
    Vector plain_vector(test_space.index_map());

    assemble(linear_form, test_space, smooth_sources, uniform, weighted_vector);
    assemble(linear_form, test_space, smooth_sources, plain_vector);
    weighted_vector.finalize();
    plain_vector.finalize();

    check(VecNorm(plain_vector.vec(), NORM_2, &norm));
    check(VecAXPY(weighted_vector.vec(), -weight, plain_vector.vec()));
    check(VecNorm(weighted_vector.vec(), NORM_2, &difference));

    REQUIRE(norm > 0.1);
    REQUIRE(difference == 0.0);
}

TEST_CASE("With weights of one in a box of elements and zero elsewhere, a "
          "function has entries in the matrix and in the vector of a form "
          "only when it is active on an element of the box",
          "[weighted]")
{
    const int size = num_ranks();

    if (!grids_2d.contains(size)) {
        SKIP("Written for 1 to 4 and for 8 ranks");
    }

    const std::array<KnotVector, 2> knots = knots_of<2>(test_bases());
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

    // The mass, and the integrals of the functions: no entry of a function
    // of the box is zero
    const SeparableBilinearForm<2> form(space, space, quadrature,
                                        {BilinearTerm<2>{{}, {}, 1.0}});
    const LinearForm<2> linear_form(space, quadrature, {LinearTerm<2>{{}}});
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    Matrix matrix(space, space);
    Vector vector(space.index_map());

    assemble(form, space, space, weights, matrix);
    assemble(linear_form, space, one, weights, vector);
    matrix.finalize();
    vector.finalize();

    const std::vector<std::array<int, 2>> functions =
        functions_by_global_index<2>(knots, elements);

    PetscInt first_row = 0;
    PetscInt last_row = 0;
    check(MatGetOwnershipRange(matrix.mat(), &first_row, &last_row));

    const PetscScalar* entries = nullptr;
    check(VecGetArrayRead(vector.vec(), &entries));

    bool match = true;

    // Loop over the rows that the rank owns
    for (PetscInt row = first_row; row < last_row; ++row) {
        const std::array<int, 2>& i = functions[row];
        const bool in_box =
            is_active_on(knots[0], i[0], box_begin[0], box_end[0])
            && is_active_on(knots[1], i[1], box_begin[1], box_end[1]);

        PetscInt num_columns = 0;
        const PetscScalar* values = nullptr;
        check(MatGetRow(matrix.mat(), row, &num_columns, nullptr, &values));

        // Largest entry of the row, which is exactly zero outside the box
        double largest = 0.0;

        for (PetscInt c = 0; c < num_columns; ++c) {
            largest = std::max(largest, std::abs(values[c]));
        }

        check(MatRestoreRow(matrix.mat(), row, &num_columns, nullptr, &values));

        match = match && (largest > 0.0) == in_box
                && (entries[row - first_row] > 0.0) == in_box
                && (in_box || entries[row - first_row] == 0.0);
    }

    check(VecRestoreArrayRead(vector.vec(), &entries));

    REQUIRE(on_every_rank(match));

    // The functions add up to one, so their integrals add up to the area
    // of the box, of lengths 2.5 and 0.25
    PetscScalar area = 0.0;
    check(VecSum(vector.vec(), &area));

    REQUIRE(std::abs(area - 2.5 * 0.25) <= tolerance);
}

TEST_CASE("Weights of the elements of another partition, and blocks of "
          "other sizes, are refused by the weighted assembly",
          "[weighted]")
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
    const std::array<KnotVector, 2> test_knots{
        basis_over(2, ends_0, simple_0).knot_vector(),
        basis_over(1, ends_1, simple_1).knot_vector()};
    const std::array<KnotVector, 2> trial_knots{
        basis_over(1, ends_0, simple_0).knot_vector(),
        basis_over(2, ends_1, simple_1).knot_vector()};

    const CartesianPartition<2> elements(comm, {num_0, num_1}, {size, 1});
    const CartesianPartition<2> longer(comm, {num_0, num_1 + 1}, {size, 1});
    const CartesianPartition<2> cut_along_1(comm, {num_0, num_1}, {1, size});

    const FunctionSpace<2> test_space(test_knots, elements);
    const FunctionSpace<2> trial_space(trial_knots, elements);
    const Quadrature<2> quadrature = quadrature_of<2>();
    const SeparableBilinearForm<2> form(test_space, trial_space, quadrature,
                                        {BilinearTerm<2>{{}, {}, 1.0}});
    const LinearForm<2> linear_form(test_space, quadrature,
                                    {LinearTerm<2>{{}}});
    const auto one = [](const Eigen::MatrixXd&, Eigen::MatrixXd& values) {
        values.setOnes();
    };

    const auto ones_on = [](const CartesianPartition<2>& partition) {
        return ElementWeights<2>(
            partition,
            std::vector<double>(static_cast<std::size_t>(partition.num_owned()),
                                1.0));
    };

    const ElementWeights<2> weights = ones_on(elements);
    const ElementWeights<2> of_longer = ones_on(longer);
    const ElementWeights<2> of_other_cut = ones_on(cut_along_1);

    Matrix matrix(test_space, trial_space);
    Matrix transposed(trial_space, test_space);
    Vector vector(test_space.index_map());
    Vector of_trial(trial_space.index_map());

    // The partitions and the sizes are replicated data, so every rank
    // throws alike, before anything is added. Weights of a grid with one
    // element more in a direction
    REQUIRE_THROWS_AS(
        assemble(form, test_space, trial_space, of_longer, matrix),
        std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(linear_form, test_space, one, of_longer, vector),
                      std::invalid_argument);

    // Weights of the same elements cut along the other direction, which
    // are other boxes unless there is one rank
    if (size > 1) {
        REQUIRE_THROWS_AS(
            assemble(form, test_space, trial_space, of_other_cut, matrix),
            std::invalid_argument);
        REQUIRE_THROWS_AS(
            assemble(linear_form, test_space, one, of_other_cut, vector),
            std::invalid_argument);
    }
    else {
        REQUIRE_NOTHROW(
            assemble(form, test_space, trial_space, of_other_cut, matrix));
        REQUIRE_NOTHROW(
            assemble(linear_form, test_space, one, of_other_cut, vector));
    }

    // Blocks of other sizes
    REQUIRE_THROWS_AS(
        assemble(form, test_space, trial_space, weights, transposed),
        std::invalid_argument);
    REQUIRE_THROWS_AS(assemble(linear_form, test_space, one, weights, of_trial),
                      std::invalid_argument);

    // The weights of the elements of the spaces
    REQUIRE_NOTHROW(assemble(form, test_space, trial_space, weights, matrix));
    REQUIRE_NOTHROW(assemble(linear_form, test_space, one, weights, vector));

    matrix.finalize();
    vector.finalize();

    PetscReal norm = 0.0;
    check(MatNorm(matrix.mat(), NORM_FROBENIUS, &norm));

    REQUIRE(norm > 0.0);
}

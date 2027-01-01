/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/conditions/skeleton_ghost_penalty.hpp>
#include <iguanax/forms/skeleton_bilinear_form.hpp>
#include <iguanax/grid/cartesian_partition.hpp>
#include <iguanax/grid/face.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/quadrature/gauss_legendre.hpp>
#include <iguanax/quadrature/quadrature.hpp>
#include <iguanax/spaces/function_space.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <catch2/catch_test_macros.hpp>
#include <mpi.h>
#include <unsupported/Eigen/KroneckerProduct>

using iguanax::BSpline;
using iguanax::CartesianPartition;
using iguanax::FunctionSpace;
using iguanax::GaussLegendre;
using iguanax::KnotVector;
using iguanax::Quadrature;
using iguanax::Side;
using iguanax::SkeletonBilinearForm;
using iguanax::SkeletonBilinearTerm;
using iguanax::SkeletonGhostPenalty;

namespace
{

/// @brief Round-off allowed in an entry, relative to the largest one
constexpr double tolerance = 1e-12;

/// @brief Share of the largest singular value of a matrix above which the
///        tests take another to be positive: every one that a jump gives
///        lies well above it, and the others are round-off
constexpr double positive_share = 1e-10;

/// @brief The two sides of a face: the element before it and the one after
constexpr std::array<Side, 2> sides{Side::lower, Side::upper};

/// @brief Reduces a condition over the ranks: true when it holds on all
bool on_every_rank(bool condition)
{
    int holds = condition ? 1 : 0;

    MPI_Allreduce(MPI_IN_PLACE, &holds, 1, MPI_INT, MPI_LAND, MPI_COMM_WORLD);

    return holds == 1;
}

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

/// @brief Knot vectors of degrees 2, 3 and 1 on 4, 5 and 3 elements of
///        unequal lengths, each with a knot of every multiplicity that its
///        degree allows: the orders of the derivatives that jump change
///        from a face to the next
std::array<KnotVector, 3> test_knots()
{
    return {basis_over(2, {0.0, 0.5, 1.5, 2.0, 3.0}, {2, 1, 3}).knot_vector(),
            basis_over(3, {-1.0, 0.0, 0.25, 2.0, 2.5, 4.0}, {1, 4, 2, 3})
                .knot_vector(),
            basis_over(1, {0.0, 0.5, 1.5, 1.75}, {1, 2}).knot_vector()};
}

/// @brief The first d of three knot vectors
template<int d>
std::array<KnotVector, d> first_of(const std::array<KnotVector, 3>& three)
{
    if constexpr (d == 1) {
        return {three[0]};
    }
    else if constexpr (d == 2) {
        return {three[0], three[1]};
    }
    else {
        return three;
    }
}

/// @brief Rule with as many points in each direction as an element has
///        functions there, p_k + 1: it integrates the mass matrices of a
///        penalty exactly
template<int d> Quadrature<d> rule_of(const std::array<KnotVector, d>& knots)
{
    if constexpr (d == 1) {
        return Quadrature<1>({GaussLegendre(knots[0].num_active())});
    }
    else if constexpr (d == 2) {
        return Quadrature<2>({GaussLegendre(knots[0].num_active()),
                              GaussLegendre(knots[1].num_active())});
    }
    else {
        return Quadrature<3>({GaussLegendre(knots[0].num_active()),
                              GaussLegendre(knots[1].num_active()),
                              GaussLegendre(knots[2].num_active())});
    }
}

/// @brief Elements of some knot vectors, all of the calling rank and for
///        itself alone: a penalty is rank-local
template<int d>
CartesianPartition<d> elements_of(const std::array<KnotVector, d>& knots)
{
    typename CartesianPartition<d>::MultiIndex num_elements;
    typename CartesianPartition<d>::MultiIndex num_ranks;

    for (int k = 0; k < d; ++k) {
        num_elements[k] = knots[k].num_elements();
        num_ranks[k] = 1;
    }

    return CartesianPartition<d>(MPI_COMM_SELF, num_elements, num_ranks);
}

/// @brief Number of ranks of the communicator of the tests
int num_ranks()
{
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    return size;
}

/// @brief Knot vector of a degree on a number of elements, of four lengths
///        in turn, whose knots take in turn every multiplicity up to a
///        largest one
KnotVector knots_for_ranks(int degree,
                           int largest_multiplicity,
                           int num_elements)
{
    std::vector<double> breakpoints{0.0};
    std::vector<int> multiplicities;

    for (int e = 0; e < num_elements; ++e) {
        breakpoints.push_back(breakpoints.back() + 0.5 + 0.25 * (e % 4));
    }

    for (int b = 1; b < num_elements; ++b) {
        multiplicities.push_back(1 + b % largest_multiplicity);
    }

    return basis_over(degree, breakpoints, multiplicities).knot_vector();
}

/// @brief Length of an element of a direction
double length_of(const KnotVector& knots, int element)
{
    const std::size_t span =
        static_cast<std::size_t>(knots.element_span(element));

    return knots.knots()[span + 1] - knots.knots()[span];
}

/// @brief Number of functions that the element after an element of a
///        direction has and the element has not: the multiplicity of the
///        knot between the two
int multiplicity_after(const KnotVector& knots, int element)
{
    return knots.first_active(element + 1) - knots.first_active(element);
}

/// @brief Greville abscissa of a function of a degree of at least one: the
///        mean of its interior knots, and its coefficient in the coordinate
double greville(const KnotVector& knots, int function)
{
    const int degree = knots.degree();
    double sum = 0.0;

    for (int j = 1; j <= degree; ++j) {
        sum += knots.knots()[static_cast<std::size_t>(function + j)];
    }

    return sum / degree;
}

/// @brief Number of elements of a box
template<int d> int num_in(const typename CartesianPartition<d>::Box& box)
{
    int count = 1;

    for (int l = 0; l < d; ++l) {
        count *= box.end[l] - box.begin[l];
    }

    return count;
}

/// @brief Index in each direction of the n-th element of a box, with
///        direction 0 fastest
template<int d>
std::array<int, d> element_of(const typename CartesianPartition<d>::Box& box,
                              int n)
{
    std::array<int, d> element;
    int rest = n;

    for (int l = 0; l < d; ++l) {
        const int count = box.end[l] - box.begin[l];

        element[l] = box.begin[l] + rest % count;
        rest /= count;
    }

    return element;
}

/// @brief Matrix of the penalty along the normal of the face after an
///        element of a direction, without the forms on the faces: the jumps
///        at the knot of the face of the derivatives of each order that
///        jumps there, read from the two elements, by the constant of the
///        order and the power of the mean of the two lengths. It has a row
///        and a column per function of the face along the normal: those of
///        the element, then those that the element after it alone has
Eigen::MatrixXd normal_factor(const KnotVector& knots,
                              int element,
                              double kappa)
{
    const BSpline basis(knots);
    const int degree = knots.degree();
    const int multiplicity = multiplicity_after(knots, element);
    const Eigen::Index num_active = knots.num_active();
    const Eigen::Index num_on_face = num_active + multiplicity;
    const std::size_t span =
        static_cast<std::size_t>(knots.element_span(element));

    // The knot of the face ends the element and starts the one after it, so
    // each of the two gives the derivatives on its side
    const std::array<double, 1> knot{knots.knots()[span + 1]};
    std::vector<Eigen::MatrixXd> before(static_cast<std::size_t>(degree) + 1);
    std::vector<Eigen::MatrixXd> after(static_cast<std::size_t>(degree) + 1);

    basis.derivatives_on(element, knot, before);
    basis.derivatives_on(element + 1, knot, after);

    const double length =
        0.5 * (length_of(knots, element) + length_of(knots, element + 1));
    Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(num_on_face, num_on_face);

    // Loop over the orders l that jump at a knot of this multiplicity
    for (int l = std::max(degree - multiplicity + 1, 0); l <= degree; ++l) {
        const std::size_t order = static_cast<std::size_t>(l);

        // Jump of the derivative of each function of the face: its value
        // from the element after, whose functions end those of the face,
        // less its value from the element before, whose functions start
        // them
        Eigen::VectorXd jump = Eigen::VectorXd::Zero(num_on_face);

        jump.tail(num_active) += after[order].col(0);
        jump.head(num_active) -= before[order].col(0);

        // kappa / ((l!)^2 (2l + 1)), by h^(2l - 1)
        const double factorial = std::tgamma(l + 1.0);
        const double constant = kappa / (factorial * factorial * (2 * l + 1));
        const double power = std::pow(length * length, l) / length;

        factor += constant * power * jump * jump.transpose();
    }

    return factor;
}

/// @brief Mass matrix of an element of a direction, with a rule
Eigen::MatrixXd mass_factor(const KnotVector& knots,
                            int element,
                            const GaussLegendre& rule)
{
    const BSpline basis(knots);
    const std::size_t span =
        static_cast<std::size_t>(knots.element_span(element));
    const double start = knots.knots()[span];
    const double length = knots.knots()[span + 1] - start;
    const std::span<const double> reference_points = rule.points();
    const std::span<const double> reference_weights = rule.weights();

    std::vector<double> points(reference_points.size());

    for (std::size_t q = 0; q < points.size(); ++q) {
        points[q] = start + length * reference_points[q];
    }

    Eigen::MatrixXd values;

    basis.evaluate_on(element, points, values);

    Eigen::MatrixXd factor =
        Eigen::MatrixXd::Zero(values.rows(), values.rows());

    for (std::size_t q = 0; q < points.size(); ++q) {
        const Eigen::Index point = static_cast<Eigen::Index>(q);

        factor += length * reference_weights[q] * values.col(point)
                  * values.col(point).transpose();
    }

    return factor;
}

/// @brief Matrix of the penalty on the face after an element along
///        direction k, as a Kronecker product with direction 0 fastest: the
///        matrix of the jumps along the normal, and the mass matrix of the
///        element along every other direction
template<int d>
Eigen::MatrixXd reference_on(const std::array<KnotVector, d>& knots,
                             const Quadrature<d>& quadrature,
                             double kappa,
                             int k,
                             const std::array<int, d>& element)
{
    Eigen::MatrixXd product = Eigen::MatrixXd::Ones(1, 1);

    for (int l = 0; l < d; ++l) {
        const Eigen::MatrixXd factor =
            l == k ? normal_factor(knots[l], element[l], kappa)
                   : mass_factor(knots[l], element[l], quadrature.rule(l));

        product = Eigen::kroneckerProduct(factor, product).eval();
    }

    return product;
}

/// @brief Largest difference, over the faces of the calling rank normal to
///        every direction, between the matrix of a penalty and the Kronecker
///        product that it stands for, both with a given rule, relative to
///        the largest entry of the product
template<int d>
double largest_error(const std::array<KnotVector, d>& knots,
                     const CartesianPartition<d>& elements,
                     const Quadrature<d>& quadrature,
                     double kappa)
{
    // A penalty keeps nothing of its space: this one outlives the one that
    // it is built from
    const SkeletonGhostPenalty<d> penalty(FunctionSpace<d>(knots, elements),
                                          quadrature, kappa);

    Eigen::MatrixXd matrix;
    double error = 0.0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const typename CartesianPartition<d>::Box box =
            elements.owned_box_before(k);

        // Loop over the faces n of the rank normal to direction k
        for (int n = 0; n < num_in<d>(box); ++n) {
            const std::array<int, d> element = element_of<d>(box, n);
            const Eigen::MatrixXd expected =
                reference_on<d>(knots, quadrature, kappa, k, element);

            penalty.matrix_on(k, element, matrix);

            if (matrix.rows() != expected.rows()
                || matrix.cols() != expected.cols() || !matrix.allFinite()) {
                return std::numeric_limits<double>::infinity();
            }

            error = std::max(error, (matrix - expected).cwiseAbs().maxCoeff()
                                        / expected.cwiseAbs().maxCoeff());
        }
    }

    return error;
}

/// @brief Largest difference, over the faces normal to every direction,
///        between the matrix of a penalty and the same jumps through the
///        forms on the faces between two elements, which integrate at the
///        points of a face: the derivatives of each order along the normal,
///        from the four pairs of sides of the two functions, with the
///        constant of the order and the power of the mean length as the
///        coefficient of their terms. A derivative that is continuous at
///        the knot of a face has no jump there, so every order is taken at
///        every face. Relative to the largest entry
template<int d>
double largest_error_to_forms(const std::array<KnotVector, d>& knots,
                              double kappa)
{
    const CartesianPartition<d> elements = elements_of<d>(knots);
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = rule_of<d>(knots);
    const SkeletonGhostPenalty<d> penalty(space, quadrature, kappa);

    std::array<Eigen::MatrixXd, 3> tables;
    Eigen::MatrixXd coefficients;
    Eigen::MatrixXd matrix;
    Eigen::MatrixXd expected;
    double error = 0.0;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const int degree = knots[k].degree();

        // A jump is the function of the element after less that of the
        // element before, so two functions of one side have the sign plus
        // and two of other sides the sign minus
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

        // Points of a face: those of the rule in every direction but the
        // normal
        Eigen::Index num_points = 1;

        // Loop over the directions m along the face
        for (int m = 0; m < d; ++m) {
            if (m != k) {
                num_points *= quadrature.rule(m).num_points();
            }
        }

        const typename CartesianPartition<d>::Box box =
            elements.owned_box_before(k);

        // Loop over the faces n normal to direction k
        for (int n = 0; n < num_in<d>(box); ++n) {
            const std::array<int, d> element = element_of<d>(box, n);
            const double length = 0.5
                                  * (length_of(knots[k], element[k])
                                     + length_of(knots[k], element[k] + 1));

            coefficients.resize(num_points, form.num_terms());

            // Loop over the orders l, four terms each
            for (int l = 0; l <= degree; ++l) {
                const double factorial = std::tgamma(l + 1.0);

                coefficients.middleCols(4 * l, 4).setConstant(
                    kappa / (factorial * factorial * (2 * l + 1))
                    * std::pow(length, 2 * l - 1));
            }

            form.matrix_on(element, coefficients, tables, expected);
            penalty.matrix_on(k, element, matrix);

            if (matrix.rows() != expected.rows()
                || matrix.cols() != expected.cols() || !matrix.allFinite()) {
                return std::numeric_limits<double>::infinity();
            }

            error = std::max(error, (matrix - expected).cwiseAbs().maxCoeff()
                                        / expected.cwiseAbs().maxCoeff());
        }
    }

    return error;
}

/// @brief What the matrices of a penalty have in common, over the faces of
///        some knot vectors normal to every direction
struct Properties
{
    /// @brief Largest difference between a matrix and its transpose,
    ///        relative to the largest entry of the matrix
    double asymmetry = 0.0;

    /// @brief Smallest of the singular values of a matrix that the jumps at
    ///        the knot of its face give, as many as its rank, relative to
    ///        the largest one
    double smallest_positive = 1.0;

    /// @brief Largest of the other singular values of a matrix, relative to
    ///        the largest one
    double largest_null = 0.0;

    /// @brief Largest excess of the singular values of a matrix over its
    ///        trace, relative to the largest one: twice the sizes of its
    ///        negative eigenvalues
    double negative = 0.0;

    /// @brief Largest entry of a matrix by the coefficients of the function
    ///        one, relative to the largest entry of the matrix
    double left_on_one = 0.0;

    /// @brief Largest entry of a matrix by the coefficients of a coordinate,
    ///        relative to the largest entry of the matrix and to the largest
    ///        coefficient
    double left_on_coordinate = 0.0;

    /// @brief Largest difference between the matrix of twice the constant
    ///        and twice the matrix, relative to the largest entry of the
    ///        matrix. It is round-off and not zero: with AVX two penalties
    ///        built one after the other differ in their last bits
    double doubling = 0.0;
};

/// @brief Properties of the matrices of a penalty on the faces of the knot
///        vectors of the tests, of degrees of at least one
template<int d> Properties properties_of(double kappa)
{
    const std::array<KnotVector, d> knots = first_of<d>(test_knots());
    const CartesianPartition<d> elements = elements_of<d>(knots);
    const FunctionSpace<d> space(knots, elements);
    const Quadrature<d> quadrature = rule_of<d>(knots);
    const SkeletonGhostPenalty<d> penalty(space, quadrature, kappa);
    const SkeletonGhostPenalty<d> twice(space, quadrature, 2.0 * kappa);

    Eigen::MatrixXd matrix;
    Eigen::MatrixXd doubled;
    Eigen::VectorXd coordinate;
    Properties properties;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < d; ++k) {
        const typename CartesianPartition<d>::Box box =
            elements.owned_box_before(k);

        // Loop over the faces n normal to direction k
        for (int n = 0; n < num_in<d>(box); ++n) {
            const std::array<int, d> element = element_of<d>(box, n);
            const int multiplicity = multiplicity_after(knots[k], element[k]);

            // Functions of the face in each direction, and the rank of its
            // matrix: as many derivatives jump at its knot as the knot is
            // repeated, each by the functions of the element along the face
            std::array<Eigen::Index, d> num_on_face;
            Eigen::Index rank = multiplicity;

            // Loop over the directions l of the face, its normal included
            for (int l = 0; l < d; ++l) {
                num_on_face[l] = knots[l].num_active();

                if (l == k) {
                    num_on_face[l] += multiplicity;
                }
                else {
                    rank *= knots[l].num_active();
                }
            }

            penalty.matrix_on(k, element, matrix);
            twice.matrix_on(k, element, doubled);

            const double largest = matrix.cwiseAbs().maxCoeff();

            properties.asymmetry = std::max(
                properties.asymmetry,
                (matrix - matrix.transpose()).cwiseAbs().maxCoeff() / largest);

            // Singular values from the largest one: those of the jumps,
            // and then those of the polynomials across the face, which are
            // zero. Those of a symmetric matrix are the sizes of its
            // eigenvalues, so they add up to its trace when none of the
            // eigenvalues is negative
            const Eigen::JacobiSVD<Eigen::MatrixXd> decomposition(matrix);
            const Eigen::VectorXd& singular = decomposition.singularValues();

            properties.smallest_positive = std::min(
                properties.smallest_positive, singular(rank - 1) / singular(0));
            properties.largest_null = std::max(
                properties.largest_null,
                singular.tail(matrix.rows() - rank).maxCoeff() / singular(0));
            properties.negative =
                std::max(properties.negative,
                         (singular.sum() - matrix.trace()) / singular(0));

            properties.left_on_one =
                std::max(properties.left_on_one,
                         (matrix * Eigen::VectorXd::Ones(matrix.cols()))
                                 .cwiseAbs()
                                 .maxCoeff()
                             / largest);

            // Loop over the directions c of the coordinates
            for (int c = 0; c < d; ++c) {
                coordinate.resize(matrix.cols());

                // Loop over the functions r of the face: the coefficient of
                // each is the Greville abscissa of its function along c
                for (Eigen::Index r = 0; r < matrix.cols(); ++r) {
                    Eigen::Index rest = r;

                    // Loop over the directions l before c
                    for (int l = 0; l < c; ++l) {
                        rest /= num_on_face[l];
                    }

                    const int r_c = static_cast<int>(rest % num_on_face[c]);

                    coordinate(r) = greville(
                        knots[c], knots[c].first_active(element[c]) + r_c);
                }

                properties.left_on_coordinate = std::max(
                    properties.left_on_coordinate,
                    (matrix * coordinate).cwiseAbs().maxCoeff()
                        / (largest * coordinate.cwiseAbs().maxCoeff()));
            }

            const bool same_size = doubled.rows() == matrix.rows()
                                   && doubled.cols() == matrix.cols();

            properties.doubling = std::max(
                properties.doubling,
                same_size
                    ? (doubled - 2.0 * matrix).cwiseAbs().maxCoeff() / largest
                    : std::numeric_limits<double>::infinity());
        }
    }

    return properties;
}

} // namespace

TEST_CASE("The matrix of the penalty on a face is, along its normal, the "
          "jumps at its knot of the derivatives that jump there, and along "
          "the face the mass matrices of its element",
          "[skeleton_ghost_penalty]")
{
    SECTION("In one direction, from the degree zero")
    {
        // Degrees 0 to 4 and 7: piecewise constants, whose jumps are those
        // of the functions themselves, and degrees whose factorials are
        // large, at knots of several multiplicities
        const std::array<KnotVector, 6> every{
            basis_over(0, {0.0, 0.5, 1.5, 1.75}, {1, 1}).knot_vector(),
            test_knots()[2],
            test_knots()[0],
            test_knots()[1],
            basis_over(4, {0.0, 1.0, 1.25, 2.0, 3.5, 4.0}, {1, 5, 3, 2})
                .knot_vector(),
            basis_over(7, {0.0, 0.75, 1.0, 2.5, 3.0, 4.5}, {3, 8, 1, 5})
                .knot_vector()};

        for (const KnotVector& knot_vector : every) {
            const std::array<KnotVector, 1> knots{knot_vector};
            const double error = largest_error<1>(knots, elements_of<1>(knots),
                                                  rule_of<1>(knots), 1.5);

            CAPTURE(knot_vector.degree(), error);
            REQUIRE(on_every_rank(error <= tolerance));
        }
    }

    SECTION("In two directions")
    {
        const std::array<KnotVector, 2> knots = first_of<2>(test_knots());
        const double error = largest_error<2>(knots, elements_of<2>(knots),
                                              rule_of<2>(knots), 0.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }

    SECTION("In three directions")
    {
        const std::array<KnotVector, 3> knots = test_knots();
        const double error = largest_error<3>(knots, elements_of<3>(knots),
                                              rule_of<3>(knots), 1.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }

    SECTION("In two directions, one of them of degree zero")
    {
        // Along a direction of piecewise constants a face has one function
        // of each element, and the mass matrix of an element is its length
        const KnotVector constants =
            basis_over(0, {0.0, 0.5, 1.5, 1.75}, {1, 1}).knot_vector();

        // Loop over the directions c of the constants
        for (int c = 0; c < 2; ++c) {
            const std::array<KnotVector, 2> knots =
                c == 0 ? std::array<KnotVector, 2>{constants, test_knots()[0]}
                       : std::array<KnotVector, 2>{test_knots()[0], constants};
            const double error = largest_error<2>(knots, elements_of<2>(knots),
                                                  rule_of<2>(knots), 1.5);

            CAPTURE(c, error);
            REQUIRE(on_every_rank(error <= tolerance));
        }
    }

    SECTION("With rules of fewer points than an element has functions")
    {
        // A penalty integrates the mass matrices of each direction with the
        // rule that its caller gives for that direction, whatever its
        // points. These have fewer than the degrees need, another number
        // in each direction, and the matrices are those of the rules all
        // the same
        const std::array<KnotVector, 2> knots_2 = first_of<2>(test_knots());
        const std::array<KnotVector, 3> knots_3 = test_knots();
        const Quadrature<2> rule_2({GaussLegendre(1), GaussLegendre(2)});
        const Quadrature<3> rule_3(
            {GaussLegendre(2), GaussLegendre(3), GaussLegendre(1)});
        const double error_2 =
            largest_error<2>(knots_2, elements_of<2>(knots_2), rule_2, 0.5);
        const double error_3 =
            largest_error<3>(knots_3, elements_of<3>(knots_3), rule_3, 1.5);

        CAPTURE(error_2, error_3);
        REQUIRE(on_every_rank(error_2 <= tolerance));
        REQUIRE(on_every_rank(error_3 <= tolerance));
    }

    SECTION("On the faces of each rank of a space cut along direction 0")
    {
        // A rank other than the first holds elements that do not start the
        // grid, and every rank but the last reads the length of an element
        // of the next one and the multiplicity of the knot before it
        const int size = num_ranks();
        const std::array<KnotVector, 2> knots{
            knots_for_ranks(2, 3, 2 * size + 1), test_knots()[1]};
        const CartesianPartition<2> elements(
            MPI_COMM_WORLD, {knots[0].num_elements(), knots[1].num_elements()},
            {size, 1});
        const double error =
            largest_error<2>(knots, elements, rule_of<2>(knots), 1.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }

    SECTION("On the faces of each rank of a space cut along direction 1, "
            "with one element per rank")
    {
        // Along direction 1 the last rank has no element after its own, and
        // so no face normal to it: it takes the mass matrix of its element
        // all the same, for its faces normal to direction 0
        const int size = num_ranks();
        const std::array<KnotVector, 2> knots{test_knots()[0],
                                              knots_for_ranks(2, 3, size)};
        const CartesianPartition<2> elements(
            MPI_COMM_WORLD, {knots[0].num_elements(), knots[1].num_elements()},
            {1, size});
        const double error =
            largest_error<2>(knots, elements, rule_of<2>(knots), 0.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }

    SECTION("On the faces of each rank of a space cut along direction 2, "
            "with a rule of other points than the functions of an element")
    {
        // The rule has more points than the degree 1 needs along direction
        // 1, and fewer than the degree 3 needs along direction 2, which
        // the ranks cut
        const int size = num_ranks();
        const std::array<KnotVector, 3> knots{
            test_knots()[0], test_knots()[2],
            knots_for_ranks(3, 4, 2 * size + 1)};
        const CartesianPartition<3> elements(MPI_COMM_WORLD,
                                             {knots[0].num_elements(),
                                              knots[1].num_elements(),
                                              knots[2].num_elements()},
                                             {1, 1, size});
        const Quadrature<3> rule(
            {GaussLegendre(3), GaussLegendre(4), GaussLegendre(2)});
        const double error = largest_error<3>(knots, elements, rule, 0.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }
}

TEST_CASE("The matrix of the penalty on a face is the one that the forms on "
          "the faces between two elements give, from the four pairs of sides "
          "of the derivatives of every order",
          "[skeleton_ghost_penalty]")
{
    SECTION("In two directions")
    {
        const double error =
            largest_error_to_forms<2>(first_of<2>(test_knots()), 1.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }

    SECTION("In three directions")
    {
        const double error = largest_error_to_forms<3>(test_knots(), 0.5);

        CAPTURE(error);
        REQUIRE(on_every_rank(error <= tolerance));
    }
}

TEST_CASE("The matrix of a face depends on its two elements alone: it is the "
          "same whatever the knots before it in its direction",
          "[skeleton_ghost_penalty]")
{
    // Degree 2 on seven elements of unequal lengths with simple knots, and
    // the same with the first knot repeated three times, where the
    // functions are discontinuous. The functions of the last five elements
    // are the same in both, and so are the faces between them. Before
    // their matrices the second penalty holds a larger one, that of its
    // first knot, with the jumps of every order
    const std::vector<double> breakpoints{0.0, 0.5, 1.5, 2.0,
                                          3.0, 3.5, 4.5, 5.0};
    const KnotVector smooth =
        basis_over(2, breakpoints, {1, 1, 1, 1, 1, 1}).knot_vector();
    const KnotVector broken =
        basis_over(2, breakpoints, {3, 1, 1, 1, 1, 1}).knot_vector();
    const KnotVector along = test_knots()[1];

    Eigen::MatrixXd matrix;
    Eigen::MatrixXd expected;

    // Loop over the directions k normal to the faces
    for (int k = 0; k < 2; ++k) {
        const std::array<KnotVector, 2> smooth_knots =
            k == 0 ? std::array<KnotVector, 2>{smooth, along}
                   : std::array<KnotVector, 2>{along, smooth};
        const std::array<KnotVector, 2> broken_knots =
            k == 0 ? std::array<KnotVector, 2>{broken, along}
                   : std::array<KnotVector, 2>{along, broken};
        const CartesianPartition<2> elements = elements_of<2>(smooth_knots);
        const Quadrature<2> quadrature = rule_of<2>(smooth_knots);
        const SkeletonGhostPenalty<2> smooth_penalty(
            FunctionSpace<2>(smooth_knots, elements), quadrature, 1.5);
        const SkeletonGhostPenalty<2> broken_penalty(
            FunctionSpace<2>(broken_knots, elements), quadrature, 1.5);

        // The faces between the last five elements along the normal
        CartesianPartition<2>::Box box = elements.owned_box_before(k);

        box.begin[k] = 2;

        double error = 0.0;
        double largest = 0.0;

        // Loop over the faces n normal to direction k
        for (int n = 0; n < num_in<2>(box); ++n) {
            const std::array<int, 2> element = element_of<2>(box, n);

            smooth_penalty.matrix_on(k, element, expected);
            broken_penalty.matrix_on(k, element, matrix);

            // To round-off and not to the last bit: with AVX two penalties
            // built one after the other differ in their last bits
            const bool same_size = matrix.rows() == expected.rows()
                                   && matrix.cols() == expected.cols();

            error = std::max(
                error, same_size ? (matrix - expected).cwiseAbs().maxCoeff()
                                       / expected.cwiseAbs().maxCoeff()
                                 : std::numeric_limits<double>::infinity());
            largest = std::max(largest, matrix.cwiseAbs().maxCoeff());
        }

        CAPTURE(k, error, largest);
        REQUIRE(on_every_rank(num_in<2>(box) == 4 * along.num_elements()));
        REQUIRE(on_every_rank(error <= tolerance));
        REQUIRE(on_every_rank(largest > 0.0));
    }
}

TEST_CASE("On uniform elements with simple knots, the matrix of a face is "
          "the constant of its degree over the length of an element, by the "
          "binomial coefficients of its two functions with alternating signs",
          "[skeleton_ghost_penalty]")
{
    // (p!)^2 (2p + 1) for every degree p that a basis takes, from one on,
    // written out: the constant 1.5 over the first five of them is 0.5,
    // 0.075, 5.95e-3, 2.89e-4 and 9.47e-6
    const std::array<double, BSpline::max_degree> divisors{3.0,
                                                           20.0,
                                                           252.0,
                                                           5184.0,
                                                           158400.0,
                                                           6739200.0,
                                                           381024000.0,
                                                           27636940800.0,
                                                           2501955993600.0,
                                                           276531978240000.0};
    const double kappa = 1.5;
    const double length = 0.25;

    // Loop over the degrees p
    for (int degree = 1; degree <= BSpline::max_degree; ++degree) {
        // Elements enough for a face whose p + 2 functions have simple knots
        // alone, the one after the element p. The derivative of order p of
        // such a function is, on its elements in turn, the binomial
        // coefficients of p with alternating signs over h^p, so its jump at
        // a knot is one of p + 1. With h^(2p - 1), a length is left below
        const int num_elements = 2 * degree + 2;
        std::vector<double> breakpoints;

        // Loop over the ends b of the elements
        for (int b = 0; b <= num_elements; ++b) {
            breakpoints.push_back(b * length);
        }

        const std::array<KnotVector, 1> knots{
            basis_over(
                degree, breakpoints,
                std::vector<int>(static_cast<std::size_t>(num_elements) - 1, 1))
                .knot_vector()};
        const SkeletonGhostPenalty<1> penalty(
            FunctionSpace<1>(knots, elements_of<1>(knots)), rule_of<1>(knots),
            kappa);

        Eigen::MatrixXd matrix;

        penalty.matrix_on(0, {degree}, matrix);

        // Binomial coefficients of p + 1, one per function r of the face
        Eigen::VectorXd binomial = Eigen::VectorXd::Ones(degree + 2);

        // Loop over the functions r after the first
        for (int r = 1; r <= degree + 1; ++r) {
            binomial(r) = binomial(r - 1) * (degree + 2 - r) / r;
        }

        Eigen::MatrixXd expected(degree + 2, degree + 2);

        // Loop over the functions r of the face
        for (int r = 0; r < degree + 2; ++r) {
            // Loop over the functions c of the face
            for (int c = 0; c < degree + 2; ++c) {
                const double sign = (r + c) % 2 == 0 ? 1.0 : -1.0;

                expected(r, c) =
                    kappa / divisors[static_cast<std::size_t>(degree) - 1]
                    / length * sign * binomial(r) * binomial(c);
            }
        }

        const double error =
            matrix.rows() == expected.rows() && matrix.cols() == expected.cols()
                ? (matrix - expected).cwiseAbs().maxCoeff()
                      / expected.cwiseAbs().maxCoeff()
                : std::numeric_limits<double>::infinity();

        CAPTURE(degree, error);
        REQUIRE(on_every_rank(error <= tolerance));
    }
}

TEST_CASE("The matrix of the penalty on a face is symmetric, has a positive "
          "eigenvalue for each jump at its knot and no other but zeros, "
          "leaves nothing on the function one nor on a coordinate, and "
          "doubles with its constant",
          "[skeleton_ghost_penalty]")
{
    SECTION("In one direction")
    {
        const Properties properties = properties_of<1>(1.5);

        CAPTURE(properties.asymmetry, properties.smallest_positive,
                properties.largest_null, properties.negative,
                properties.left_on_one, properties.left_on_coordinate,
                properties.doubling);
        REQUIRE(on_every_rank(properties.asymmetry <= tolerance));
        REQUIRE(on_every_rank(properties.smallest_positive >= positive_share));
        REQUIRE(on_every_rank(properties.largest_null <= tolerance));
        REQUIRE(on_every_rank(properties.negative <= tolerance));
        REQUIRE(on_every_rank(properties.left_on_one <= tolerance));
        REQUIRE(on_every_rank(properties.left_on_coordinate <= tolerance));
        REQUIRE(on_every_rank(properties.doubling <= tolerance));
    }

    SECTION("In two directions")
    {
        const Properties properties = properties_of<2>(0.5);

        CAPTURE(properties.asymmetry, properties.smallest_positive,
                properties.largest_null, properties.negative,
                properties.left_on_one, properties.left_on_coordinate,
                properties.doubling);
        REQUIRE(on_every_rank(properties.asymmetry <= tolerance));
        REQUIRE(on_every_rank(properties.smallest_positive >= positive_share));
        REQUIRE(on_every_rank(properties.largest_null <= tolerance));
        REQUIRE(on_every_rank(properties.negative <= tolerance));
        REQUIRE(on_every_rank(properties.left_on_one <= tolerance));
        REQUIRE(on_every_rank(properties.left_on_coordinate <= tolerance));
        REQUIRE(on_every_rank(properties.doubling <= tolerance));
    }
}

TEST_CASE("A penalty refuses a constant that is not positive and finite",
          "[skeleton_ghost_penalty]")
{
    using Penalty = SkeletonGhostPenalty<2>;

    const std::array<KnotVector, 2> knots = first_of<2>(test_knots());
    const FunctionSpace<2> space(knots, elements_of<2>(knots));
    const Quadrature<2> quadrature = rule_of<2>(knots);
    const double infinity = std::numeric_limits<double>::infinity();
    const double not_a_number = std::numeric_limits<double>::quiet_NaN();

    REQUIRE_THROWS_AS(Penalty(space, quadrature, 0.0), std::invalid_argument);
    REQUIRE_THROWS_AS(Penalty(space, quadrature, -1.5), std::invalid_argument);
    REQUIRE_THROWS_AS(Penalty(space, quadrature, infinity),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Penalty(space, quadrature, -infinity),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(Penalty(space, quadrature, not_a_number),
                      std::invalid_argument);

    // The constants that are, however small
    REQUIRE_NOTHROW(Penalty(space, quadrature, 1.5));
    REQUIRE_NOTHROW(
        Penalty(space, quadrature, std::numeric_limits<double>::denorm_min()));
}

/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#include <iguanax/basis/bspline.hpp>
#include <iguanax/basis/tensor_bspline.hpp>
#include <iguanax/grid/knot_vector.hpp>
#include <iguanax/spaces/divergence_conforming.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <catch2/catch_test_macros.hpp>

using iguanax::BSpline;
using iguanax::divergence_conforming;
using iguanax::KnotVector;
using iguanax::TensorBSpline;

namespace
{

/// @brief Round-off allowed in a derivative, relative to the largest
///        coefficient of its formula
constexpr double tolerance = 1e-13;

/// @brief Whether a knot vector has a degree and some knots, to the last bit
bool has_knots(const KnotVector& knot_vector,
               int degree,
               const std::vector<double>& knots)
{
    return knot_vector.degree() == degree
           && std::ranges::equal(knot_vector.knots(), knots);
}

/// @brief Number of times that each knot of a knot vector repeats
std::map<double, int> multiplicities(const KnotVector& knot_vector)
{
    std::map<double, int> repeats;

    for (const double knot : knot_vector.knots()) {
        ++repeats[knot];
    }

    return repeats;
}

/// @brief Knot vectors of a pressure, each of another degree, on elements of
///        different lengths: degree 2 with a simple, a double and a triple
///        knot, degree 1 with a simple and a double knot, and degree 0
std::array<KnotVector, 3> pressures()
{
    return {KnotVector(2, {0.0, 0.0, 0.0, 1.0, 1.5, 1.5, 3.0, 3.0, 3.0, 5.0,
                           5.0, 5.0}),
            KnotVector(1, {-1.0, -1.0, 0.0, 0.25, 0.25, 2.0, 2.0}),
            KnotVector(0, {0.0, 0.5, 0.75, 1.5})};
}

/// @brief Coefficients a_j = (p + 1) / (t_{j+p+1} - t_j) of a knot vector of
///        degree p, one per function j
std::vector<double> scales(const KnotVector& knot_vector)
{
    const std::span<const double> knots = knot_vector.knots();
    const int order = knot_vector.degree() + 1;
    std::vector<double> scale(knot_vector.num_functions());

    for (int j = 0; j < knot_vector.num_functions(); ++j) {
        scale[j] = order / (knots[j + order] - knots[j]);
    }

    return scale;
}

/// @brief Points inside an element of a knot vector and at both its ends
std::vector<double> points_on(const KnotVector& knot_vector, int element)
{
    const int span = knot_vector.element_span(element);
    const double start = knot_vector.knots()[span];
    const double end = knot_vector.knots()[span + 1];

    return {start, start + 0.3 * (end - start), start + 0.8 * (end - start),
            end};
}

/// @brief Coefficient of a function of component k of a velocity, a
///        different value for every function and component
template<int d>
double coefficient(int component, const std::array<int, d>& function)
{
    double phase = 0.4 + 1.7 * component;

    for (int l = 0; l < d; ++l) {
        phase += std::sqrt(l + 2.0) * function[l];
    }

    return std::sin(phase);
}

/// @brief Index in each direction of an entry of a grid, from its index with
///        direction 0 fastest
template<int d>
std::array<int, d> multi_index(int index, const std::array<int, d>& sizes)
{
    std::array<int, d> entry;

    for (int k = 0; k < d; ++k) {
        entry[k] = index % sizes[k];
        index /= sizes[k];
    }

    return entry;
}

/// @brief Univariate bases of some knot vectors
template<int d>
std::array<BSpline, d> bases_of(const std::array<KnotVector, d>& knots)
{
    if constexpr (d == 2) {
        return {BSpline(knots[0]), BSpline(knots[1])};
    }
    else {
        return {BSpline(knots[0]), BSpline(knots[1]), BSpline(knots[2])};
    }
}

/// @brief Largest difference, at points of every element, between the
///        divergence of a velocity of the spaces of a pressure and the
///        function of the pressure space with the coefficients
///        sum_{k} a^k_{j_k} (U^k_{j+e_k} - U^k_j), relative to the largest
///        a^k_j. The coefficients U^k are those of component k
template<int d>
double divergence_error(const std::array<KnotVector, d>& pressure)
{
    const std::vector<std::array<KnotVector, d>> knots =
        divergence_conforming<d>(pressure);
    const TensorBSpline<d> pressure_basis(bases_of<d>(pressure));

    std::array<std::vector<double>, d> scale;
    std::array<int, d> elements_in;
    double largest = 0.0;
    int num_elements = 1;

    for (int k = 0; k < d; ++k) {
        scale[k] = scales(pressure[k]);
        largest = std::max(largest, *std::ranges::max_element(scale[k]));
        elements_in[k] = pressure[k].num_elements();
        num_elements *= elements_in[k];
    }

    typename TensorBSpline<d>::Factors factors;
    typename TensorBSpline<d>::DerivativeFactors derivative_factors;
    typename TensorBSpline<d>::Gradients gradients;
    Eigen::MatrixXd values;
    double error = 0.0;

    // Loop over the elements e
    for (int e = 0; e < num_elements; ++e) {
        const std::array<int, d> element = multi_index<d>(e, elements_in);

        std::array<std::vector<double>, d> points;
        typename TensorBSpline<d>::PointGrid grid;

        for (int k = 0; k < d; ++k) {
            points[k] = points_on(pressure[k], element[k]);
            grid[k] = points[k];
        }

        // The function of the pressure space
        pressure_basis.evaluate_on(element, grid, factors, values);

        std::array<int, d> active_in;

        for (int k = 0; k < d; ++k) {
            active_in[k] = pressure[k].num_active();
        }

        Eigen::RowVectorXd difference = Eigen::RowVectorXd::Zero(values.cols());

        // Loop over the functions r of the pressure active on the element
        for (int r = 0; r < values.rows(); ++r) {
            std::array<int, d> function = multi_index<d>(r, active_in);

            for (int k = 0; k < d; ++k) {
                function[k] += pressure[k].first_active(element[k]);
            }

            double sum = 0.0;

            // Loop over the components k of the velocity
            for (int k = 0; k < d; ++k) {
                std::array<int, d> next = function;
                ++next[k];

                sum +=
                    scale[k][function[k]]
                    * (coefficient<d>(k, next) - coefficient<d>(k, function));
            }

            difference -= sum * values.row(r);
        }

        // Loop over the components k of the velocity, whose derivatives
        // along direction k add up to its divergence
        for (int k = 0; k < d; ++k) {
            const TensorBSpline<d> basis(bases_of<d>(knots[k]));
            basis.gradients_on(element, grid, derivative_factors, gradients);

            for (int l = 0; l < d; ++l) {
                active_in[l] = knots[k][l].num_active();
            }

            // Loop over the functions r of the component active on the
            // element
            for (int r = 0; r < gradients[k].rows(); ++r) {
                std::array<int, d> function = multi_index<d>(r, active_in);

                for (int l = 0; l < d; ++l) {
                    function[l] += knots[k][l].first_active(element[l]);
                }

                difference += coefficient<d>(k, function) * gradients[k].row(r);
            }
        }

        error = std::max(error, difference.cwiseAbs().maxCoeff());
    }

    return error / largest;
}

} // namespace

TEST_CASE("Each component of the velocity repeats the end knots of the "
          "pressure once more along its own direction",
          "[divergence_conforming]")
{
    SECTION("In one direction")
    {
        // Degree 1 with an interior knot repeated p + 1 times
        const KnotVector pressure(1, {0.0, 0.0, 1.0, 1.0, 2.5, 2.5});
        const std::vector<std::array<KnotVector, 1>> knots =
            divergence_conforming<1>({pressure});

        REQUIRE(knots.size() == 2);
        REQUIRE(has_knots(knots[0][0], 2,
                          {0.0, 0.0, 0.0, 1.0, 1.0, 2.5, 2.5, 2.5}));
        REQUIRE(has_knots(knots[1][0], 1, {0.0, 0.0, 1.0, 1.0, 2.5, 2.5}));
    }

    SECTION("In two directions")
    {
        // Degree 2 with a double knot, and degree 0
        const std::vector<double> knots_0{0.0, 0.0, 0.0, 1.0, 1.5, 3.0,
                                          3.0, 4.0, 5.0, 5.0, 5.0};
        const std::vector<double> knots_1{-1.0, 0.0, 0.25, 2.0};
        const std::vector<std::array<KnotVector, 2>> knots =
            divergence_conforming<2>(
                {KnotVector(2, knots_0), KnotVector(0, knots_1)});

        REQUIRE(knots.size() == 3);
        REQUIRE(has_knots(
            knots[0][0], 3,
            {0.0, 0.0, 0.0, 0.0, 1.0, 1.5, 3.0, 3.0, 4.0, 5.0, 5.0, 5.0, 5.0}));
        REQUIRE(has_knots(knots[0][1], 0, knots_1));
        REQUIRE(has_knots(knots[1][0], 2, knots_0));
        REQUIRE(has_knots(knots[1][1], 1, {-1.0, -1.0, 0.0, 0.25, 2.0, 2.0}));
        REQUIRE(has_knots(knots[2][0], 2, knots_0));
        REQUIRE(has_knots(knots[2][1], 0, knots_1));
    }

    SECTION("In three directions")
    {
        const std::array<KnotVector, 3> pressure = pressures();
        const std::vector<std::array<KnotVector, 3>> knots =
            divergence_conforming<3>(pressure);

        REQUIRE(knots.size() == 4);

        // Loop over the fields f, the pressure being the last one
        for (int f = 0; f < 4; ++f) {
            // Loop over the directions k
            for (int k = 0; k < 3; ++k) {
                const KnotVector& raised = knots[f][k];
                const int more = f == k ? 1 : 0;

                // The breakpoints stay, and only the end ones repeat more
                std::map<double, int> repeats = multiplicities(pressure[k]);
                repeats.begin()->second += more;
                repeats.rbegin()->second += more;

                CAPTURE(f, k);
                REQUIRE(raised.degree() == pressure[k].degree() + more);
                REQUIRE(multiplicities(raised) == repeats);
                REQUIRE(raised.num_elements() == pressure[k].num_elements());
                REQUIRE(raised.num_functions()
                        == pressure[k].num_functions() + more);
            }
        }
    }
}

TEST_CASE("The derivatives of the functions of a component along its own "
          "direction are differences of functions of the pressure",
          "[divergence_conforming]")
{
    // Loop over pressures of degrees 2, 1 and 0, with repeated knots
    for (const KnotVector& pressure : pressures()) {
        const BSpline basis(pressure);
        const BSpline raised(divergence_conforming<1>({pressure})[0][0]);
        const std::vector<double> scale = scales(pressure);
        const int num_functions = pressure.num_functions();

        // The sizes of the matrices below
        REQUIRE(raised.knot_vector().num_elements() == pressure.num_elements());
        REQUIRE(raised.knot_vector().num_functions() == num_functions + 1);

        std::array<Eigen::MatrixXd, 2> derivatives;
        Eigen::MatrixXd values;
        double error = 0.0;

        // Loop over the elements e
        for (int e = 0; e < pressure.num_elements(); ++e) {
            const std::vector<double> points = points_on(pressure, e);

            raised.derivatives_on(e, points, derivatives);
            basis.evaluate_on(e, points, values);

            // Values and derivatives of every function, zero for those that
            // are not active on the element
            Eigen::MatrixXd all_values =
                Eigen::MatrixXd::Zero(num_functions, values.cols());
            Eigen::MatrixXd all_derivatives =
                Eigen::MatrixXd::Zero(num_functions + 1, values.cols());

            all_values.middleRows(pressure.first_active(e), values.rows()) =
                values;
            all_derivatives.middleRows(raised.knot_vector().first_active(e),
                                       derivatives[1].rows()) = derivatives[1];

            // Loop over the functions i of the component:
            // R_i' = a_{i-1} N_{i-1} - a_i N_i, without the terms of index
            // -1 and n
            for (int i = 0; i <= num_functions; ++i) {
                Eigen::RowVectorXd expected =
                    Eigen::RowVectorXd::Zero(values.cols());

                if (i > 0) {
                    expected += scale[i - 1] * all_values.row(i - 1);
                }

                if (i < num_functions) {
                    expected -= scale[i] * all_values.row(i);
                }

                error = std::max(
                    error,
                    (all_derivatives.row(i) - expected).cwiseAbs().maxCoeff());
            }
        }

        CAPTURE(pressure.degree());
        REQUIRE(error <= tolerance * *std::ranges::max_element(scale));
    }
}

TEST_CASE("The divergence of a velocity is a function of the pressure space",
          "[divergence_conforming]")
{
    const std::array<KnotVector, 3> pressure = pressures();

    // Every pair of degrees, and the three of them
    REQUIRE(divergence_error<2>({pressure[0], pressure[1]}) <= tolerance);
    REQUIRE(divergence_error<2>({pressure[1], pressure[2]}) <= tolerance);
    REQUIRE(divergence_error<2>({pressure[2], pressure[0]}) <= tolerance);
    REQUIRE(divergence_error<3>(pressure) <= tolerance);
}

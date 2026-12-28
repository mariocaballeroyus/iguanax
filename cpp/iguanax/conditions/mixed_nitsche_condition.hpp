/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_CONDITIONS_MIXED_NITSCHE_CONDITION_HPP
#define IGUANAX_CONDITIONS_MIXED_NITSCHE_CONDITION_HPP

#include <array>
#include <cstddef>
#include <span>
#include <vector>

#include <Eigen/Core>

#include "iguanax/forms/bilinear_form.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/mixed_function_space.hpp"

namespace iguanax
{

/**
 * @brief Term of the flux of a field among several: a constant by a
 *        derivative of the function M of a field f
 *
 *     c D^gamma M_f
 *
 * with the order gamma_l of the derivative along each direction l
 *
 * Replicated: every rank describes a flux with the same terms
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct MixedFluxTerm
{
    /// @brief Field f of the function, by its place in the list of the
    ///        space
    int field;

    /// @brief Order gamma_l of the derivative of the function along each
    ///        direction
    std::array<int, d> orders;

    /// @brief Constant c
    double constant;
};

/**
 * @brief Flux of a field of a formulation with several: the vector whose
 *        component along the outward normal of a boundary is conjugate to
 *        the values of the field there. Component m is the sum of its
 *        terms, which may be of any field
 *
 * It is what integrating the forms of the elements by parts leaves on a
 * face, in the equations of the field. For component k of the velocity of a
 * fluid of viscosity mu, with the pressure p, it is row k of the stress,
 * whose entry m is
 *
 *     mu (d_m u_k + d_k u_m) - p delta_km
 *
 * With e_l the orders of one along direction l and zero along the others,
 * these are the terms {k, e_m, mu} and {m, e_k, mu} of the components k
 * and m and, when k = m, the term {p, 0, -1} of the pressure
 *
 * Replicated: every rank describes a formulation with the same fluxes
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
using MixedFlux = std::array<std::vector<MixedFluxTerm<d>>, d>;

/**
 * @brief Field whose values a condition imposes, with the flux conjugate to
 *        them
 *
 * Replicated: every rank imposes the same fields
 *
 * @tparam d Number of directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
struct ImposedField
{
    /// @brief Field k, by its place in the list of the space
    int field;

    /// @brief Flux of the field, of which a condition takes the component
    ///        along the direction of its face
    MixedFlux<d> flux;
};

/**
 * @brief Condition that imposes the values of some fields of a space of
 *        several on a face of the grid by Nitsche's method, each through
 *        the flux conjugate to it
 *
 * On the face of the grid normal to direction m, the flux of an imposed
 * field k along the outward normal is
 *
 *     F_k(M) = sign sum_{j} c_j D^{gamma_j} M_{f_j}
 *
 * with the terms of component m of its flux, each of a field f_j, and the
 * sign -1 on the lower side and +1 on the upper one. With the test
 * functions N, the trial functions M, the values g_k to impose and a factor
 * theta_f of each field of the space, the condition adds to the matrix and
 * to the vector of a problem, for each imposed field k,
 *
 *     -<F_k(M), N_k> - sum_{j} theta_{f_j} <M_k, sign c_j D^{gamma_j} N_{f_j}>
 *         + beta_k <M_k, N_k>
 *     -sum_{j} theta_{f_j} <g_k, sign c_j D^{gamma_j} N_{f_j}>
 *         + beta_k <g_k, N_k>
 *
 * integrated on the face: the consistency term, which integration by parts
 * leaves there, the adjoint term, in which each field takes part with its
 * own factor, and the penalty. The matrix lies in the blocks of pairs of
 * fields. With E_kf the matrix of the terms of field f in the consistency
 * term, with the rows of field k and the columns of field f, and J_k that
 * of the penalty, the condition adds
 *
 *     E_kf to the block (k, f)
 *     theta_f E_kf^T to the block (f, k)
 *     J_k to the block (k, k)
 *
 * so a field whose flux has terms of its own gets E + theta E^T + J, which
 * is the matrix of NitscheCondition for one space
 *
 * The factor theta_f, from -1 to 1, says how the functions of field f take
 * part in the test side of every flux: 1 as in the symmetric method, -1 as
 * in the skew-symmetric one, and 0 leaves them out. For the velocity and
 * the pressure of a fluid, with the equations of the divergence written
 * -(q, div u), the components of the velocity take the factor of the
 * method. The pressure takes 1 in either method, with which the symmetric
 * one has a symmetric matrix, or 0, which leaves the equations of the
 * divergence as they are. With every factor 1 the matrix of the condition
 * is symmetric, and with every factor -1 and no penalty it is antisymmetric
 *
 * The penalty of an imposed field k is
 *
 *     beta_k = chi_k (p + 1)^2 / h_n
 *
 * with the constant chi_k, the degree p of field k along the normal and
 * the length h_n of the elements of the face along it. The caller puts in
 * chi_k the constant of the normal derivative of the field in its own
 * flux, as for NitscheCondition, whose bounds on the constant are those of
 * a field alone
 *
 * The fluxes have constant coefficients
 *
 * Rank-local: a rank builds it for its own elements of a space on a face of
 * the grid, without communicating. It keeps nothing of the space
 *
 * @tparam d Number of parametric directions, from 1 to 3
 */
template<int d> requires(d >= 1 && d <= 3)
class MixedNitscheCondition
{
public:
    /// @brief Index in each direction of an element
    using MultiIndex = std::array<int, d>;

    /**
     * @brief Scratch memory of the condition, which a caller keeps for
     *        every face. All of it is resized when needed
     *
     * The forms of a condition are of fields of different sizes, so each
     * has memory of its own, which keeps its size from one face to the
     * next: nothing is allocated after the first face
     */
    struct Workspace
    {
        /// @brief Scratch memory of each form of the matrix
        std::vector<std::array<Eigen::MatrixXd, 3>> tables;

        /// @brief Matrix of each form of the matrix on a face
        std::vector<Eigen::MatrixXd> blocks;

        /// @brief Sources of the terms of each form of the vector at the
        ///        points of a face, of size (num_points,num_terms)
        std::vector<Eigen::MatrixXd> sources;

        /// @brief Scratch memory of each form of the vector
        std::vector<std::array<Eigen::VectorXd, 2>> vectors;

        /// @brief Vector of each form of the vector on a face
        std::vector<Eigen::VectorXd> parts;
    };

    /**
     * @brief Tabulates the terms of the method for some fields of a space
     *        on a face of the grid, on the elements of the calling rank
     *        that touch it
     *
     * @param space Space of the fields
     * @param quadrature Tensor-product rule of the elements, whose rule
     *        along the direction of the face is not used
     * @param face Face of the grid
     * @param imposed Fields whose values are imposed, each with its flux
     * @param theta Factor of each field of the space in the test side of
     *        the fluxes, in [-1, 1], in the order of the fields
     * @param chi Constant of the penalty of each imposed field, in the
     *        order of @p imposed: zero for no penalty. The caller
     *        multiplies into it the constant of the normal derivative of
     *        the field in its flux, such as a viscosity. Without a penalty
     *        the terms of the field itself need its factor to be -1
     *
     * @pre face.direction lies in [0, d)
     * @pre The orders of the terms of the fluxes are not negative
     *
     * @throws std::invalid_argument If no field is imposed, which every
     *         rank finds alike, as all that follows
     * @throws std::invalid_argument If @p theta has not one factor per
     *         field of the space, or a factor is not finite or does not
     *         lie in [-1, 1]
     * @throws std::invalid_argument If @p chi has not one constant per
     *         imposed field, or a constant is not finite or is negative
     * @throws std::invalid_argument If an imposed field is not one of the
     *         space, or is imposed twice
     * @throws std::invalid_argument If the constant of an imposed field is
     *         zero, its flux has a term of the field itself along the
     *         direction of the face, and the factor of that field is not -1
     * @throws std::invalid_argument If the flux of an imposed field has no
     *         term along the direction of the face, or a term there of a
     *         field that is not one of the space
     */
    MixedNitscheCondition(const MixedFunctionSpace<d>& space,
                          const Quadrature<d>& quadrature,
                          const Face& face,
                          std::span<const ImposedField<d>> imposed,
                          std::span<const double> theta,
                          std::span<const double> chi);

    /// @brief Face of the grid on which the condition imposes its values
    const Face& face() const noexcept { return face_; }

    /// @brief Number of fields whose values the condition imposes
    int num_imposed() const noexcept { return num_imposed_; }

    /// @brief Number of blocks of a matrix to which the condition adds:
    ///        the pairs of fields that its terms couple, each once
    int num_blocks() const noexcept { return static_cast<int>(blocks_.size()); }

    /**
     * @brief Fields of a block of the condition
     *
     * @param block Block of the condition, in increasing order of the
     *        field of its rows and then of that of its columns
     * @return Field of the rows and field of the columns
     *
     * @pre @p block lies in [0, num_blocks())
     */
    std::array<int, 2> fields_of(int block) const noexcept
    {
        return blocks_[static_cast<std::size_t>(block)];
    }

    /// @brief Number of fields to whose part of a vector the condition
    ///        adds
    int num_vectors() const noexcept
    {
        return static_cast<int>(vector_fields_.size());
    }

    /**
     * @brief Field of a vector of the condition
     *
     * @param vector Vector of the condition, in increasing order of its
     *        field
     * @return Field of the vector
     *
     * @pre @p vector lies in [0, num_vectors())
     */
    int field_of(int vector) const noexcept
    {
        return vector_fields_[static_cast<std::size_t>(vector)];
    }

    /**
     * @brief Points of the rule on the face of an element, where the values
     *        to impose are given
     *
     * @param element Index of the element in each direction
     * @param points Coordinates of the points, of size (d,num_points), with
     *        one column per point, ordered as their multi-indices with
     *        direction 0 fastest. It is resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     */
    void points_on(const MultiIndex& element, Eigen::MatrixXd& points) const;

    /**
     * @brief Matrices of the condition on the face of an element, one per
     *        block
     *
     * @param element Index of the element in each direction
     * @param workspace Scratch memory
     * @param matrices Matrix of each block on the face, in the order of
     *        fields_of(), with a row per function of the field of its
     *        rows and a column per function of the field of its columns
     *        active on the element, both ordered as their multi-indices
     *        with direction 0 fastest. They are resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     * @pre @p workspace and @p matrices share no storage
     */
    void matrices_on(const MultiIndex& element,
                     Workspace& workspace,
                     std::vector<Eigen::MatrixXd>& matrices) const;

    /**
     * @brief Vectors of the condition on the face of an element, one per
     *        field that has one
     *
     * @param element Index of the element in each direction
     * @param values Values to impose at the points of the face, of size
     *        (num_points,num_imposed), with a column per imposed field in
     *        the order they were given and the points in the order of
     *        points_on()
     * @param workspace Scratch memory
     * @param vectors Vector of each field on the face, in the order of
     *        field_of(), with an entry per function of the field active
     *        on the element, ordered as their multi-indices with direction
     *        0 fastest. They are resized when needed
     *
     * @pre @p element is one of the calling rank on the face of the grid
     * @pre @p workspace and @p vectors share no storage with each other or
     *      with @p values
     */
    void vectors_on(const MultiIndex& element,
                    const Eigen::MatrixXd& values,
                    Workspace& workspace,
                    std::vector<Eigen::VectorXd>& vectors) const;

private:
    /// @brief The terms of one field in the flux of an imposed field
    struct Consistency
    {
        /// @brief Form of those terms of the consistency term, whose
        ///        matrix is E_kf
        BilinearForm<d> form;

        /// @brief Block (k, f) of the condition, which takes E_kf
        std::size_t block;

        /// @brief Block (f, k) of the condition, which takes the adjoint
        ///        term when its factor is not zero
        std::size_t adjoint_block;

        /// @brief Factor theta_f of the adjoint term. Zero leaves it out
        double theta;

        /// @brief Coefficients of the terms of the form, which are
        ///        constants: ones, of size (num_points,num_terms)
        Eigen::MatrixXd ones;
    };

    /// @brief The penalty of an imposed field
    struct Penalty
    {
        /// @brief Form of the penalty, whose matrix is J_k
        BilinearForm<d> form;

        /// @brief Block (k, k) of the condition
        std::size_t block;

        /// @brief Coefficient of the term of the form: ones, of size
        ///        (num_points,1)
        Eigen::MatrixXd ones;
    };

    /// @brief A form of the vector: the terms of one field in the adjoint
    ///        term of an imposed field, or its penalty
    struct Load
    {
        /// @brief Form of the terms, on the test functions of their field
        LinearForm<d> form;

        /// @brief Vector of the condition that takes that of the form
        std::size_t vector;

        /// @brief Column of the values to impose: the imposed field
        Eigen::Index imposed;

        /// @brief Factor of the values in the source of each term of the
        ///        form, whose terms have no constant
        std::vector<double> factors;
    };

    /// @brief Face of the grid on which the condition imposes its values
    Face face_;

    /// @brief Number of fields whose values the condition imposes
    int num_imposed_;

    /// @brief Fields of the rows and of the columns of each block, in
    ///        increasing order
    std::vector<std::array<int, 2>> blocks_;

    /// @brief Numbers of functions of the fields of each block active on
    ///        an element: the sizes of its matrix
    std::vector<std::array<Eigen::Index, 2>> block_sizes_;

    /// @brief Field of each vector, in increasing order
    std::vector<int> vector_fields_;

    /// @brief Number of functions of the field of each vector active on an
    ///        element
    std::vector<Eigen::Index> vector_sizes_;

    /// @brief Forms of the consistency term, one per imposed field and
    ///        field of its flux
    std::vector<Consistency> consistency_;

    /// @brief Forms of the penalties, one per imposed field that has one
    std::vector<Penalty> penalties_;

    /// @brief Forms of the vector
    std::vector<Load> loads_;
};

extern template class MixedNitscheCondition<1>;
extern template class MixedNitscheCondition<2>;
extern template class MixedNitscheCondition<3>;

} // namespace iguanax

#endif // IGUANAX_CONDITIONS_MIXED_NITSCHE_CONDITION_HPP

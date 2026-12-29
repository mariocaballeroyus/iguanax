/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_LINALG_MATRIX_HPP
#define IGUANAX_LINALG_MATRIX_HPP

#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <Eigen/Core>
#include <mpi.h>
#include <petscmat.h>

#include "iguanax/dofs/index_map.hpp"
#include "iguanax/dofs/pattern.hpp"
#include "iguanax/spaces/function_space.hpp"
#include "iguanax/spaces/mixed_function_space.hpp"

namespace iguanax
{

class MatrixBlock;

/**
 * @brief Sparse matrix between two spaces, or between the fields of a space
 *        of several, distributed among the ranks as their functions are
 *
 * Each rank owns the rows of the functions it owns. The matrix is made of
 * blocks, each with the rows of one field and the columns of another: one
 * block for two spaces, and one for each pair of fields listed for a space
 * of several. In a block, a row has a nonzero in every column of its
 * stencil: the functions of the columns that share an element with its own
 * and, in a matrix of Pattern::faces, also those active on an element that
 * shares a face with one of its own. No other can be added, and none is
 * removed when rows are zeroed through PETSc. The matrix owns its PETSc
 * handle, which it destroys with itself
 *
 * Values are added through a block, a MatrixBlock, which block() gives and
 * to which a matrix of one block converts, and finalize() then brings them
 * to the ranks that own them. PETSc reads a block of values column by
 * column, also in calls on mat()
 *
 * PETSc holds the rows of a rank in two blocks of its own, the diagonal one
 * with the columns that the rank owns and the off-diagonal one with the
 * others, each row with its columns in increasing order. A rank owns the
 * functions of its fields one field after another, so in the diagonal block
 * the nonzeros of a row lie field after field
 *
 * A PETSc call that fails aborts every rank, since its error is known to
 * the calling rank alone
 *
 * Distributed: each rank holds its own rows
 */
class Matrix
{
public:
    /**
     * @brief Creates the matrix of two function spaces, assembled with a
     *        zero in every nonzero
     *
     * The nonzeros of every row are counted from its stencil, so the matrix
     * is preallocated exactly and nothing is communicated. The local
     * indices of its rows and columns are those of the index maps of the
     * two spaces. Its type is AIJ unless the PETSc options choose another
     *
     * With Pattern::faces a row also has a nonzero in the functions active
     * on an element that shares a face with one of its support, which a
     * term on the face between two elements pairs with it, on the whole
     * grid
     *
     * For MatrixBlock::add_row(), the place of each nonzero that it writes
     * is kept for the rows with nonzeros in the columns of other ranks,
     * which PETSc does not hold in the order of their stencils, and for
     * every row of a matrix of Pattern::faces, where the other nonzeros
     * lie among them
     *
     * @tparam d Number of parametric directions, from 1 to 3
     *
     * @param rows Space of the rows
     * @param columns Space of the columns
     * @param pattern Pairs of functions that the matrix has a nonzero for
     *
     * @throws std::invalid_argument If the two spaces do not have the same
     *         elements, partitioned alike
     *
     * @pre PETSc is initialized, and the communicator of @p rows, on which
     *      the matrix lives, stays valid for its lifetime
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    Matrix(const FunctionSpace<d>& rows,
           const FunctionSpace<d>& columns,
           Pattern pattern = Pattern::elements);

    /**
     * @brief Creates the matrix of a space of several fields, with a block
     *        for each pair of fields listed, assembled with a zero in every
     *        nonzero
     *
     * The rows and the columns are the functions of all the fields, as the
     * index map of the space numbers them. For each pair (f, g) listed, the
     * row of a function of field f has a nonzero in every function of
     * field g that the pattern pairs with it, and it has none in the
     * functions of the fields that are not paired with f. A pair (f, g)
     * gives no room to (g, f), which is listed as well when it is wanted
     *
     * A field that is not paired with itself has no nonzero on the diagonal
     * of its rows. PETSc needs one there to zero a row with a value on its
     * diagonal, and to factorize the matrix itself, so the pair is listed
     * for either
     *
     * As for two spaces, the nonzeros are counted from the stencils, so the
     * matrix is preallocated exactly and nothing is communicated, and its
     * type is AIJ unless the PETSc options choose another
     *
     * @tparam d Number of parametric directions, from 1 to 3
     *
     * @param space Space of the fields
     * @param coupled Pairs of fields, each the field of the rows and then
     *        that of the columns, by their places in the list of the space,
     *        in any order
     * @param pattern Pairs of functions that every block has a nonzero for
     *
     * @throws std::invalid_argument If a field of a pair is not one of the
     *         space
     * @throws std::invalid_argument If a pair is listed twice
     *
     * @pre PETSc is initialized, and the communicator of @p space, on which
     *      the matrix lives, stays valid for its lifetime
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    Matrix(const MixedFunctionSpace<d>& space,
           const std::vector<std::array<int, 2>>& coupled,
           Pattern pattern = Pattern::elements);

    Matrix(const Matrix&) = delete;
    Matrix& operator=(const Matrix&) = delete;

    /**
     * @brief Destroys the PETSc matrix
     *
     * @pre PETSc is not finalized
     *
     * @note Collective
     */
    ~Matrix();

    /**
     * @brief Block of the rows of a field and the columns of another
     *
     * The only block of a matrix of two spaces is that of the fields 0
     * and 0
     *
     * @param f Field of the rows, by its place in the list of the space
     * @param g Field of the columns, by its place in that list
     * @return Block, which keeps a reference to the matrix
     *
     * @throws std::invalid_argument If the matrix has no block of that pair
     *         of fields, which every rank finds alike
     *
     * @pre The matrix outlives the block
     */
    MatrixBlock block(int f, int g);

    /**
     * @brief Sends the values added to the rows of other ranks to their
     *        owners, which add them, and leaves the matrix ready for use
     *
     * @note Collective
     */
    void finalize();

    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm() const noexcept { return comm_; }

    /// @brief PETSc handle of the matrix, which stays owned by it
    Mat mat() const noexcept { return mat_; }

private:
    friend class MatrixBlock;

    /// @brief Where a block lies in the matrix, for the calling rank
    struct Block
    {
        /// @brief Field of the rows
        int row_field;

        /// @brief Field of the columns
        int column_field;

        /// @brief Number of rows of the block, on all the ranks
        std::int64_t num_rows;

        /// @brief Number of columns of the block, on all the ranks
        std::int64_t num_columns;

        /// @brief Local index in the matrix of the first local function of
        ///        the field of the rows
        std::int32_t first_local_row;

        /// @brief Local index in the matrix of the first local function of
        ///        the field of the columns
        std::int32_t first_local_column;

        /// @brief Number, among the rows that the rank owns, of the first
        ///        one of the field of the rows
        std::int32_t first_owned_row;

        /// @brief Piece of the first row of the block that the rank owns
        std::int64_t first_piece;

        /// @brief Number of pieces of each row of the field of the rows:
        ///        the blocks that its rows have
        std::int64_t num_pieces_per_row;
    };

    /**
     * @brief Creates the PETSc matrix and what the blocks need, for both
     *        constructors
     *
     * @param row_map Index map of the rows
     * @param column_map Index map of the columns
     * @param row_fields Space of each field of the rows, whose local and
     *        owned functions follow one another in @p row_map
     * @param column_fields Space of each field of the columns, as for the
     *        rows
     * @param shifts Shifts of each field of the columns, which take the
     *        indices of its space to those of @p column_map
     * @param coupled Pairs of a field of the rows and one of the columns,
     *        in increasing order and without repetition
     * @param pattern Pairs of functions that every block has a nonzero for
     *
     * @note Collective
     */
    template<int d> requires(d >= 1 && d <= 3)
    void create(const IndexMap& row_map,
                const IndexMap& column_map,
                std::span<const FunctionSpace<d>* const> row_fields,
                std::span<const FunctionSpace<d>* const> column_fields,
                std::span<const std::span<const std::int64_t>> shifts,
                std::span<const std::array<int, 2>> coupled,
                Pattern pattern);

    /// @brief Communicator among whose ranks the matrix is distributed
    MPI_Comm comm_;

    /// @brief PETSc handle of the matrix
    Mat mat_;

    /// @brief Pairs of functions that the matrix has a nonzero for
    Pattern pattern_;

    /// @brief Blocks of the matrix, ordered by the field of their rows and
    ///        then by that of their columns
    std::vector<Block> blocks_;

    /// @brief Rows and then columns of the values being added, as PETSc
    ///        takes them, kept between calls
    std::vector<PetscInt> indices_;

    /// @brief Diagonal block of PETSc, which stays owned by its matrix. It
    ///        is null when the type of the matrix is not AIJ
    Mat diagonal_;

    /// @brief Off-diagonal block of PETSc, which stays owned by its matrix.
    ///        It is null when the type is not AIJ, and on a single rank
    Mat off_diagonal_;

    /// @brief Values of the diagonal block, held from the first row that a
    ///        block adds until finalize()
    PetscScalar* diagonal_values_;

    /// @brief Values of the off-diagonal block, held as those of the
    ///        diagonal one
    PetscScalar* off_diagonal_values_;

    /// @brief Place among the values of the diagonal block of the first
    ///        nonzero of each piece, followed by their number. A piece is a
    ///        row that the rank owns with one of its blocks, and the pieces
    ///        follow one another row after row, in the order of the blocks
    std::vector<PetscInt> diagonal_begin_;

    /// @brief First index in places_, or in columns_, of each piece,
    ///        followed by their number. A piece whose columns all belong to
    ///        the rank has no places, unless the matrix is of
    ///        Pattern::faces
    std::vector<std::int64_t> places_begin_;

    /// @brief Place of each nonzero that a whole row writes, those of the
    ///        functions that share an element with it, in the order of
    ///        their stencil: p >= 0 among the values of the diagonal block,
    ///        and -(p + 1) for the place p among those of the off-diagonal
    ///        one. They are kept for the pieces with columns of other
    ///        ranks, and for every piece of a matrix of Pattern::faces
    std::vector<PetscInt> places_;

    /// @brief Global column of each nonzero that a whole row writes, for
    ///        every piece, in the order of the stencil of the functions
    ///        that share an element, when the type of the matrix is not AIJ
    std::vector<PetscInt> columns_;
};

/**
 * @brief Block of a matrix, with the rows of one field and the columns of
 *        another, through which values are added to it
 *
 * Values are added by blocks of rows and columns with add(), from any rank
 * that holds the rows, and Matrix::finalize() then brings them to the ranks
 * that own them
 *
 * A rank adds a whole row that it owns with add_row(), in the functions
 * that share an element with the row, which writes to the storage of PETSc
 * when the type of the matrix is AIJ
 *
 * Rows and columns are those of the spaces of the two fields, as each
 * numbers its own functions: the block finds them in the matrix
 *
 * A block keeps a reference to its matrix and where it lies in it, so it
 * is copied freely
 *
 * Rank-local: a handle on the share of the matrix of the calling rank
 */
class MatrixBlock
{
public:
    /**
     * @brief Takes the only block of a matrix, so that a matrix of two
     *        spaces is given where its block is expected
     *
     * @param matrix Matrix of one block
     *
     * @throws std::invalid_argument If the matrix has not exactly one
     *         block, which every rank finds alike. The blocks of a matrix
     *         of several are given by Matrix::block()
     *
     * @pre @p matrix outlives the block
     */
    MatrixBlock(Matrix& matrix);

    /// @brief Number of rows of the block, on all the ranks: the functions
    ///        of the field of its rows
    std::int64_t num_rows() const noexcept { return block_.num_rows; }

    /// @brief Number of columns of the block, on all the ranks: the
    ///        functions of the field of its columns
    std::int64_t num_columns() const noexcept { return block_.num_columns; }

    /// @brief Pairs of functions that the matrix of the block has a nonzero
    ///        for, the same on every rank: a term on the faces between two
    ///        elements needs Pattern::faces
    Pattern pattern() const noexcept { return matrix_->pattern_; }

    /**
     * @brief Adds a block of values to the nonzeros of some rows and columns
     *
     * The values added to rows that other ranks own are kept, and reach
     * their owners with Matrix::finalize()
     *
     * @param rows Local index of each row, as the index map of the field
     *        of the rows numbers it
     * @param columns Local index of each column, as the index map of the
     *        field of the columns numbers it
     * @param values Block of size (rows.size(),columns.size())
     *
     * @pre Every pair of a row and a column is a nonzero of the matrix
     * @pre Matrix::finalize() is called before the matrix is used
     */
    void add(std::span<const std::int32_t> rows,
             std::span<const std::int32_t> columns,
             const Eigen::MatrixXd& values);

    /**
     * @brief Adds a value, in a row that the calling rank owns, to the
     *        nonzero of every column of the block that shares an element
     *        with the row
     *
     * Those columns are the stencil of the row with Pattern::elements,
     * whatever the pattern of the matrix: the other nonzeros of a matrix of
     * Pattern::faces keep their values
     *
     * When the columns of the stencil all belong to the rank, and the
     * matrix is of Pattern::elements, its nonzeros follow one another in
     * the diagonal block of PETSc in the order of the stencil, and take
     * their values in one pass. Otherwise each value goes to the place of
     * its nonzero, which the matrix found at construction. A matrix of a
     * type other than AIJ takes the row through PETSc
     *
     * @param row Number of the row among those of the field of the rows
     *        that the calling rank owns, in the order of their global
     *        indices
     * @param values Value for each column of that stencil of the row in
     *        the field of the columns, in the order of
     *        FunctionSpace::stencil_of()
     *
     * @pre @p row lies in [0, number of functions of the field of the rows
     *      that the calling rank owns)
     * @pre @p values has the size of that stencil of the row
     * @pre Matrix::finalize() is called before the matrix is used
     */
    void add_row(std::int32_t row, std::span<const double> values);

private:
    friend class Matrix;

    /// @brief Takes a block of a matrix
    MatrixBlock(Matrix& matrix, const Matrix::Block& block)
        : matrix_(&matrix), block_(block)
    {
    }

    /// @brief Matrix of the block
    Matrix* matrix_;

    /// @brief Where the block lies in its matrix
    Matrix::Block block_;
};

} // namespace iguanax

#endif // IGUANAX_LINALG_MATRIX_HPP

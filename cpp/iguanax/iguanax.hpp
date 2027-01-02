/*
 * Copyright (c) 2026 Mario Caballero
 * SPDX-License-Identifier: MIT
 */

#ifndef IGUANAX_IGUANAX_HPP
#define IGUANAX_IGUANAX_HPP

#include "iguanax/assembly/assemble.hpp"
#include "iguanax/basis/bspline.hpp"
#include "iguanax/basis/bspline_table.hpp"
#include "iguanax/basis/tensor_bspline.hpp"
#include "iguanax/conditions/flux.hpp"
#include "iguanax/conditions/mixed_nitsche_condition.hpp"
#include "iguanax/conditions/nitsche_condition.hpp"
#include "iguanax/conditions/skeleton_ghost_penalty.hpp"
#include "iguanax/conditions/skeleton_nitsche_condition.hpp"
#include "iguanax/dofs/dof_map.hpp"
#include "iguanax/dofs/function_partition.hpp"
#include "iguanax/dofs/index_map.hpp"
#include "iguanax/dofs/pattern.hpp"
#include "iguanax/forms/bilinear_form.hpp"
#include "iguanax/forms/bilinear_term.hpp"
#include "iguanax/forms/linear_form.hpp"
#include "iguanax/forms/separable_bilinear_form.hpp"
#include "iguanax/forms/skeleton_bilinear_form.hpp"
#include "iguanax/forms/skeleton_linear_form.hpp"
#include "iguanax/geometry/closest_point_search.hpp"
#include "iguanax/geometry/faceted_boundary.hpp"
#include "iguanax/geometry/volume_fractions.hpp"
#include "iguanax/grid/cartesian_partition.hpp"
#include "iguanax/grid/element_weights.hpp"
#include "iguanax/grid/face.hpp"
#include "iguanax/grid/knot_vector.hpp"
#include "iguanax/linalg/linear_solver.hpp"
#include "iguanax/linalg/matrix.hpp"
#include "iguanax/linalg/vector.hpp"
#include "iguanax/quadrature/gauss_legendre.hpp"
#include "iguanax/quadrature/quadrature.hpp"
#include "iguanax/spaces/divergence_conforming.hpp"
#include "iguanax/spaces/function_space.hpp"
#include "iguanax/spaces/mixed_function_space.hpp"
#include "iguanax/tensor/global_index.hpp"
#include "iguanax/tensor/khatri_rao_product.hpp"
#include "iguanax/tensor/kronecker_product.hpp"
#include "iguanax/tensor/sum_factorization.hpp"

/**
 * @brief Isogeometric boundary-unfitted analysis with MPI parallelism
 */
namespace iguanax
{
} // namespace iguanax

#endif // IGUANAX_IGUANAX_HPP

add_library(iguanax
    assembly/assemble.cpp
    basis/bspline.cpp
    basis/bspline_table.cpp
    basis/tensor_bspline.cpp
    conditions/mixed_nitsche_condition.cpp
    conditions/nitsche_condition.cpp
    conditions/skeleton_ghost_penalty.cpp
    conditions/skeleton_nitsche_condition.cpp
    dofs/dof_map.cpp
    dofs/function_partition.cpp
    forms/bilinear_form.cpp
    forms/linear_form.cpp
    forms/separable_bilinear_form.cpp
    forms/skeleton_bilinear_form.cpp
    forms/skeleton_linear_form.cpp
    geometry/closest_point_search.cpp
    geometry/faceted_boundary.cpp
    geometry/volume_fractions.cpp
    grid/cartesian_partition.cpp
    grid/element_weights.cpp
    grid/knot_vector.cpp
    linalg/linear_solver.cpp
    linalg/matrix.cpp
    linalg/vector.cpp
    quadrature/gauss_legendre.cpp
    quadrature/quadrature.cpp
    spaces/divergence_conforming.cpp
    spaces/function_space.cpp
    spaces/mixed_function_space.cpp
    tensor/global_index.cpp
    tensor/khatri_rao_product.cpp
    tensor/kronecker_product.cpp
    tensor/sum_factorization.cpp)

add_library(IGUANAx::iguanax ALIAS iguanax)

target_compile_features(iguanax PUBLIC cxx_std_20)

set_target_properties(iguanax PROPERTIES CXX_EXTENSIONS OFF)

target_compile_options(iguanax PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>)

target_include_directories(iguanax PUBLIC ${PROJECT_SOURCE_DIR}/cpp)

target_link_libraries(iguanax PUBLIC
    Eigen3::Eigen
    MPI::MPI_CXX
    PkgConfig::PETSc)

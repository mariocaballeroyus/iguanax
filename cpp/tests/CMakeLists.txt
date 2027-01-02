add_executable(iguanax_tests
    main.cpp
    assembly/test_assemble.cpp
    assembly/test_darcy.cpp
    assembly/test_ghost_penalty.cpp
    assembly/test_skeleton.cpp
    assembly/test_skeleton_nitsche.cpp
    assembly/test_stokes.cpp
    assembly/test_weighted.cpp
    basis/test_bspline.cpp
    basis/test_bspline_table.cpp
    basis/test_tensor_bspline.cpp
    conditions/test_mixed_nitsche_condition.cpp
    conditions/test_nitsche_condition.cpp
    conditions/test_nitsche_convergence.cpp
    conditions/test_skeleton_ghost_penalty.cpp
    conditions/test_skeleton_ghost_penalty_convergence.cpp
    conditions/test_skeleton_nitsche_condition.cpp
    conditions/test_skeleton_nitsche_convergence.cpp
    dofs/test_dof_map.cpp
    dofs/test_function_partition.cpp
    dofs/test_index_map.cpp
    forms/test_bilinear_form.cpp
    forms/test_linear_form.cpp
    forms/test_separable_bilinear_form.cpp
    forms/test_skeleton_bilinear_form.cpp
    forms/test_skeleton_linear_form.cpp
    geometry/test_closest_point_search.cpp
    geometry/test_faceted_boundary.cpp
    geometry/test_volume_fractions.cpp
    grid/test_cartesian_partition.cpp
    grid/test_element_weights.cpp
    grid/test_knot_vector.cpp
    linalg/test_linear_solver.cpp
    linalg/test_matrix.cpp
    linalg/test_vector.cpp
    quadrature/test_gauss_legendre.cpp
    quadrature/test_quadrature.cpp
    spaces/test_divergence_conforming.cpp
    spaces/test_function_space.cpp
    spaces/test_mixed_function_space.cpp
    tensor/test_global_index.cpp
    tensor/test_khatri_rao_product.cpp
    tensor/test_kronecker_product.cpp
    tensor/test_sum_factorization.cpp)

set_target_properties(iguanax_tests PROPERTIES CXX_EXTENSIONS OFF)

target_compile_options(iguanax_tests PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall;-Wextra;-Wpedantic>)

target_link_libraries(iguanax_tests PRIVATE
    IGUANAx::iguanax
    Catch2::Catch2
    MPI::MPI_CXX)

# Run the tests on 1 to 4 ranks, and on 8, which cut every direction of a
# grid in three
foreach(num_ranks 1 2 3 4 8)
    add_test(NAME iguanax_tests_np_${num_ranks}
             COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${num_ranks}
                     ${MPIEXEC_PREFLAGS} $<TARGET_FILE:iguanax_tests>
                     ${MPIEXEC_POSTFLAGS})

    set_tests_properties(iguanax_tests_np_${num_ranks} PROPERTIES
        PROCESSORS ${num_ranks}
        TIMEOUT 300)
endforeach()

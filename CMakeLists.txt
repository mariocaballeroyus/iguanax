cmake_minimum_required(VERSION 3.24)

project(IGUANAx VERSION 0.1.0 LANGUAGES CXX)

set(MPI_CXX_SKIP_MPICXX TRUE)
find_package(MPI REQUIRED COMPONENTS CXX)

find_package(PkgConfig REQUIRED)

if(DEFINED ENV{PETSC_DIR})
    set(petsc_pkgconfig
        "$ENV{PETSC_DIR}/$ENV{PETSC_ARCH}/lib/pkgconfig"
        "$ENV{PETSC_DIR}/lib/pkgconfig"
        "$ENV{PKG_CONFIG_PATH}")
    list(JOIN petsc_pkgconfig ":" petsc_pkgconfig)
    set(ENV{PKG_CONFIG_PATH} "${petsc_pkgconfig}")
endif()

pkg_check_modules(PETSc REQUIRED IMPORTED_TARGET PETSc>=3.19)

add_subdirectory(external/eigen EXCLUDE_FROM_ALL)

add_subdirectory(cpp/iguanax)

include(CTest)

if(BUILD_TESTING)
    add_subdirectory(external/catch2)
    add_subdirectory(cpp/tests)
endif()

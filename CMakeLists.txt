cmake_minimum_required(VERSION 3.24)

project(IGUANAx VERSION 0.1.0 LANGUAGES CXX)

add_subdirectory(external/eigen EXCLUDE_FROM_ALL)

add_subdirectory(cpp/iguanax)

include(CTest)

if(BUILD_TESTING)
    add_subdirectory(external/catch2)
    add_subdirectory(cpp/tests)
endif()

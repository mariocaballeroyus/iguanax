add_library(iguanax INTERFACE)

add_library(IGUANAx::iguanax ALIAS iguanax)

target_compile_features(iguanax INTERFACE cxx_std_20)

target_include_directories(iguanax INTERFACE ${PROJECT_SOURCE_DIR}/cpp)

target_link_libraries(iguanax INTERFACE Eigen3::Eigen)

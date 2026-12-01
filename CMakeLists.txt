cmake_minimum_required(VERSION 3.18)
project(mnist_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Eigen is header-only for this project. Skip configuring its own build on fallback.
find_package(Eigen3 3.4 CONFIG QUIET)
if(NOT TARGET Eigen3::Eigen)
    include(FetchContent)
    FetchContent_Declare(
        Eigen
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG        3.4.0
        GIT_SHALLOW    TRUE
        SOURCE_SUBDIR  unused
    )
    FetchContent_MakeAvailable(Eigen)
    add_library(mnist_eigen INTERFACE)
    target_include_directories(mnist_eigen SYSTEM INTERFACE "${eigen_SOURCE_DIR}")
    add_library(Eigen3::Eigen ALIAS mnist_eigen)
endif()

# ── Sources ──────────────────────────────────────────────────────────────────

set(SOURCES
    src/core/weight_io.cpp
    src/data/mnist_loader.cpp
    src/layers/conv2d.cpp
    src/layers/max_pool.cpp
    src/layers/fully_connected.cpp
    src/layers/flatten.cpp
    src/model/model.cpp
    src/model/trainer.cpp
    src/activations/relu.cpp
    src/loss/cross_entropy.cpp
)

# ── Executable ───────────────────────────────────────────────────────────────

add_library(mnist_core STATIC ${SOURCES})
target_include_directories(mnist_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mnist_core PUBLIC Eigen3::Eigen)

add_executable(${PROJECT_NAME} src/main.cpp)
target_link_libraries(${PROJECT_NAME} PRIVATE mnist_core)
# GCC 15.2.0 bug: std::ifstream crashes at O1+ in this translation unit.
# Compile with O0 as a workaround (data loading is not perf-critical).
if(MINGW AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND
   CMAKE_CXX_COMPILER_VERSION VERSION_EQUAL "15.2.0")
    set_source_files_properties(src/data/mnist_loader.cpp PROPERTIES COMPILE_OPTIONS "-O0")
endif()

# OpenMP — limited benefit for this model size; kept disabled
# find_package(OpenMP)
# if(OpenMP_CXX_FOUND)
#     target_link_libraries(${PROJECT_NAME} PRIVATE OpenMP::OpenMP_CXX)
#     target_compile_definitions(${PROJECT_NAME} PRIVATE MNIST_USE_OPENMP)
# endif()

# ── Tests (optional) ─────────────────────────────────────────────────────────

option(BUILD_TESTS "Build unit tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_subdirectory(test)
endif()

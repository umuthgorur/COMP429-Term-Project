cmake_minimum_required(VERSION 3.18)

project(comp429_gpt2 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(FATAL_ERROR
    "In-source builds are not supported.\n"
    "Configure with: cmake -S . -B build")
endif()

option(GPT2_ENABLE_CUDA
  "Build CUDA kernels and link cuBLAS. OFF compiles host-only configuration code."
  ON)
option(GPT2_ENABLE_NCCL
  "Link NCCL for tensor-parallel communication. Required for CUDA TP=2 and TP=4."
  OFF)
option(GPT2_ENABLE_NVTX
  "Add NVTX ranges for Nsight Systems. OFF compiles the ranges to nothing."
  OFF)
set(GPT2_CUDA_ARCHITECTURES "" CACHE STRING
  "CUDA architectures used when CMAKE_CUDA_ARCHITECTURES is not set (example: 75 or 80;90)")

if(GPT2_ENABLE_NCCL AND NOT GPT2_ENABLE_CUDA)
  message(FATAL_ERROR
    "NCCL requires CUDA. Do not set GPT2_ENABLE_NCCL=ON with GPT2_ENABLE_CUDA=OFF.")
endif()

if(GPT2_ENABLE_CUDA)
  # find_program, not check_language: the language probe compiles CUDA and can
  # fail before we have a chance to require CMAKE_CUDA_ARCHITECTURES.
  find_program(GPT2_NVCC_EXECUTABLE nvcc)
  if(NOT GPT2_NVCC_EXECUTABLE)
    message(FATAL_ERROR
      "CUDA compiler not found (nvcc is not on PATH).\n"
      "On VALAR, load the CUDA module used by this cluster and configure again.\n"
      "This project does not install the CUDA toolkit.\n"
      "On a machine without CUDA, host-only configuration code can still be built:\n"
      "  cmake -S . -B build -DGPT2_ENABLE_CUDA=OFF\n"
      "If nvcc was missing on the first configure, delete the build directory before trying again.")
  endif()
  if(NOT CMAKE_CUDA_COMPILER)
    set(CMAKE_CUDA_COMPILER "${GPT2_NVCC_EXECUTABLE}" CACHE FILEPATH "CUDA compiler")
  endif()

  if(NOT CMAKE_CUDA_ARCHITECTURES AND GPT2_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "${GPT2_CUDA_ARCHITECTURES}" CACHE STRING
      "Target CUDA virtual architectures" FORCE)
  endif()
  if(NOT CMAKE_CUDA_ARCHITECTURES)
    message(FATAL_ERROR
      "CMAKE_CUDA_ARCHITECTURES is not set.\n"
      "Pass the GPU architecture explicitly, for example:\n"
      "  cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=75\n"
      "75 means compute capability 7.5. Confirm the GPU on VALAR with nvidia-smi\n"
      "before choosing a value. Do not use 'native': login nodes often have no GPU,\n"
      "so the compiler cannot detect the architecture of the compute node.\n"
      "This project does not pick an architecture for you.")
  endif()

  if(POLICY CMP0104)
    cmake_policy(SET CMP0104 NEW)
  endif()
  enable_language(CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_EXTENSIONS OFF)

  find_package(CUDAToolkit QUIET)
  if(NOT CUDAToolkit_FOUND)
    message(FATAL_ERROR
      "The CUDA toolkit was found but CMake's CUDAToolkit package was not.\n"
      "Check that nvcc, the CUDA runtime, and cuBLAS belong to the same toolkit.\n"
      "This project does not install CUDA or cuBLAS.")
  endif()
else()
  message(STATUS
    "CUDA support disabled (GPT2_ENABLE_CUDA=OFF). Building host-only targets.")
endif()

if(NOT MSVC)
  # -Wpedantic stays on host C++. NVCC inserts #line directives that GCC's
  # pedantic mode warns about, so those flags are not forwarded to CUDA.
  add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-Wpedantic>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wextra>
  )
endif()

# The smoke kernel stays on gpt2_smoke. Phase 2 kernels are in this library
# and are device-linked when CUDA is enabled.
set(GPT2_SOURCES
  src/config.cpp
  src/tensor.cpp
  src/parallel_context.cpp
  src/kv_cache.cpp
  src/weights.cpp
  src/weight_loader.cpp
  src/attention.cpp
  src/feed_forward.cpp
  src/transformer_block.cpp
  src/model.cpp
  src/forward_workspace.cpp
  src/inference_engine.cpp
  src/shard.cpp
  src/tensor_parallel.cpp
  src/nvtx.cpp
  src/device_info.cpp
  src/ops_cpu.cpp
)

if(GPT2_ENABLE_CUDA)
  list(APPEND GPT2_SOURCES
    kernels/embedding.cu
    kernels/layer_norm.cu
    kernels/softmax.cu
    kernels/gelu.cu
    kernels/sampling.cu
    kernels/elementwise.cu
    kernels/cublas_gemm.cu
    kernels/layout.cu
  )
else()
  list(APPEND GPT2_SOURCES src/ops_cuda_stub.cpp)
endif()

add_library(gpt2 STATIC ${GPT2_SOURCES})
target_include_directories(gpt2 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(gpt2 PUBLIC cxx_std_17)
# GCC 8, including VALAR's 8.5.0, keeps std::filesystem in a separate library.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_LESS 9.0)
  target_link_libraries(gpt2 PUBLIC stdc++fs)
endif()

if(GPT2_ENABLE_CUDA)
  target_link_libraries(gpt2 PUBLIC CUDA::cudart CUDA::cublas)
  target_compile_definitions(gpt2 PUBLIC GPT2_HAS_CUDA=1)
  # Device-link the static library so kernels survive into host executables.
  set_target_properties(gpt2 PROPERTIES CUDA_RESOLVE_DEVICE_SYMBOLS ON)
  target_include_directories(gpt2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
endif()

if(GPT2_ENABLE_NCCL)
  set(NCCL_ROOT "" CACHE PATH "NCCL install prefix. NCCL_ROOT or NCCL_HOME may be set instead.")
  find_path(NCCL_INCLUDE_DIR NAMES nccl.h
    HINTS
      ${NCCL_ROOT}
      $ENV{NCCL_ROOT}
      $ENV{NCCL_HOME}
      ${CUDAToolkit_ROOT}
      ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES include)
  find_library(NCCL_LIBRARY NAMES nccl
    HINTS
      ${NCCL_ROOT}
      $ENV{NCCL_ROOT}
      $ENV{NCCL_HOME}
      ${CUDAToolkit_LIBRARY_DIR}
    PATH_SUFFIXES lib lib64)
  if(NOT NCCL_INCLUDE_DIR OR NOT NCCL_LIBRARY)
    message(FATAL_ERROR
      "GPT2_ENABLE_NCCL=ON but NCCL was not found.\n"
      "Load the cluster module that provides NCCL, or pass -DNCCL_ROOT=/path.\n"
      "NCCL_ROOT and NCCL_HOME are also read from the environment.\n"
      "On VALAR the prefix is /opt/ohpc/pub/libs/nccl/2.28.9-cuda12.9.\n"
      "This project does not install NCCL.\n"
      "Single-GPU work does not need NCCL: leave GPT2_ENABLE_NCCL=OFF.")
  endif()
  target_include_directories(gpt2 PUBLIC ${NCCL_INCLUDE_DIR})
  target_link_libraries(gpt2 PUBLIC ${NCCL_LIBRARY})
  target_compile_definitions(gpt2 PUBLIC GPT2_HAS_NCCL=1)
  message(STATUS "NCCL include: ${NCCL_INCLUDE_DIR}")
  message(STATUS "NCCL library: ${NCCL_LIBRARY}")
endif()

if(GPT2_ENABLE_NVTX)
  if(NOT GPT2_ENABLE_CUDA)
    message(STATUS "NVTX requested without CUDA. Ranges stay empty.")
  else()
    find_path(NVTX_INCLUDE_DIR NAMES nvtx3/nvToolsExt.h nvToolsExt.h
      HINTS ${CUDAToolkit_INCLUDE_DIRS} ${CUDAToolkit_ROOT}
      PATH_SUFFIXES include)
    if(NOT NVTX_INCLUDE_DIR)
      message(WARNING
        "GPT2_ENABLE_NVTX=ON but nvToolsExt.h was not found. Continuing without NVTX.")
    else()
      target_include_directories(gpt2 PUBLIC ${NVTX_INCLUDE_DIR})
      target_compile_definitions(gpt2 PUBLIC GPT2_HAS_NVTX=1)
      find_library(NVTX_LIBRARY NAMES nvToolsExt
        HINTS ${CUDAToolkit_LIBRARY_DIR} ${CUDAToolkit_ROOT}
        PATH_SUFFIXES lib lib64)
      if(NVTX_LIBRARY)
        target_link_libraries(gpt2 PUBLIC ${NVTX_LIBRARY})
      endif()
      message(STATUS "NVTX include: ${NVTX_INCLUDE_DIR}")
    endif()
  endif()
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_executable(gpt2_info src/main.cpp)
target_link_libraries(gpt2_info PRIVATE gpt2)

add_executable(gpt2_check_weights src/check_weights.cpp)
target_link_libraries(gpt2_check_weights PRIVATE gpt2)

add_executable(gpt2_forward src/forward_main.cpp)
target_link_libraries(gpt2_forward PRIVATE gpt2)

add_executable(gpt2_generate src/generate_main.cpp)
target_link_libraries(gpt2_generate PRIVATE gpt2)

add_executable(gpt2_validate_generation src/validate_generation.cpp src/generation_reference.cpp)
target_link_libraries(gpt2_validate_generation PRIVATE gpt2)

enable_testing()
add_subdirectory(tests)
add_subdirectory(benchmarks)

message(STATUS "comp429_gpt2")
message(STATUS "  CUDA: ${GPT2_ENABLE_CUDA}")
message(STATUS "  NCCL: ${GPT2_ENABLE_NCCL}")
message(STATUS "  NVTX: ${GPT2_ENABLE_NVTX}")
if(GPT2_ENABLE_CUDA)
  message(STATUS "  CUDA compiler: ${CMAKE_CUDA_COMPILER}")
  message(STATUS "  CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

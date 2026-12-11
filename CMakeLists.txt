cmake_minimum_required(VERSION 3.18)
project(TransformerAttentionCuda VERSION 0.1.0 LANGUAGES CXX)

# ------------------------------------------------------------------------------
#  Options
#    -DATTN_ENABLE_CUDA=AUTO|ON|OFF   AUTO (défaut) : active CUDA si nvcc est trouvé
#    -DATTN_ENABLE_OPENMP=ON|OFF
#    -DATTN_BUILD_TESTS=ON|OFF   -DATTN_BUILD_BENCHMARKS=ON|OFF
#    -DCMAKE_CUDA_ARCHITECTURES=86    (comme dans les TP ; sinon "native" si CMake >= 3.24, "all-major" si >= 3.23)
#    -DATTN_CUDA_DEBUG_SYNC=ON        cudaDeviceSynchronize() après chaque lancement (debug)
# ------------------------------------------------------------------------------
set(ATTN_ENABLE_CUDA "AUTO" CACHE STRING "Backend CUDA : AUTO, ON ou OFF")
set_property(CACHE ATTN_ENABLE_CUDA PROPERTY STRINGS AUTO ON OFF)
option(ATTN_ENABLE_OPENMP "Active OpenMP pour la version CPU parallèle" ON)
option(ATTN_BUILD_TESTS "Compile les tests" ON)
option(ATTN_BUILD_BENCHMARKS "Compile les benchmarks" ON)
option(ATTN_V4_USE_V1_MATMUL "v4 utilise les produits matriciels de v1 (développement en parallèle, voir docs/08)" OFF)
option(ATTN_CUDA_DEBUG_SYNC "Synchronise après chaque lancement de kernel (debug)" OFF)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.24)
  set(_attn_default_arch "native")
elseif(CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
  set(_attn_default_arch "all-major")
else()
  set(_attn_default_arch "70;75;80;86;89")
endif()
option(ATTN_FAST_MATH "Compile les kernels avec --use_fast_math (étude de précision, OFF par défaut)" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Type de build" FORCE)
endif()
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ------------------------------------------------------------------------------
#  Détection CUDA (optionnelle : la partie CPU compile toujours sans CUDA)
# ------------------------------------------------------------------------------
set(ATTN_WITH_CUDA OFF)
if(NOT ATTN_ENABLE_CUDA STREQUAL "OFF")
  include(CheckLanguage)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)   # avant enable_language ; -DCMAKE_CUDA_ARCHITECTURES=<cc> prioritaire
    set(CMAKE_CUDA_ARCHITECTURES "${_attn_default_arch}")
  endif()
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    set(CMAKE_CUDA_STANDARD 17)
    set(ATTN_WITH_CUDA ON)
  elseif(ATTN_ENABLE_CUDA STREQUAL "ON")
    message(FATAL_ERROR "ATTN_ENABLE_CUDA=ON mais nvcc est introuvable (installer le CUDA Toolkit ou "
                        "définir CUDACXX=/usr/local/cuda/bin/nvcc).")
  else()
    message(STATUS "CUDA non trouvé : compilation CPU uniquement (ATTN_ENABLE_CUDA=AUTO).")
  endif()
endif()

if(ATTN_ENABLE_OPENMP)
  find_package(OpenMP COMPONENTS CXX)
  if(NOT OpenMP_CXX_FOUND)
    message(STATUS "OpenMP non trouvé : cpu_omp s'exécutera sans parallélisme.")
  endif()
endif()

# ------------------------------------------------------------------------------
#  Bibliothèque principale « attn » : code commun + CPU (+ CUDA si disponible)
# ------------------------------------------------------------------------------
add_library(attn STATIC
  src/common/common.cpp
  src/common/matrix.cpp
  src/common/verify.cpp
  src/common/reference.cpp
  src/common/registry.cpp
  src/cpu/attention_cpu.cpp
)
target_include_directories(attn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(attn PUBLIC cxx_std_17)
target_compile_options(attn PRIVATE $<$<COMPILE_LANGUAGE:CXX>:$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-Wall -Wextra -Wpedantic>>)
if(OpenMP_CXX_FOUND)
  target_link_libraries(attn PUBLIC OpenMP::OpenMP_CXX)
endif()

if(ATTN_WITH_CUDA)
  target_sources(attn PRIVATE
    src/cuda/cuda_device.cu
    src/cuda/cuda_runner.cu
    src/cuda/v1_baseline/v1_baseline.cu
    src/cuda/v2_coalesced/v2_coalesced.cu
    src/cuda/v3_shared_tiled/v3_shared_tiled.cu
    src/cuda/v3_shared_padded/v3_shared_padded.cu
    src/cuda/v4_softmax_reduction/v4_softmax_reduction.cu
    src/cuda/v5_fused/v5_fused.cu
  )
  set_target_properties(attn PROPERTIES CUDA_SEPARABLE_COMPILATION OFF CUDA_STANDARD 17)
  target_compile_definitions(attn PUBLIC ATTN_WITH_CUDA=1)
  target_compile_options(attn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --expt-relaxed-constexpr>)
  if(ATTN_FAST_MATH)
    target_compile_options(attn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math>)
  endif()
  if(ATTN_V4_USE_V1_MATMUL)
    target_compile_definitions(attn PRIVATE ATTN_V4_USE_V1_MATMUL=1)
  endif()
  if(ATTN_CUDA_DEBUG_SYNC)
    target_compile_definitions(attn PRIVATE ATTN_CUDA_DEBUG_SYNC=1)
  endif()
  target_link_libraries(attn PUBLIC CUDA::cudart)
else()
  target_sources(attn PRIVATE src/cuda_stub/cuda_stubs.cpp)
endif()

# ------------------------------------------------------------------------------
#  Benchmarks
# ------------------------------------------------------------------------------
if(ATTN_BUILD_BENCHMARKS)
  add_executable(bench_attention benchmarks/bench_attention.cpp)
  target_link_libraries(bench_attention PRIVATE attn)
endif()

# Programme autonome (comme dans les TP) : identité du GPU et pics théoriques
if(ATTN_WITH_CUDA)
  add_executable(device_query src/cuda/device_query.cu)
  target_link_libraries(device_query PRIVATE attn)
  target_compile_options(device_query PRIVATE -lineinfo)
endif()

# ------------------------------------------------------------------------------
#  Tests  (code de sortie 77 = SKIP : fonctionnalité pas encore implémentée)
# ------------------------------------------------------------------------------
if(ATTN_BUILD_TESTS)
  enable_testing()
  function(attn_add_test name source labels)
    add_executable(${name} ${source})
    target_link_libraries(${name} PRIVATE attn)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME ${name} COMMAND ${name})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS "${labels}")
  endfunction()

  attn_add_test(test_common tests/test_common.cpp "functional")
  attn_add_test(test_reference_oracle tests/test_reference_oracle.cpp "functional")
  attn_add_test(test_cpu_attention tests/test_cpu_attention.cpp "step1;cpu")
  if(ATTN_WITH_CUDA)
    attn_add_test(test_cuda_attention tests/test_cuda_attention.cu "cuda;step2-5")
  endif()
endif()

# ------------------------------------------------------------------------------
message(STATUS "───────── Configuration ─────────")
message(STATUS " Build type : ${CMAKE_BUILD_TYPE}")
message(STATUS " CUDA       : ${ATTN_WITH_CUDA}")
message(STATUS " OpenMP     : ${OpenMP_CXX_FOUND}")
message(STATUS " Tests      : ${ATTN_BUILD_TESTS}   Benchmarks : ${ATTN_BUILD_BENCHMARKS}")
message(STATUS "─────────────────────────────────")

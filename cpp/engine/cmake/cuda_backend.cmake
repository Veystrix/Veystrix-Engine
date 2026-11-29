# Veystrix Linux/WSL2 CUDA Backend CMake Configuration
# Included from cpp/engine/CMakeLists.txt when VEYSTRIX_BACKEND=cuda.

enable_language(CUDA)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
  if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;120" CACHE STRING "Target CUDA SMs" FORCE)
  else()
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90" CACHE STRING "Target CUDA SMs" FORCE)
  endif()
endif()
message(STATUS "Veystrix CUDA backend: architectures=${CMAKE_CUDA_ARCHITECTURES}, CUDA=${CMAKE_CUDA_COMPILER_VERSION}")

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# Optional liblz4 for VXKV2 compressed snapshots on Linux
find_path(LZ4_INCLUDE_DIR NAMES lz4.h)
find_library(LZ4_LIBRARY NAMES lz4)
if(LZ4_INCLUDE_DIR AND LZ4_LIBRARY)
  message(STATUS "Found liblz4: ${LZ4_LIBRARY} (${LZ4_INCLUDE_DIR})")
  set(VEYSTRIX_LZ4_FOUND TRUE)
else()
  message(WARNING "liblz4 not found; VXKV2 snapshots on Linux will use uncompressed None codec")
  set(VEYSTRIX_LZ4_FOUND FALSE)
endif()

# CPU SIMD flags for host-RAM cold expert execution (x86_64)
set(VEYSTRIX_CPU_SIMD_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  include(CheckCXXCompilerFlag)
  check_cxx_compiler_flag("-mavx2" COMPILER_HAS_AVX2)
  check_cxx_compiler_flag("-mfma" COMPILER_HAS_FMA)
  if(COMPILER_HAS_AVX2)
    list(APPEND VEYSTRIX_CPU_SIMD_FLAGS -mavx2)
  endif()
  if(COMPILER_HAS_FMA)
    list(APPEND VEYSTRIX_CPU_SIMD_FLAGS -mfma)
  endif()
endif()

# Shared MLX-free utility library
add_library(veystrix_generic_utils STATIC
  src/generic/json_lite.cpp
  src/generic/st_index.cpp
  src/generic/kv_snapshot_store.cpp
)
target_compile_definitions(veystrix_generic_utils PUBLIC VEYSTRIX_NO_MLX=1)
target_include_directories(veystrix_generic_utils PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
)
target_link_libraries(veystrix_generic_utils PUBLIC Threads::Threads)
if(VEYSTRIX_LZ4_FOUND)
  target_compile_definitions(veystrix_generic_utils PUBLIC VEYSTRIX_HAVE_LZ4=1)
  target_include_directories(veystrix_generic_utils PUBLIC ${LZ4_INCLUDE_DIR})
  target_link_libraries(veystrix_generic_utils PUBLIC ${LZ4_LIBRARY})
endif()

# Core CUDA backend library
add_library(veystrix_cuda STATIC
  src/cuda/cuda_context.cpp
  src/cuda/vram_slab.cpp
  src/cuda/weight_loader.cpp
  src/cuda/expert_cache.cpp
  src/cuda/kv_store_cuda.cpp
  src/cuda/layer_graph.cpp
  src/cuda/dspark_cuda.cpp
  src/cuda/generic_model_cuda.cpp
  src/cuda/kernels/norm_rope.cu
  src/cuda/kernels/quant_gemv.cu
  src/cuda/kernels/kv_attn_sparse.cu
  src/cuda/kernels/inkling_ops.cu
  src/cuda/kernels/moe_dispatch.cu
)
target_include_directories(veystrix_cuda PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/src
  ${CMAKE_CURRENT_SOURCE_DIR}/capi
)
target_compile_definitions(veystrix_cuda PUBLIC VEYSTRIX_NO_MLX=1 VEYSTRIX_CUDA_BACKEND=1)
target_compile_options(veystrix_cuda PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:${VEYSTRIX_CPU_SIMD_FLAGS}>
  $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -lineinfo>
)
target_link_libraries(veystrix_cuda PUBLIC
  veystrix_generic_utils
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
)

# Narrow C ABI shared library (libveystrix_c.so)
option(VEYSTRIX_BUILD_CAPI "Build the narrow C ABI shared library" ON)
if(VEYSTRIX_BUILD_CAPI)
  add_library(veystrix_c SHARED
    src/cuda/cuda_runtime_capi.cpp
  )
  target_compile_definitions(veystrix_c PRIVATE VEYSTRIX_CAPI_LIVE=1 VEYSTRIX_C_BUILD=1)
  target_include_directories(veystrix_c PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/capi
    ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_link_libraries(veystrix_c PRIVATE veystrix_cuda)
  target_compile_options(veystrix_c PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fvisibility=hidden -fvisibility-inlines-hidden>
  )
  set_target_properties(veystrix_c PROPERTIES
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    OUTPUT_NAME "veystrix_c"
  )
endif()

# Unit tests
enable_testing()

add_executable(test_kv_snapshot_store tests/test_kv_snapshot_store.cpp)
target_link_libraries(test_kv_snapshot_store PRIVATE veystrix_generic_utils)
add_test(NAME kv_snapshot_store COMMAND test_kv_snapshot_store)

add_executable(test_cpp_profile tests/test_cpp_profile.cpp)
target_include_directories(test_cpp_profile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
add_test(NAME cpp_profile COMMAND test_cpp_profile)

add_executable(test_cuda_backend tests/test_cuda_backend.cpp)
target_link_libraries(test_cuda_backend PRIVATE veystrix_cuda ${CMAKE_DL_LIBS})
if(TARGET veystrix_c)
  add_dependencies(test_cuda_backend veystrix_c)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME capi_dlopen
      COMMAND ${Python3_EXECUTABLE} -c
      "import ctypes, os; os.environ['VEYSTRIX_C_CPP_FAKE']='1'; lib=ctypes.CDLL('./libveystrix_c.so'); assert lib.vx_abi_version()==2; lib.vx_mode.restype=ctypes.c_char_p; assert lib.vx_mode()==b'fake'; print('[PASS] capi_dlopen (Python ctypes ABI v2)')"
    )
  endif()
endif()
add_test(NAME cuda_backend COMMAND test_cuda_backend)

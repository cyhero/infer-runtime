cmake_minimum_required(VERSION 3.20)
project(infer_runtime VERSION 0.8.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(INFER_ENABLE_NATIVE_SIMD "Enable -march=native SIMD optimizations" ON)
option(INFER_BUILD_PYTHON "Build pybind11 Python bindings if pybind11 is available" ON)

add_library(infer_core STATIC
    cpp/src/memory_pool.cpp
    cpp/src/http_parser.cpp
    cpp/src/json_request.cpp
    cpp/src/kv_cache.cpp
    cpp/src/quant_kernels.cpp
    cpp/src/scheduler.cpp
    cpp/src/gguf_loader.cpp
    cpp/src/safetensors_loader.cpp
    cpp/src/tokenizer.cpp
    cpp/src/llama_model.cpp
    cpp/src/op_profile.cpp
    cpp/src/sampling.cpp
)
target_include_directories(infer_core PUBLIC cpp/include)
target_compile_options(infer_core PRIVATE -Wall -Wextra -Wpedantic)
if(INFER_ENABLE_NATIVE_SIMD AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
    target_compile_options(infer_core PRIVATE -march=native)
endif()
set_target_properties(infer_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

find_package(Threads REQUIRED)
target_link_libraries(infer_core PUBLIC Threads::Threads)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(infer_server_lib STATIC cpp/src/server.cpp cpp/src/server_uring.cpp)
    target_include_directories(infer_server_lib PUBLIC cpp/include)
    target_compile_options(infer_server_lib PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(infer_server_lib PUBLIC infer_core)
    # io_uring backend uses liburing (headers + thin syscall wrappers).
    find_path(LIBURING_INCLUDE_DIR liburing.h)
    find_library(LIBURING_LIBRARY uring)
    if(LIBURING_INCLUDE_DIR AND LIBURING_LIBRARY)
        target_include_directories(infer_server_lib PRIVATE ${LIBURING_INCLUDE_DIR})
        target_link_libraries(infer_server_lib PUBLIC ${LIBURING_LIBRARY})
        message(STATUS "io_uring backend: using liburing (${LIBURING_LIBRARY})")
    else()
        message(FATAL_ERROR "liburing not found: install liburing-dev (apt-get install liburing-dev)")
    endif()

    add_executable(infer_server cpp/src/main.cpp)
    target_compile_options(infer_server PRIVATE -Wall -Wextra -Wpedantic)
    target_link_libraries(infer_server PRIVATE infer_server_lib)
endif()

add_executable(test_engine cpp/tests/test_engine.cpp cpp/tests/test_adversarial.cpp cpp/tests/test_model_loader.cpp cpp/tests/test_phase4.cpp cpp/tests/test_phase6.cpp cpp/tests/test_phase7.cpp cpp/tests/test_phase9.cpp)
target_compile_options(test_engine PRIVATE -Wall -Wextra -Wpedantic)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(test_engine PRIVATE infer_server_lib)
else()
    target_link_libraries(test_engine PRIVATE infer_core)
endif()

add_executable(bench_engine cpp/bench/bench_engine.cpp)
target_compile_options(bench_engine PRIVATE -Wall -Wextra -Wpedantic)
if(INFER_ENABLE_NATIVE_SIMD AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
    target_compile_options(bench_engine PRIVATE -march=native)
endif()
target_link_libraries(bench_engine PRIVATE infer_core)

add_executable(bench_real_model cpp/bench/bench_real_model.cpp)
target_compile_options(bench_real_model PRIVATE -Wall -Wextra -Wpedantic)
if(INFER_ENABLE_NATIVE_SIMD AND NOT CMAKE_CXX_FLAGS MATCHES "fsanitize")
    target_compile_options(bench_real_model PRIVATE -march=native)
endif()
target_link_libraries(bench_real_model PRIVATE infer_core)

if(INFER_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(pybind11 CONFIG QUIET)
    if(pybind11_FOUND)
        pybind11_add_module(infer_runtime python/bindings.cpp)
        target_link_libraries(infer_runtime PRIVATE infer_core)
        target_compile_options(infer_runtime PRIVATE -Wall -Wextra)
        message(STATUS "Building pybind11 module: infer_runtime")
    else()
        message(STATUS "pybind11 not found; skipping Python bindings")
    endif()
endif()

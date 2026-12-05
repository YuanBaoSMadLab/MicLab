cmake_minimum_required(VERSION 3.20)
project(meanvc2_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ONNXRUNTIME_ROOT "E:/CV/onnxruntime-cuda13" CACHE PATH "ONNX Runtime package root")
set(MVC_PYTHON "python" CACHE STRING "Python executable used for key generation")
option(MVC_DML "Build the DirectML (universal Windows GPU) variant" OFF)

if(NOT EXISTS "${CMAKE_SOURCE_DIR}/src/embedded_keys.h")
    execute_process(
        COMMAND ${MVC_PYTHON} "${CMAKE_SOURCE_DIR}/tools/gen_keys.py" --root "${CMAKE_SOURCE_DIR}"
        RESULT_VARIABLE _gen_result)
    if(NOT _gen_result EQUAL 0)
        message(FATAL_ERROR "src/embedded_keys.h missing; run: python tools/gen_keys.py")
    endif()
endif()

add_library(mvc_core STATIC
    src/ort_util.cpp
    src/wav.cpp
    src/models.cpp
    src/streaming.cpp
    src/crypto.cpp
    src/voice.cpp
)
if(NOT MVC_DML)
    target_sources(mvc_core PRIVATE src/cuda_graph.cpp)
else()
    target_sources(mvc_core PRIVATE src/cuda_graph_stub.cpp)
endif()

target_include_directories(mvc_core PUBLIC
    "${CMAKE_SOURCE_DIR}/include"
    "${CMAKE_SOURCE_DIR}/src"
    "${ONNXRUNTIME_ROOT}/include"
)
target_link_libraries(mvc_core PUBLIC
    "${ONNXRUNTIME_ROOT}/lib/onnxruntime.lib"
    bcrypt.lib
)
target_compile_definitions(mvc_core PUBLIC
    NOMINMAX
    WIN32_LEAN_AND_MEAN
    _CRT_SECURE_NO_WARNINGS
)
if(MVC_DML)
    target_compile_definitions(mvc_core PUBLIC MVC_DML=1)
endif()
if(MSVC)
    target_compile_options(mvc_core PUBLIC /utf-8 /W3)
endif()

add_executable(meanvc_cli src/cli.cpp)
target_link_libraries(meanvc_cli PRIVATE mvc_core)

add_library(meanvc SHARED src/c_api.cpp)
target_link_libraries(meanvc PRIVATE mvc_core)
set_target_properties(meanvc PROPERTIES OUTPUT_NAME "meanvc" PREFIX "")

add_executable(vocos_graph_bench src/vocos_graph_bench.cpp)
target_link_libraries(vocos_graph_bench PRIVATE mvc_core)

foreach(_tgt meanvc_cli meanvc)
    add_custom_command(TARGET ${_tgt} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
            "$<TARGET_FILE_DIR:${_tgt}>/onnxruntime.dll"
    )
    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll")
        add_custom_command(TARGET ${_tgt} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_shared.dll"
                "$<TARGET_FILE_DIR:${_tgt}>/onnxruntime_providers_shared.dll"
        )
    endif()
    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_cuda.dll")
        add_custom_command(TARGET ${_tgt} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${ONNXRUNTIME_ROOT}/lib/onnxruntime_providers_cuda.dll"
                "$<TARGET_FILE_DIR:${_tgt}>/onnxruntime_providers_cuda.dll"
        )
    endif()
endforeach()

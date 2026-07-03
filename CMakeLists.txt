cmake_minimum_required(VERSION 3.20)

project(Qwen3_TTS_ncnn LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

include(cmake/Dependencies.cmake)

function(qwen3_tts_apply_common_options target)
    target_include_directories(
        ${target}
        PRIVATE
            "${CMAKE_CURRENT_SOURCE_DIR}/src"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples"
    )

    if (MSVC)
        target_compile_definitions(${target} PRIVATE NOMINMAX)
        target_compile_options(${target} PRIVATE /utf-8)
    endif()

    if (MINGW)
        target_link_libraries(${target} PRIVATE user32 gdi32 shell32)
    elseif (WIN32)
        target_link_libraries(${target} PRIVATE shell32)
    endif()
endfunction()

add_library(qwen3_tts_runtime STATIC
    src/audio_wav.cpp
    src/qwen3_tts_runtime.cpp
    src/utils/tokenizer/bpe_tokenizer.cpp
)
target_include_directories(qwen3_tts_runtime PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(
    qwen3_tts_runtime
    PUBLIC
        ${NCNN_TARGET}
        ${NLOHMANN_JSON_TARGET}
)
qwen3_tts_apply_common_options(qwen3_tts_runtime)

add_executable(qwen3_tts_ncnn
    examples/qwen3_tts/qwen3_tts_main.cpp
)
target_link_libraries(qwen3_tts_ncnn PRIVATE qwen3_tts_runtime ${NCNN_TARGET} ${NLOHMANN_JSON_TARGET})
qwen3_tts_apply_common_options(qwen3_tts_ncnn)

add_executable(llm_ncnn_run
    examples/llm_ncnn_run/tts_only_main.cpp
    examples/llm_ncnn_run/options.cpp
    examples/llm_ncnn_run/qwen3_tts_runner.cpp
    examples/llm_ncnn_run/util.cpp
)
target_link_libraries(llm_ncnn_run PRIVATE qwen3_tts_runtime ${NCNN_TARGET} ${NLOHMANN_JSON_TARGET})
qwen3_tts_apply_common_options(llm_ncnn_run)

add_custom_target(qwen3_tts DEPENDS qwen3_tts_ncnn llm_ncnn_run)

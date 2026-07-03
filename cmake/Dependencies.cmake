set(NCNN_TARGET "")
set(NLOHMANN_JSON_TARGET "")

set(_ncnn_package_dir "")
set(_ncnn_source_root "")
set(_ncnn_package_broken OFF)

function(_ncnn_llm_capture_source_root candidate)
    if (NOT candidate)
        return()
    endif()

    if (EXISTS "${candidate}/CMakeLists.txt" AND EXISTS "${candidate}/src/CMakeLists.txt")
        set(_ncnn_source_root "${candidate}" PARENT_SCOPE)
    endif()
endfunction()

function(_ncnn_llm_capture_source_root_from_package package_dir)
    if (NOT package_dir)
        return()
    endif()

    get_filename_component(_pkg_parent "${package_dir}" DIRECTORY)
    get_filename_component(_pkg_grandparent "${_pkg_parent}" DIRECTORY)

    _ncnn_llm_capture_source_root("${_pkg_parent}")
    if (NOT _ncnn_source_root)
        _ncnn_llm_capture_source_root("${_pkg_grandparent}")
    endif()

    if (_ncnn_source_root)
        set(_ncnn_source_root "${_ncnn_source_root}" PARENT_SCOPE)
    endif()
endfunction()

if (DEFINED NCNN_DIR)
    set(_ncnn_user_dir "${NCNN_DIR}")
    _ncnn_llm_capture_source_root("${_ncnn_user_dir}")

    if (EXISTS "${_ncnn_user_dir}/ncnnConfig.cmake")
        set(_ncnn_package_dir "${_ncnn_user_dir}")
    elseif (EXISTS "${_ncnn_user_dir}/src/ncnnConfig.cmake")
        set(_ncnn_package_dir "${_ncnn_user_dir}/src")
    elseif (EXISTS "${_ncnn_user_dir}/build/src/ncnnConfig.cmake")
        set(_ncnn_package_dir "${_ncnn_user_dir}/build/src")
    endif()
endif()

if (DEFINED ncnn_DIR)
    set(_ncnn_package_dir "${ncnn_DIR}")
endif()

if (_ncnn_package_dir)
    _ncnn_llm_capture_source_root_from_package("${_ncnn_package_dir}")
endif()

if (_ncnn_package_dir AND EXISTS "${_ncnn_package_dir}/ncnnConfig.cmake" AND NOT EXISTS "${_ncnn_package_dir}/ncnn.cmake")
    set(_ncnn_package_broken ON)

    if (_ncnn_source_root)
        message(STATUS
            "Ignoring incomplete ncnn package at ${_ncnn_package_dir} "
            "because ncnn.cmake is missing; falling back to source tree ${_ncnn_source_root}"
        )
    endif()
endif()

if (_ncnn_source_root AND NOT TARGET ncnn AND NOT TARGET ncnn::ncnn)
    set(NCNN_SHARED_LIB OFF CACHE BOOL "Build ncnn as a static library" FORCE)
    set(NCNN_BUILD_TESTS OFF CACHE BOOL "Disable ncnn self tests in embedded builds" FORCE)
    set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "Disable ncnn benchmark targets in embedded builds" FORCE)
    set(NCNN_BUILD_TOOLS OFF CACHE BOOL "Disable ncnn tools in embedded builds" FORCE)
    set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "Disable ncnn examples in embedded builds" FORCE)
    set(NCNN_PYTHON OFF CACHE BOOL "Disable ncnn python bindings in embedded builds" FORCE)
    if (NOT DEFINED NCNN_VULKAN)
        set(NCNN_VULKAN OFF CACHE BOOL "Enable Vulkan support for embedded ncnn builds" FORCE)
    endif()

    add_subdirectory("${_ncnn_source_root}" "${CMAKE_BINARY_DIR}/_deps/ncnn" EXCLUDE_FROM_ALL)
endif()

if (_ncnn_package_dir AND NOT _ncnn_package_broken)
    set(ncnn_DIR "${_ncnn_package_dir}" CACHE PATH "Path to ncnn CMake package" FORCE)
endif()

if (NOT TARGET ncnn AND NOT TARGET ncnn::ncnn AND _ncnn_package_dir AND NOT _ncnn_package_broken)
    find_package(ncnn QUIET CONFIG)
endif()

if (TARGET ncnn::ncnn)
    set(NCNN_TARGET ncnn::ncnn)
elseif (TARGET ncnn)
    set(NCNN_TARGET ncnn)
else()
    message(FATAL_ERROR
"Could not find ncnn for this build.

Supported inputs:
  -DNCNN_DIR=/path/to/ncnn            (recommended: ncnn source tree root)
  -Dncnn_DIR=/path/to/ncnn/package    (installed package directory containing ncnnConfig.cmake + ncnn.cmake)

Note:
  Build-tree package paths such as /path/to/ncnn/build/src
  may contain ncnnConfig.cmake but still be incomplete if ncnn.cmake was not generated
  next to it. In that case, point NCNN_DIR at the ncnn source root instead.
")
endif()

if (DEFINED NLOHMANN_JSON_DIR AND NOT DEFINED nlohmann_json_DIR)
    set(nlohmann_json_DIR "${NLOHMANN_JSON_DIR}" CACHE PATH "Path to nlohmann_json CMake package" FORCE)
endif()

find_package(nlohmann_json QUIET CONFIG)

if (TARGET nlohmann_json::nlohmann_json)
    set(NLOHMANN_JSON_TARGET nlohmann_json::nlohmann_json)
elseif (TARGET nlohmann_json)
    set(NLOHMANN_JSON_TARGET nlohmann_json)
else()
    find_path(
        NLOHMANN_JSON_INCLUDE_DIR
        NAMES nlohmann/json.hpp
        HINTS
            "${NLOHMANN_JSON_INCLUDE_DIR}"
        PATH_SUFFIXES
            include
    )

    if (NLOHMANN_JSON_INCLUDE_DIR)
        add_library(nlohmann_json INTERFACE)
        target_include_directories(nlohmann_json INTERFACE "${NLOHMANN_JSON_INCLUDE_DIR}")
        add_library(nlohmann_json::nlohmann_json ALIAS nlohmann_json)
        set(NLOHMANN_JSON_TARGET nlohmann_json::nlohmann_json)
    else()
        message(FATAL_ERROR
"Could not find nlohmann_json.

Supported inputs:
  -Dnlohmann_json_DIR=/path/to/nlohmann_json/package
  -DNLOHMANN_JSON_INCLUDE_DIR=/path/to/include

If using vcpkg:
  vcpkg install nlohmann-json
")
    endif()
endif()

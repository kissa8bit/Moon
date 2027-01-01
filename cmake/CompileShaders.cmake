# cmake/CompileShaders.cmake
# Shader compilation helpers for the Moon engine.
#
# Requires:
#   cmake_minimum_required(VERSION 3.20)   — for DEPFILE support on all generators
#   find_package(Vulkan REQUIRED)          — provides Vulkan_GLSLC_EXECUTABLE
#   find_package(Python3 REQUIRED)         — needed when MOON_SHADER_EMBED=ON
#
# Options (set before including this file):
#   MOON_SHADER_EMBED  — OFF (default): load SPIR-V from disk at runtime
#                        ON:            embed SPIR-V as C arrays into the binary

# ---------------------------------------------------------------------------
# moon_compile_shaders(TARGET SHADER_SOURCE_DIR SPV_SUBDIR)
#
#   TARGET            — CMake target to attach shader compilation to
#   SHADER_SOURCE_DIR — root shader directory; immediate subdirs (except __*)
#                       are scanned for .vert / .frag / .comp files
#   SPV_SUBDIR        — output subdirectory under ${CMAKE_BINARY_DIR}/spv/
#                       e.g. "deferredGraphics" or "workflows"
#
# An application compiles its own shaders by it too. They include those of the
# engine from core/, as the C++ does:
#   #include "deferredGraphics/shaders/base/gbuffer.glsl"
#
# SPV files are written to:
#   ${CMAKE_BINARY_DIR}/spv/<SPV_SUBDIR>/<subdir>/<name><Vert|Frag|Comp>.spv
#
# When MOON_SHADER_EMBED=ON they go into the binary as well, under the key
# <subdir>/<name><Vert|Frag|Comp>.spv: it must be unique among all the shaders.
# ---------------------------------------------------------------------------
function(moon_compile_shaders TARGET SHADER_SOURCE_DIR SPV_SUBDIR)

    # Locate glslc (CMake 3.19+ sets Vulkan_GLSLC_EXECUTABLE via find_package)
    if(NOT Vulkan_GLSLC_EXECUTABLE)
        get_filename_component(_vk_bin "${Vulkan_INCLUDE_DIRS}/../../bin" ABSOLUTE)
        find_program(Vulkan_GLSLC_EXECUTABLE NAMES glslc HINTS "${_vk_bin}")
    endif()
    if(NOT Vulkan_GLSLC_EXECUTABLE)
        message(FATAL_ERROR "[Moon] glslc not found. Is the Vulkan SDK installed?")
    endif()

    set(SPV_BASE "${CMAKE_BINARY_DIR}/spv/${SPV_SUBDIR}")
    set(ALL_SPV)

    # CONFIGURE_DEPENDS: a build notices the shaders added and removed since the last configuration
    file(GLOB _SUBDIRS LIST_DIRECTORIES true CONFIGURE_DEPENDS "${SHADER_SOURCE_DIR}/*")
    foreach(_SUBDIR_PATH ${_SUBDIRS})
        if(NOT IS_DIRECTORY "${_SUBDIR_PATH}")
            continue()
        endif()
        get_filename_component(_SUBDIR "${_SUBDIR_PATH}" NAME)
        if(_SUBDIR MATCHES "^__")
            continue()
        endif()

        file(GLOB _SHADERS CONFIGURE_DEPENDS
            "${_SUBDIR_PATH}/*.vert"
            "${_SUBDIR_PATH}/*.frag"
            "${_SUBDIR_PATH}/*.comp"
        )

        foreach(_SHADER ${_SHADERS})
            get_filename_component(_NAME "${_SHADER}" NAME_WLE)   # without the last extension: gltf.anim.vert -> gltf.anim
            get_filename_component(_EXT  "${_SHADER}" LAST_EXT)

            if(_EXT STREQUAL ".vert")
                set(_SUFFIX "Vert")
            elseif(_EXT STREQUAL ".frag")
                set(_SUFFIX "Frag")
            elseif(_EXT STREQUAL ".comp")
                set(_SUFFIX "Comp")
            else()
                continue()
            endif()

            set(_SPV     "${SPV_BASE}/${_SUBDIR}/${_NAME}${_SUFFIX}.spv")
            set(_DEPFILE "${SPV_BASE}/${_SUBDIR}/${_NAME}${_SUFFIX}.d")

            add_custom_command(
                OUTPUT  "${_SPV}"
                COMMAND "${CMAKE_COMMAND}" -E make_directory "${SPV_BASE}/${_SUBDIR}"
                COMMAND "${Vulkan_GLSLC_EXECUTABLE}" -I "${Moon_SOURCE_DIR}/core" "${_SHADER}" -o "${_SPV}" -MD -MF "${_DEPFILE}"
                DEPENDS "${_SHADER}"
                DEPFILE "${_DEPFILE}"
                COMMENT "Compiling ${SPV_SUBDIR}/${_SUBDIR}/${_NAME}${_SUFFIX}.spv"
            )
            list(APPEND ALL_SPV "${_SPV}")
        endforeach()
    endforeach()

    add_custom_target("${TARGET}_compile_shaders" DEPENDS ${ALL_SPV})
    add_dependencies("${TARGET}" "${TARGET}_compile_shaders")

    if(TARGET moon_shaders_embedded)
        set_property(TARGET moon_shaders_embedded APPEND PROPERTY MOON_SPV_FILES ${ALL_SPV})
        add_dependencies(moon_shaders_embedded "${TARGET}_compile_shaders")
    endif()

endfunction()

# ---------------------------------------------------------------------------
# moon_shaders_embedded
#
# With MOON_SHADER_EMBED=ON this target makes, at build time,
# ${CMAKE_BINARY_DIR}/generated/shaders_embedded.h: all the SPIR-V as arrays and
# a lookup by the key. The library utils includes it and depends on the target.
# moon_compile_shaders gives the target its files, at any time while CMake runs,
# after the engine too: the list is read only as the build files are written.
# ---------------------------------------------------------------------------
if(MOON_SHADER_EMBED)
    set(_HEADER "${CMAKE_BINARY_DIR}/generated/shaders_embedded.h")
    set(_SPV_FILES "$<TARGET_PROPERTY:moon_shaders_embedded,MOON_SPV_FILES>")

    add_custom_command(
        OUTPUT  "${_HEADER}"
        COMMAND "${Python3_EXECUTABLE}" "${Moon_SOURCE_DIR}/scripts/spv_to_header.py"
                --output "${_HEADER}" "${_SPV_FILES}"
        DEPENDS "${_SPV_FILES}"
        COMMAND_EXPAND_LISTS
        COMMENT "Generating shaders_embedded.h"
    )
    add_custom_target(moon_shaders_embedded DEPENDS "${_HEADER}")
endif()

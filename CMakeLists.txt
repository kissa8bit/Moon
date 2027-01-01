cmake_minimum_required(VERSION 3.20)

project(Moon LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Vulkan REQUIRED)
find_package(Python3 REQUIRED)

# Moon is built by itself or as a part of a project of applications on it (add_subdirectory), which links the
# target moon (see the end of the file)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(MOON_TOP_LEVEL ON)
else()
    set(MOON_TOP_LEVEL OFF)
endif()
option(MOON_BUILD_TESTS "Build the test applications of the engine (sceneEditor)" ${MOON_TOP_LEVEL})

option(MOON_SHADER_EMBED "Embed compiled SPIR-V shaders into the binary (OFF = load from disk)" OFF)
if(ANDROID)
    # an app of a phone has no folder of its own next to it to read the shaders from
    set(MOON_SHADER_EMBED ON CACHE BOOL "" FORCE)
endif()

include(cmake/CompileShaders.cmake)

set(GLFW_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/glfw)
set(STB_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/stb)
set(GLTF_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/tinygltf)
set(PLY_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/tinyply)
set(OBJ_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/tinyobj)
set(IMGUI_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/imgui)
set(IMGUIZMO_DIR ${CMAKE_CURRENT_SOURCE_DIR}/dependences/libs/imGuIZMO.quat)

add_compile_definitions(MOON_BUILD_PATH="${CMAKE_BINARY_DIR}")
if(MOON_SHADER_EMBED)
    add_compile_definitions(MOON_SHADER_EMBED)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(GLFW_LIB
        $<$<CONFIG:Debug>:${GLFW_DIR}/build/src/Debug/glfw3dll.lib>
        $<$<CONFIG:Release>:${GLFW_DIR}/build/src/Release/glfw3dll.lib>)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(GLFW_LIB ${GLFW_DIR}/build/src/libglfw.so.3.4)
endif()
set(LINK_LIBS ${Vulkan_LIBRARIES} ${GLFW_LIB})
if(ANDROID)
    set(LINK_LIBS ${Vulkan_LIBRARIES} android log)
endif()

message(STATUS "CMAKE_CURRENT_LIST_DIR is ${CMAKE_CURRENT_LIST_DIR}")
add_compile_definitions(ROOT_PATH="${CMAKE_CURRENT_LIST_DIR}")

# What is written by the graphics API: those of utils and the whole of imguiGraphics. Another backend has the same there.
set(BACKEND_DIR ${CMAKE_CURRENT_SOURCE_DIR}/core/backends/vulkan)

add_subdirectory(core/utils)
if(MOON_SHADER_EMBED)
    add_dependencies(utils moon_shaders_embedded)
endif()
add_subdirectory(core/workflows)
add_subdirectory(core/graphicsManager)
add_subdirectory(${BACKEND_DIR}/imguiGraphics)
add_subdirectory(core/interfaces)
add_subdirectory(core/implementations)
add_subdirectory(core/deferredGraphics)
add_subdirectory(core/models)
add_subdirectory(core/transformationals)
add_subdirectory(core/entities)
add_subdirectory(core/math)
if(MOON_BUILD_TESTS AND NOT ANDROID)
    add_subdirectory(tests/sceneEditor)
endif()

# The engine for the applications built on it, here or in a project including Moon: its libraries, what they
# link with and the definitions the applications use. The definitions above are of this folder only.
add_library(moon INTERFACE)
target_link_libraries(moon INTERFACE deferredGraphics models entities transformationals ${LINK_LIBS})
target_compile_definitions(moon INTERFACE
    MOON_BUILD_PATH="${CMAKE_BINARY_DIR}"
    ROOT_PATH="${CMAKE_CURRENT_LIST_DIR}"
    $<$<BOOL:${MOON_SHADER_EMBED}>:MOON_SHADER_EMBED>)
if(NOT ANDROID)
    target_include_directories(moon INTERFACE ${GLFW_DIR}/include/GLFW)
endif()

# the folders of the libraries the engine comes with, for the projects including it
set(MOON_GLFW_DIR ${GLFW_DIR} CACHE INTERNAL "")
set(MOON_STB_DIR ${STB_DIR} CACHE INTERNAL "")
# nlohmann/json, it comes with tinygltf
set(MOON_JSON_DIR ${GLTF_DIR} CACHE INTERNAL "")

# moon_copy_runtime(TARGET): puts the shared libraries the engine needs next to the application
function(moon_copy_runtime TARGET)
    if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
        add_custom_command(
            TARGET ${TARGET} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<$<CONFIG:Debug>:${MOON_GLFW_DIR}/build/src/Debug/glfw3.dll>
            $<$<CONFIG:Release>:${MOON_GLFW_DIR}/build/src/Release/glfw3.dll>
            $<TARGET_FILE_DIR:${TARGET}>
        )
    endif()
endfunction()

option(CUDA_RAY_TRACING "Compile cudaRayTracing and cudaTest" OFF)
if(CUDA_RAY_TRACING)
    add_subdirectory(core/rayTracingGraphics/cudaRayTracing)
    add_subdirectory(core/rayTracingGraphics)
    add_subdirectory(tests/testCuda)
endif()

# Convenience target: cmake --build . --target compile_shaders
if(CUDA_RAY_TRACING)
    add_custom_target(compile_shaders
        DEPENDS deferredGraphics_compile_shaders workflows_compile_shaders implementations_compile_shaders models_compile_shaders rayTracingGraphics_compile_shaders
    )
else()
    add_custom_target(compile_shaders
        DEPENDS deferredGraphics_compile_shaders workflows_compile_shaders implementations_compile_shaders models_compile_shaders
    )
endif()

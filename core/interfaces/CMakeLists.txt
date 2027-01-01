cmake_minimum_required(VERSION 3.14)

set(SOURCES
    light.cpp
    object.cpp
    objectShaders.cpp
    sceneSets.cpp
    workflow.cpp
)

set(HEADERS
    animated.h
    camera.h
    light.h
    medium.h
    model.h
    object.h
    objectShaders.h
    sceneElement.h
    sceneSets.h
    workflow.h
)

set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_library(interfaces STATIC ${SOURCES} ${HEADERS})
target_include_directories(interfaces PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${ROOT_DIR})
target_link_libraries(interfaces PUBLIC math utils)

# those of the engine as a whole; the folders with .glsl files alone have nothing to compile
moon_compile_shaders(interfaces
    "${ROOT_DIR}/shaders"
    "shaders"
)

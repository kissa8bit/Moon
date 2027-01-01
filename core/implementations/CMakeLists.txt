cmake_minimum_required(VERSION 3.14)

set(SOURCES
    lightShaders.cpp
    spotLight.cpp
    pointLight.cpp
    directionalLight.cpp
    baseCamera.cpp
    baseObject.cpp
    skyboxObject.cpp
)

set(HEADERS
    uniformElement.h
    texturedLight.h
    lightShaders.h
    spotLight.h
    pointLight.h
    directionalLight.h
    baseCamera.h
    medium.h
    baseObject.h
    skyboxObject.h
)

set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_library(implementations STATIC ${SOURCES} ${HEADERS})
target_include_directories(implementations PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${ROOT_DIR})
target_link_libraries(implementations PUBLIC math interfaces utils)

moon_compile_shaders(implementations
    "${CMAKE_CURRENT_SOURCE_DIR}/shaders"
    "implementations"
)

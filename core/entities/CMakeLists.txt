cmake_minimum_required(VERSION 3.14)

set(SOURCES
    spotLight.cpp
    pointLight.cpp
    directionalLight.cpp
    baseCamera.cpp
    baseObject.cpp
    skyboxObject.cpp
    primitiveObject.cpp
    symbolsObject.cpp
)

set(HEADERS
    spotLight.h
    pointLight.h
    directionalLight.h
    baseCamera.h
    baseObject.h
    skyboxObject.h
    primitiveObject.h
    symbolsObject.h
)

set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_library(entities STATIC ${SOURCES} ${HEADERS})
target_include_directories(entities PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${ROOT_DIR})
target_link_libraries(entities PUBLIC transformationals math implementations interfaces utils)

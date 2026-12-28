cmake_minimum_required(VERSION 3.14)

set(SOURCES
    graphicsInterface.cpp
    graphicsLayers.cpp
    graphicsManager.cpp
    windowPass.cpp
)

set(HEADERS
    graphicsInterface.h
    graphicsLayers.h
    graphicsManager.h
    windowPass.h
)

set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_library(graphicsManager STATIC ${SOURCES} ${HEADERS})
target_include_directories(graphicsManager PUBLIC ${ROOT_DIR})
target_link_libraries(graphicsManager PUBLIC utils math)

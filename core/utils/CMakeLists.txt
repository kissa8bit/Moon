cmake_minimum_required(VERSION 3.14)

set(INCLUDE_DIRS
    ${Vulkan_INCLUDE_DIRS}
    ${Vulkan_INCLUDE_DIRS}/vulkan
    ${STB_DIR}
)

set(SOURCES
    attachments.cpp
    bindings.cpp
    pipeline.cpp
    vertexLayout.cpp
    pipelineNode.cpp
    passDescriptorSets.cpp
    operations.cpp
    texture.cpp
    device.cpp
    instance.cpp
    fence.cpp
    semaphore.cpp
    commandBuffer.cpp
    commandPool.cpp
    recordedCommands.cpp
    queue.cpp
    renderPass.cpp
    result.cpp
    vkdefault.cpp
    buffer.cpp
    swapChain.cpp
    depthMap.cpp
    cursor.cpp
    memory.cpp
    queueFamily.cpp
    sharedDescriptorPool.cpp
)

set(HEADERS
    attachments.h
    imageDescription.h
    imageInfo.h
    bindings.h
    pipeline.h
    pipelineDescription.h
    vertexLayout.h
    pipelineNode.h
    passDescriptorSets.h
    operations.h
    texture.h
    device.h
    instance.h
    fence.h
    semaphore.h
    commandBuffer.h
    commandPool.h
    recordedCommands.h
    queue.h
    renderPass.h
    result.h
    vkdefault.h
    buffer.h
    uniformSet.h
    swapChain.h
    depthMap.h
    cursor.h
    memory.h
    queueFamily.h
    sharedDescriptorPool.h
    window.h
    types.h
)

set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)

add_library(utils STATIC ${SOURCES} ${HEADERS})
target_include_directories(utils PUBLIC ${INCLUDE_DIRS} ${ROOT_DIR})
target_link_libraries(utils PUBLIC ${LINK_LIBS})
target_compile_definitions(utils PUBLIC USE_STB_IMAGE)

if(MOON_SHADER_EMBED)
    # The generated shaders_embedded.h lives in the build tree
    target_include_directories(utils PUBLIC "${CMAKE_BINARY_DIR}/generated")
endif()

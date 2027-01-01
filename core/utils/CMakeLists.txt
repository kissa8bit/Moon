cmake_minimum_required(VERSION 3.14)

set(INCLUDE_DIRS
    ${Vulkan_INCLUDE_DIRS}
    ${Vulkan_INCLUDE_DIRS}/vulkan
    ${STB_DIR}
)

set(SOURCES
    attachments.cpp
    attachmentsDatabase.cpp
    check.cpp
    descriptorSet.cpp
    pipeline.cpp
    vertexInput.cpp
    pipelineNode.cpp
    passDescriptorSets.cpp
    operations.cpp
    texture.cpp
    picture.cpp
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
    deviceBuffer.cpp
    uniformBuffer.cpp
    swapChain.cpp
    depthMap.cpp
    cursor.cpp
    memory.cpp
    queueFamily.cpp
    sharedDescriptorPool.cpp
)

set(HEADERS
    attachments.h
    attachmentsDatabase.h
    check.h
    imageDescription.h
    imageInfo.h
    bindings.h
    descriptorSet.h
    pipeline.h
    pipelineDescription.h
    vertexLayout.h
    vertexInput.h
    pipelineNode.h
    passDescriptorSets.h
    operations.h
    texture.h
    textureSampler.h
    picture.h
    device.h
    deviceFeatures.h
    instance.h
    fence.h
    semaphore.h
    commandBuffer.h
    commandTypes.h
    commandPool.h
    recordedCommands.h
    queue.h
    submission.h
    renderPass.h
    result.h
    vkdefault.h
    buffer.h
    deviceBuffer.h
    uniformBuffer.h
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

if(MOON_SHADER_EMBED)
    # The generated shaders_embedded.h lives in the build tree
    target_include_directories(utils PUBLIC "${CMAKE_BINARY_DIR}/generated")
endif()

cmake_minimum_required(VERSION 3.14)

set(INCLUDE_DIRS
    ${Vulkan_INCLUDE_DIRS}
    ${Vulkan_INCLUDE_DIRS}/vulkan
    ${STB_DIR}
)

# what does not depend on the graphics API
set(SOURCES
    attachmentsDatabase.cpp
    check.cpp
    pipelineNode.cpp
    picture.cpp
    recordedCommands.cpp
    deviceBuffer.cpp
    uniformBuffer.cpp
    depthMap.cpp
    cursor.cpp
)

set(HEADERS
    attachmentsDatabase.h
    check.h
    imageDescription.h
    imageInfo.h
    bindings.h
    pipelineDescription.h
    vertexLayout.h
    pipelineNode.h
    textureSampler.h
    picture.h
    deviceFeatures.h
    commandTypes.h
    recordedCommands.h
    submission.h
    deviceBuffer.h
    uniformBuffer.h
    uniformSet.h
    depthMap.h
    cursor.h
    window.h
    types.h
)

# The same of the graphics API: another backend has the headers of the same names, and <utils/...> finds those of the one
# that is built.
set(ROOT_DIR ${CMAKE_CURRENT_SOURCE_DIR}/..)
set(BACKEND_DIR ${ROOT_DIR}/backends/vulkan)

set(BACKEND_SOURCES
    attachments.cpp
    descriptorSet.cpp
    pipeline.cpp
    vertexInput.cpp
    passDescriptorSets.cpp
    operations.cpp
    texture.cpp
    device.cpp
    instance.cpp
    fence.cpp
    semaphore.cpp
    commandBuffer.cpp
    commandPool.cpp
    queue.cpp
    renderPass.cpp
    result.cpp
    vkdefault.cpp
    buffer.cpp
    surface.cpp
    swapChain.cpp
    memory.cpp
    queueFamily.cpp
    sharedDescriptorPool.cpp
)

set(BACKEND_HEADERS
    attachments.h
    descriptorSet.h
    pipeline.h
    vertexInput.h
    passDescriptorSets.h
    operations.h
    texture.h
    device.h
    instance.h
    fence.h
    semaphore.h
    commandBuffer.h
    commandPool.h
    queue.h
    renderPass.h
    result.h
    vkdefault.h
    buffer.h
    surface.h
    swapChain.h
    memory.h
    queueFamily.h
    sharedDescriptorPool.h
)

list(TRANSFORM BACKEND_SOURCES PREPEND ${BACKEND_DIR}/utils/)
list(TRANSFORM BACKEND_HEADERS PREPEND ${BACKEND_DIR}/utils/)

add_library(utils STATIC ${SOURCES} ${HEADERS} ${BACKEND_SOURCES} ${BACKEND_HEADERS})
target_include_directories(utils PUBLIC ${INCLUDE_DIRS} ${ROOT_DIR} ${BACKEND_DIR})
target_link_libraries(utils PUBLIC ${LINK_LIBS})

if(MOON_SHADER_EMBED)
    # The generated shaders_embedded.h lives in the build tree
    target_include_directories(utils PUBLIC "${CMAKE_BINARY_DIR}/generated")
endif()

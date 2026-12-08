#include "primitives.h"

#include <limits>

namespace moon::models {

ShapeModel::ShapeModel(interfaces::PrimitiveType shapeType, uint32_t vertexCount, const interfaces::PrimitiveMaterial& material)
    : shapeType(shapeType), surfaceMaterial(material), vertexCount(vertexCount)
{}

interfaces::PrimitiveMaterial& ShapeModel::material() {
    return surfaceMaterial;
}

interfaces::PrimitiveType ShapeModel::primitiveType() const {
    return shapeType;
}

std::vector<interfaces::Animation*> ShapeModel::animations(uint32_t) {
    return {};
}

void ShapeModel::create(const utils::PhysicalDevice&, VkCommandPool) {}

void ShapeModel::render(uint32_t, VkCommandBuffer commandBuffer, VkPipelineLayout pipelineLayout, const utils::vkDefault::DescriptorSets& descriptorSets, uint32_t* primitiveCount) const {
    // Only camera, global and object sets: primitive shaders do not use the mesh specific ones.
    vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, pipelineLayout, 0, static_cast<uint32_t>(descriptorSets.size()), descriptorSets.data(), 0, nullptr);

    const interfaces::PrimitivePushConstant pushConstant{
        surfaceMaterial, primitiveCount ? (*primitiveCount)++ : std::numeric_limits<uint32_t>::max() };
    vkCmdPushConstants(commandBuffer, pipelineLayout, VK_SHADER_STAGE_ALL, 0, sizeof(pushConstant), &pushConstant);

    vkCmdDraw(commandBuffer, vertexCount, 1, 0, 0);
}

void ShapeModel::renderBB(uint32_t, VkCommandBuffer, VkPipelineLayout, const utils::vkDefault::DescriptorSets&) const {}

RingModel::RingModel(const interfaces::PrimitiveMaterial& material)
    // the band and two fans of the rounded ends
    : ShapeModel(interfaces::PrimitiveType::ring, 6 * segments + 2 * 3 * (capSegments - 1), material)
{}

SphereModel::SphereModel(const interfaces::PrimitiveMaterial& material)
    : ShapeModel(interfaces::PrimitiveType::sphere, 6, material)
{}

PlaneModel::PlaneModel(const interfaces::PrimitiveMaterial& material)
    : ShapeModel(interfaces::PrimitiveType::plane, 6, material)
{}

} // moon::models

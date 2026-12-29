#include "graphics.h"

#include <optional>

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/model.h>
#include <interfaces/object.h>
#include <implementations/baseObject.h>

namespace moon::deferredGraphics {

Graphics::Base::Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects) 
    : parameters(parameters), layerIndex(layerIndex), objects(objects)
{}

void Graphics::Base::createDescriptors(VkDevice device) {
    std::vector<VkDescriptorSetLayoutBinding> bindings;
    bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));
    bindings.push_back(utils::vkDefault::imageFragmentLayoutBinding(static_cast<uint32_t>(bindings.size()), 1));

    cameraDescriptorSetLayout = interfaces::Camera::createDescriptorSetLayout(device);
    descriptorSets = utils::DescriptorSets(device, bindings, parameters.imageInfo.Count);
}

void Graphics::Base::create(interfaces::ObjectType type, const utils::ShaderNames& shadersNames, VkDevice device, const utils::RenderPass& renderPass) {
    const auto shaders = implementations::BaseObject::meshShaders(type, shadersNames);
    pipelines.types[type] = createPipeline(shaders, utils::vkDefault::depthStencilEnable(), device, renderPass);

    VkPipelineDepthStencilStateCreateInfo outliningDepthStencil = utils::vkDefault::depthStencilEnable();
        outliningDepthStencil.stencilTestEnable = VK_TRUE;
        outliningDepthStencil.back.compareOp = VK_COMPARE_OP_ALWAYS;
        outliningDepthStencil.back.failOp = VK_STENCIL_OP_REPLACE;
        outliningDepthStencil.back.depthFailOp = VK_STENCIL_OP_REPLACE;
        outliningDepthStencil.back.passOp = VK_STENCIL_OP_REPLACE;
        outliningDepthStencil.back.compareMask = 0xff;
        outliningDepthStencil.back.writeMask = 0xff;
        outliningDepthStencil.back.reference = 1;
        outliningDepthStencil.front = outliningDepthStencil.back;
    pipelines.types[type | interfaces::ObjectType::outlining] = createPipeline(shaders, outliningDepthStencil, device, renderPass);
}

void Graphics::Base::createCustoms(VkDevice device, const utils::RenderPass& renderPass) {
    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->drawing.empty() || pipelines.customs.count(shaders)) continue;
        pipelines.customs[shaders] = createPipeline(*shaders, utils::vkDefault::depthStencilEnable(), device, renderPass);
    }
}

utils::Pipeline Graphics::Base::createPipeline(const interfaces::ObjectShaders& shaders, const VkPipelineDepthStencilStateCreateInfo& depthStencil,
                                              VkDevice device, const utils::RenderPass& renderPass) const {
	uint32_t specializationData = static_cast<uint32_t>(layerIndex);
    std::vector<VkSpecializationMapEntry> specializationMapEntry;
    specializationMapEntry.push_back(VkSpecializationMapEntry{});
        specializationMapEntry.back().constantID = static_cast<uint32_t>(specializationMapEntry.size() - 1);
        specializationMapEntry.back().offset = 0;
        specializationMapEntry.back().size = sizeof(uint32_t);
    VkSpecializationInfo specializationInfo{};
        specializationInfo.mapEntryCount = static_cast<uint32_t>(specializationMapEntry.size());
        specializationInfo.pMapEntries = specializationMapEntry.data();
        specializationInfo.dataSize = sizeof(specializationData);
        specializationInfo.pData = &specializationData;

    const auto vertShader = utils::vkDefault::VertrxShaderModule(device, parameters.shadersPath / shaders.drawing.at(utils::ShaderType::Vertex));
    const auto fragShader = utils::vkDefault::FragmentShaderModule(device, parameters.shadersPath / shaders.drawing.at(utils::ShaderType::Fragment), specializationInfo);
    const std::vector<VkPipelineShaderStageCreateInfo> shaderStages = {vertShader, fragShader};

    const VkViewport viewport = utils::vkDefault::viewport({0,0}, parameters.imageInfo.Extent);
    const VkRect2D scissor = utils::vkDefault::scissor({0,0}, parameters.imageInfo.Extent);
    const VkPipelineViewportStateCreateInfo viewportState = utils::vkDefault::viewportState(&viewport, &scissor);
    const VkPipelineInputAssemblyStateCreateInfo inputAssembly = utils::vkDefault::inputAssembly();
    VkPipelineRasterizationStateCreateInfo rasterizer = utils::vkDefault::rasterizationState(VK_FRONT_FACE_COUNTER_CLOCKWISE);
    if (parameters.disableFaceCulling) rasterizer.cullMode = VK_CULL_MODE_NONE;
    const VkPipelineMultisampleStateCreateInfo multisampling = utils::vkDefault::multisampleState();
    const VkPipelineVertexInputStateCreateInfo vertexInputInfo = shaders.vertexInput();

    const std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = {
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE)
    };
    const VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()), colorBlendAttachment.data());

    auto pipelineLayout = shaders.createPipelineLayout(device, { cameraDescriptorSetLayout, descriptorSets.layout() });

    std::vector<VkGraphicsPipelineCreateInfo> pipelineInfo;
    pipelineInfo.push_back(VkGraphicsPipelineCreateInfo{});
        pipelineInfo.back().sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.back().pNext = nullptr;
        pipelineInfo.back().stageCount = static_cast<uint32_t>(shaderStages.size());
        pipelineInfo.back().pStages = shaderStages.data();
        pipelineInfo.back().pVertexInputState = &vertexInputInfo;
        pipelineInfo.back().pInputAssemblyState = &inputAssembly;
        pipelineInfo.back().pViewportState = &viewportState;
        pipelineInfo.back().pRasterizationState = &rasterizer;
        pipelineInfo.back().pMultisampleState = &multisampling;
        pipelineInfo.back().pColorBlendState = &colorBlending;
        pipelineInfo.back().layout = pipelineLayout;
        pipelineInfo.back().renderPass = renderPass;
        pipelineInfo.back().subpass = 0;
        pipelineInfo.back().pDepthStencilState = &depthStencil;
        pipelineInfo.back().basePipelineHandle = VK_NULL_HANDLE;
    return utils::Pipeline(device, std::move(pipelineLayout), pipelineInfo);
}

void Graphics::Base::update(VkDevice device, const utils::AttachmentsDatabase& aDatabase)
{
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
        auto descriptorSet = descriptorSets.at(i);

		const bool needPrevLayer = layerIndex > LayerIndex(0);
        const auto depthId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.depth : utils::AttachmentName("");
        const auto colorId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.color : utils::AttachmentName("");

        utils::descriptorSet::Writes writes;
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorEmptyInfo(parameters.in.emptyCubeTexture));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(depthId, i));
        WRITE_DESCRIPTOR(writes, descriptorSet, aDatabase.descriptorImageInfo(colorId, i));
        utils::descriptorSet::update(device, writes);
    }
}

void Graphics::Base::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!objects) return;
    if (!parameters.in.camera || !*parameters.in.camera) return;

    const auto resourceIndex = commandBuffer.resourceIndex();
    const auto frameNumber = resourceIndex.get();

	// We start from 1 because 0 is reserved, because we clear texure with 0, 
    // and this value reserved for empty areas in the screen, 
    // so we can't use it for real objects
    constexpr uint32_t firstPrimitiveIndex = 1;
    uint32_t primitiveCount = firstPrimitiveIndex;

    const interfaces::Camera* cullCam = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr;
    const auto cullFrustum = cullCam ? std::optional<math::Frustum>(cullCam->frustum()) : std::nullopt;

    const utils::Pipeline* boundPipeline = nullptr;
    for(const auto& object: *objects){
        if(!object) continue;

        if (!object->objectMask().property().has(interfaces::ObjectProperty::enable)) continue;
        const auto* pipeline = pipelines.find(*object);
        if (!pipeline) continue;

        if (cullFrustum && !cullFrustum->isVisible(object->worldBoundingBox())) continue;

        // the objects of one kind mostly go one after another
        if (boundPipeline != pipeline) {
            boundPipeline = pipeline;
            pipeline->bind(commandBuffer);
        }

        const utils::vkDefault::DescriptorSets descriptors = {(*parameters.in.camera)->getDescriptorSet(resourceIndex), descriptorSets.at(frameNumber), object->getDescriptorSet(resourceIndex)};

        object->primitiveRange().first = primitiveCount;
        object->render(object->getInstanceNumber(resourceIndex), commandBuffer, pipeline->layout(), descriptors, &primitiveCount);
        object->primitiveRange().setLast(primitiveCount);
    }
}

}

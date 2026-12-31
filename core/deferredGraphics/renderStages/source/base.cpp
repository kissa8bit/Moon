#include "graphics.h"

#include <optional>

#include <utils/operations.h>
#include <utils/vkdefault.h>
#include <utils/texture.h>

#include <interfaces/camera.h>
#include <interfaces/model.h>
#include <interfaces/object.h>

namespace moon::deferredGraphics {

Graphics::Base::Base(const GraphicsParameters& parameters, LayerIndex layerIndex, const interfaces::Objects* objects) 
    : parameters(parameters), layerIndex(layerIndex), objects(objects)
{}

void Graphics::Base::createDescriptors(VkDevice device) {
    const utils::Bindings bindings = {
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment },
        { utils::Binding::texture, utils::Binding::fragment }
    };

    descriptorSets = utils::PassDescriptorSets(device, bindings, parameters.imageInfo.Count);
}

void Graphics::Base::createPipelines(VkDevice device, const utils::RenderPass& renderPass) {
    VkPipelineDepthStencilStateCreateInfo outlinedDepthStencil = utils::vkDefault::depthStencilEnable();
        outlinedDepthStencil.stencilTestEnable = VK_TRUE;
        outlinedDepthStencil.back.compareOp = VK_COMPARE_OP_ALWAYS;
        outlinedDepthStencil.back.failOp = VK_STENCIL_OP_REPLACE;
        outlinedDepthStencil.back.depthFailOp = VK_STENCIL_OP_REPLACE;
        outlinedDepthStencil.back.passOp = VK_STENCIL_OP_REPLACE;
        outlinedDepthStencil.back.compareMask = 0xff;
        outlinedDepthStencil.back.writeMask = 0xff;
        outlinedDepthStencil.back.reference = 1;
        outlinedDepthStencil.front = outlinedDepthStencil.back;

    for (const auto* object : *objects) {
        const auto* shaders = object->shaders();
        if (!shaders || shaders->drawing.empty() || pipelines.count(shaders)) continue;

        pipelines[shaders] = createPipeline(*shaders, utils::vkDefault::depthStencilEnable(), device, renderPass);
        if (!shaders->outlining.empty()) outlinedPipelines[shaders] = createPipeline(*shaders, outlinedDepthStencil, device, renderPass);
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
    const utils::VertexInput vertexInput(shaders.vertexLayout);

    const std::vector<VkPipelineColorBlendAttachmentState> colorBlendAttachment = {
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE),
        utils::vkDefault::colorBlendAttachmentState(VK_FALSE)
    };
    const VkPipelineColorBlendStateCreateInfo colorBlending = utils::vkDefault::colorBlendState(static_cast<uint32_t>(colorBlendAttachment.size()), colorBlendAttachment.data());

    utils::vkDefault::PipelineLayout pipelineLayout(device, shaders.allBindings({ interfaces::SceneSets::bindings(), descriptorSets.layout().bindings }), shaders.pushConstantSize);

    std::vector<VkGraphicsPipelineCreateInfo> pipelineInfo;
    pipelineInfo.push_back(VkGraphicsPipelineCreateInfo{});
        pipelineInfo.back().sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        pipelineInfo.back().pNext = nullptr;
        pipelineInfo.back().stageCount = static_cast<uint32_t>(shaderStages.size());
        pipelineInfo.back().pStages = shaderStages.data();
        pipelineInfo.back().pVertexInputState = vertexInput;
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

void Graphics::Base::update(const utils::AttachmentsDatabase& aDatabase)
{
    for (uint32_t i = 0; i < parameters.imageInfo.Count; i++) {
		const bool needPrevLayer = layerIndex > LayerIndex(0);
        const auto depthId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.depth : utils::AttachmentName("");
        const auto colorId = needPrevLayer ? layerPrefix(layerIndex - 1) + parameters.out.color : utils::AttachmentName("");

        descriptorSets.write(i, {
            aDatabase.emptyResource(parameters.in.emptyCubeTexture),
            aDatabase.resource(depthId, i),
            aDatabase.resource(colorId, i)
        });
    }
}

void Graphics::Base::render(const utils::FrameCommandBuffer& commandBuffer) const
{
    if (!objects) return;

    const interfaces::Camera* cullingCamera = parameters.in.cullingCamera ? *parameters.in.cullingCamera : nullptr;

    const utils::Pipeline* boundPipeline = nullptr;
    for(const auto& object: *objects){
        if(!object) continue;

        if (!object->objectMask().has(interfaces::ObjectProperty::enable)) continue;
        const auto& ofKind = interfaces::isOutlined(*object) ? outlinedPipelines : pipelines;
        const auto found = ofKind.find(object->shaders());
        if (found == ofKind.end()) continue;

        if (cullingCamera && !cullingCamera->isVisible(object->worldBoundingBox())) continue;

        // the objects of one kind mostly go one after another
        const auto& pipeline = found->second;
        if (boundPipeline != &pipeline) {
            boundPipeline = &pipeline;
            pipeline.bind(commandBuffer);
        }

        const utils::DescriptorSets descriptors = {parameters.in.scene->at(commandBuffer), descriptorSets.at(commandBuffer), object->getDescriptorSet(commandBuffer)};
        object->render(commandBuffer, pipeline, descriptors, object->firstPrimitive());
    }
}

}

#include "deferredGraphics.h"

#include <algorithm>
#include <cstring>
#include <initializer_list>

#include <utils/types.h>
#include <utils/operations.h>
#include <utils/texture.h>

namespace moon::deferredGraphics {

DeferredGraphics::DeferredGraphics(const Parameters& parameters)
    : params(parameters)
{
    (workflowsParameters[Names::MainGraphics::param] = &graphicsParams)->enable = true;
    (workflowsParameters[Names::LayersCombiner::param] = &layersCombinerParams)->enable = true;
    (workflowsParameters[Names::Bloom::param] = &bloomParams)->enable = false;
    (workflowsParameters[Names::Blur::param] = &blurParams)->enable = false;
    (workflowsParameters[Names::SSLR::param] = &SSLRParams)->enable = false;
    (workflowsParameters[Names::SSAO::param] = &SSAOParams)->enable = false;
    (workflowsParameters[Names::Shadow::param] = &shadowGraphicsParameters)->enable = false;
    (workflowsParameters[Names::BoundingBox::param] = &bbParams)->enable = false;
    (workflowsParameters[Names::Selector::param] = &selectorParams)->enable = false;
    (workflowsParameters[Names::Overlay::param] = &overlayParams)->enable = true;

    for (LayerIndex i{ 0 }; i < LayerIndex(params.layersCount); i++) {
        const auto key = layerPrefix<WorkflowName>(i) + Names::MainGraphics::name;
        params.workflowsToAllocate.insert(key);
    }
    params.workflowsToAllocate.insert(Names::LayersCombiner::name);
}

DeferredGraphics::~DeferredGraphics() {
    detach();
}

void DeferredGraphics::reset()
{
    if(!CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr")))
    {
        return;
    }

    commandPool = utils::CommandPool(link.device->device(), link.resourceCount);
    copyCommandBuffers = commandPool.allocate();

    aDatabase.destroy();
    emptyTextures[Names::blackTexture] = utils::Texture::createEmpty(*link.device, commandPool, utils::Texture::EmptyType::Black);
    aDatabase.addEmptyTexture(Names::blackTexture, &emptyTextures[Names::blackTexture]);
    emptyTextures[Names::whiteTexture] = utils::Texture::createEmpty(*link.device, commandPool, utils::Texture::EmptyType::White);
    aDatabase.addEmptyTexture(Names::whiteTexture, &emptyTextures[Names::whiteTexture]);
    emptyTextures[Names::transparentTexture] = utils::Texture::createEmpty(*link.device, commandPool, utils::Texture::EmptyType::Transparent);
    aDatabase.addEmptyTexture(Names::transparentTexture, &emptyTextures[Names::transparentTexture]);
    emptyTextures[Names::blackCubeTexture] = utils::CubeTexture::createEmpty(*link.device, commandPool, utils::Texture::EmptyType::Black);
    aDatabase.addEmptyTexture(Names::blackCubeTexture, &emptyTextures[Names::blackCubeTexture]);
    if (depthMaps.find(Names::nullDepthMapKey) == depthMaps.end()) {
        const utils::vkDefault::ImageInfo shadowsInfo{ link.resourceCount, VK_FORMAT_D32_SFLOAT, {1,1}, VK_SAMPLE_COUNT_1_BIT };
        depthMaps[Names::nullDepthMapKey] = utils::DepthMap(*link.device, commandPool, shadowsInfo);
        depthMaps[Names::nullDepthMapKey].update();
    }

    if (!params.mediumObject) bind(&emptyMedium);

    createGraphicsPasses();
    createStages();
}

void DeferredGraphics::createGraphicsPasses()
{
    if (!CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr")) ||
        !CHECK_M(params.cameraObject, std::string("[ DeferredGraphics ] camera is nullptr"))) 
    {
        return;
    }

    utils::vkDefault::ImageInfo imageInfo{};
	    imageInfo.Count = link.resourceCount;
        imageInfo.Extent = VkExtent2D{ params.extent[0], params.extent[1] };
	    imageInfo.Samples = params.MSAASamples;

    utils::vkDefault::ImageInfo shadowsInfo{};
        shadowsInfo.Count = link.resourceCount;
        shadowsInfo.Extent = VkExtent2D{ params.shadowsExtent[0], params.shadowsExtent[1] };
        shadowsInfo.Samples = VK_SAMPLE_COUNT_1_BIT;

    graphicsParams.in.camera = &params.cameraObject;
    graphicsParams.in.cullingCamera = &params.cullingCamera;
    graphicsParams.in.medium = &params.mediumObject;
    graphicsParams.in.nullDepthMapKey = Names::nullDepthMapKey;
    graphicsParams.in.emptyCubeTexture = Names::blackCubeTexture;
    graphicsParams.out.image = Names::MainGraphics::image;
    graphicsParams.out.bloom = Names::MainGraphics::bloom;
    graphicsParams.out.air = Names::MainGraphics::air;
    graphicsParams.out.normal = Names::MainGraphics::GBuffer::normal;
    graphicsParams.out.color = Names::MainGraphics::GBuffer::color;
    graphicsParams.out.depth = Names::MainGraphics::GBuffer::depth;
    graphicsParams.shadersPath = params.shadersPath;
    graphicsParams.imageInfo = imageInfo;
    graphicsParams.disableFaceCulling = params.disableFaceCulling;
    graphicsParams.layersCount = params.layersCount;

    // Who reads the G-buffer of layer 0 after its render pass (the image and the bloom are always read by
    // LayersCombiner). An allocated workflow counts even while disabled: enable is switched on the fly, the
    // allocation changes only by reset, which comes here again. A workflow that reads the G-buffer must be
    // added here, or it reads what was never stored.
    const auto allocated = [this](std::initializer_list<WorkflowName> names) {
        return std::any_of(names.begin(), names.end(), [this](const WorkflowName& name) {
            return params.workflowsToAllocate.count(name) > 0; });
    };
    const auto l0 = layerPrefix(LayerIndex(0));
    const auto overlayReads = [this, &l0](const utils::AttachmentName& image) {
        const auto images = overlay ? overlay->reads() : std::vector<utils::AttachmentName>{};
        return std::find(images.begin(), images.end(), l0 + image) != images.end();
    };
    graphicsParams.readAfterPass.normal = allocated({ Names::SSAO::name, Names::SSLR::name, Names::Selector::name }) || overlayReads(Names::MainGraphics::GBuffer::normal);
    graphicsParams.readAfterPass.color = allocated({ Names::SSAO::name }) || overlayReads(Names::MainGraphics::GBuffer::color);
    graphicsParams.readAfterPass.depth = overlay || allocated({ Names::SSLR::name, Names::SSAO::name, Names::Blur::name, Names::BoundingBox::name, Names::Selector::name });

    // the first is laid over the surfaces, the second reflects them
    graphicsParams.separateAir = allocated({ Names::SSAO::name, Names::SSLR::name });

    SSLRParams.in.camera = &params.cameraObject;
    SSLRParams.in.normal = l0 + Names::MainGraphics::GBuffer::normal;
    SSLRParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    SSLRParams.in.color = l0 + Names::MainGraphics::image;
    SSLRParams.out.sslr = Names::SSLR::output;
    SSLRParams.shadersPath = params.workflowsShadersPath;
    SSLRParams.imageInfo = imageInfo;

    SSAOParams.in.camera = &params.cameraObject;
    SSAOParams.in.normal = l0 + Names::MainGraphics::GBuffer::normal;
    SSAOParams.in.color = l0 + Names::MainGraphics::GBuffer::color;
    SSAOParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    SSAOParams.in.defaultDepthTexture = Names::whiteTexture;
    SSAOParams.out.ssao = Names::SSAO::output;
    SSAOParams.shadersPath = params.workflowsShadersPath;
    SSAOParams.imageInfo = imageInfo;

    layersCombinerParams.in.color = Names::MainGraphics::image;
    layersCombinerParams.in.bloom = Names::MainGraphics::bloom;
    layersCombinerParams.in.air = Names::MainGraphics::air;
    layersCombinerParams.in.sslr = Names::SSLR::output;
    layersCombinerParams.in.ssao = Names::SSAO::output;
    layersCombinerParams.in.whiteTexture = Names::whiteTexture;
    layersCombinerParams.in.transparentTexture = Names::transparentTexture;
    layersCombinerParams.out.color = Names::LayersCombiner::color;
    layersCombinerParams.out.bloom = Names::LayersCombiner::bloom;
    layersCombinerParams.layersCount = LayerIndex(params.layersCount);
    layersCombinerParams.overlay = overlay;
    layersCombinerParams.shadersPath = params.shadersPath;
    layersCombinerParams.imageInfo = imageInfo;

    bloomParams.inOut.bloom = Names::LayersCombiner::bloom;
    bloomParams.inOut.color = Names::LayersCombiner::color;
    bloomParams.shadersPath = params.workflowsShadersPath;
    bloomParams.imageInfo = imageInfo;

    blurParams.in.color = Names::LayersCombiner::color;
    blurParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    blurParams.out.blur = Names::Blur::output;
    blurParams.shadersPath = params.workflowsShadersPath;
    blurParams.imageInfo = imageInfo;

    bbParams.in.camera = &params.cameraObject;
    bbParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    bbParams.in.defaultDepthTexture = Names::whiteTexture;
    bbParams.out.boundingBox = Names::BoundingBox::output;
    bbParams.shadersPath = params.workflowsShadersPath;
    bbParams.imageInfo = imageInfo;

    selectorParams.in.normal = l0 + Names::MainGraphics::GBuffer::normal;
    selectorParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    selectorParams.in.defaultDepthTexture = Names::whiteTexture;
    selectorParams.shadersPath = params.workflowsShadersPath;
    selectorParams.imageInfo = imageInfo;

    overlayParams.in.device = link.device;
    overlayParams.in.camera = &params.cameraObject;
    overlayParams.in.depth = l0 + Names::MainGraphics::GBuffer::depth;
    overlayParams.in.defaultDepthTexture = Names::whiteTexture;
    overlayParams.shadersPath = params.workflowsShadersPath;
    overlayParams.imageInfo = imageInfo;

    // Whose memory is taken by the images that are drawn later. Nobody reads the lit images after LayersCombiner, and the
    // normals are read there only by the selector, of layer 0. The overlay may read them as well, it is drawn while the images
    // of LayersCombiner are written. A workflow that reads them later must be added here, or it reads what is spoiled. An
    // image goes to one workflow only: those after LayersCombiner do not wait for each other.
    layersCombinerParams.in.spent.clear();
    bloomParams.in.spent.clear();
    blurParams.in.spent.clear();
    for (LayerIndex i{ 0 }; i < LayerIndex(params.layersCount); i++) {
        const auto layer = layerPrefix(i);
        const bool first = i == LayerIndex(0);
        const bool normalRead = first && (allocated({ Names::Selector::name }) || overlayReads(Names::MainGraphics::GBuffer::normal));
        if (!normalRead) layersCombinerParams.in.spent.push_back(layer + Names::MainGraphics::GBuffer::normal);
        (first ? bloomParams.in.spent : blurParams.in.spent).push_back(layer + Names::MainGraphics::bloom);
        blurParams.in.spent.push_back(layer + Names::MainGraphics::image);
    }

    shadowGraphicsParameters.imageInfo = shadowsInfo;
    shadowGraphicsParameters.shadersPath = params.workflowsShadersPath;
    shadowGraphicsParameters.in.cullingCamera = &params.cullingCamera;

    workflows.clear();
    commands.clear();

    // one is created after those whose memory it takes
    const auto add = [&](const WorkflowName& name, std::shared_ptr<interfaces::Workflow> workflow) {
        if (!allocated({ name })) return;
        commands[name] = utils::RecordedCommands(commandPool);
        workflow->setDeviceProp(*link.device, link.device->device());
        workflow->create(aDatabase);
        workflows[name] = std::move(workflow);
    };
    for (LayerIndex i{ 0 }; i < LayerIndex(params.layersCount); i++) {
        const auto key = layerPrefix<WorkflowName>(i) + Names::MainGraphics::name;
        add(key, std::make_shared<Graphics>(graphicsParams, i, &objects, &lights, &depthMaps));
    };
    add(Names::LayersCombiner::name, std::make_shared<LayersCombiner>(layersCombinerParams));
    add(Names::Blur::name, std::make_shared<workflows::GaussianBlur>(blurParams));
    add(Names::Bloom::name, std::make_shared<workflows::BloomGraphics>(bloomParams));
    add(Names::SSLR::name, std::make_shared<workflows::SSLRGraphics>(SSLRParams));
    add(Names::SSAO::name, std::make_shared<workflows::SSAOGraphics>(SSAOParams));
    add(Names::Shadow::name, std::make_shared<workflows::ShadowGraphics>(shadowGraphicsParameters, &objects, &depthMaps));
    add(Names::BoundingBox::name, std::make_shared<workflows::BoundingBoxGraphics>(bbParams, &objects));
    add(Names::Selector::name, std::make_shared<workflows::SelectorGraphics>(selectorParams, &params.cursor));

    for (auto& [_, workflow] : workflows) {
        workflow->updateDescriptors(aDatabase);
    }
    requestUpdate();

    PostProcessing::Inputs postProcessingInputs;
    postProcessingInputs.baseColor = Names::LayersCombiner::color;
    postProcessingInputs.blur = Names::Blur::output;
    // without the bloom what glows is not shown
    if (allocated({ Names::Bloom::name })) postProcessingInputs.bloom = Names::LayersCombiner::bloom;
    postProcessingInputs.boundingBox = Names::BoundingBox::output;
    postProcessing = PostProcessing(link.device->device(), params.shadersPath, link.window, link.resourceCount, postProcessingInputs, aDatabase);
}

void DeferredGraphics::createStages()
{
    if (!CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr")))
    {
        return;
    }

    const auto queue = link.device->device()(0, 0);

    nodes.clear();
    nodes.reserve(6);

    auto getCommandBuffers = [&](const std::vector<WorkflowName>& names) {
        std::vector<utils::CommandBuffers> res;
        for (const auto& name : names) {
            if (const auto found = commands.find(name); found != commands.end()) {
                res.push_back(found->second.commandBuffers());
            }
        }
        return res;
	};

    auto push = [&](utils::PipelineStages& stages, utils::PipelineStage&& stage) {
        if (!stage.empty()) {
			stages.push_back(std::move(stage));
        }
    };

    // The nodes go from the last one to the first, each signals to the one added before it. A node with nothing to submit
    // would break this chain, so it is left out and its neighbours are linked to each other.
    auto addNode = [&](utils::PipelineStages&& stages) {
        if (stages.empty()) return;
        nodes.push_back(utils::PipelineNode(link.device->device(), std::move(stages), nodes.empty() ? nullptr : &nodes.back()));
    };

    utils::PipelineStages postCombinedStages;
    // the blur goes after the bloom, that takes the bright light out of the colour
    push(postCombinedStages,
        utils::PipelineStage(
            getCommandBuffers({ Names::Selector::name, Names::Bloom::name, Names::Blur::name, Names::BoundingBox::name }),
            VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, // the selector is a compute one
            queue
        )
    );
    addNode(std::move(postCombinedStages));

    utils::PipelineStages layersCombinerStages;
    push(layersCombinerStages, utils::PipelineStage(getCommandBuffers({ Names::LayersCombiner::name }), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, queue));
    addNode(std::move(layersCombinerStages));

    utils::PipelineStages preCombinedStages;
    push(preCombinedStages, utils::PipelineStage(getCommandBuffers({ Names::SSLR::name }), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, queue));
    push(preCombinedStages, utils::PipelineStage(getCommandBuffers({ Names::SSAO::name }), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, queue));
    addNode(std::move(preCombinedStages));

    std::vector<WorkflowName> deferredStagesNames;
    for (LayerIndex i{ 0 }; i < LayerIndex(params.layersCount); i++) {
        const auto key = layerPrefix<WorkflowName>(i) + Names::MainGraphics::name;
        deferredStagesNames.push_back(key);
    };
    utils::PipelineStages deferredStages;
    push(deferredStages, utils::PipelineStage(getCommandBuffers(deferredStagesNames), VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, queue));
    addNode(std::move(deferredStages));

    utils::PipelineStages prepareStages;
    push(prepareStages, utils::PipelineStage(getCommandBuffers({Names::Shadow::name}), VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queue));
    addNode(std::move(prepareStages));

    utils::PipelineStages copyStages;
    push(copyStages, utils::PipelineStage({ copyCommandBuffers }, VK_PIPELINE_STAGE_TRANSFER_BIT, queue));
    addNode(std::move(copyStages));
}

void DeferredGraphics::updateParameters() {
    if (params.blurDepth().isDirty()) {
        const auto blurDepth = params.blurDepth().consume();
        blurParams.blurDepth = blurDepth;
        requestUpdate(Names::Blur::name);
    }
    if (params.bloomThreshold().isDirty()) {
        const auto bloomThreshold = params.bloomThreshold().consume();
        bloomParams.threshold = bloomThreshold;
        requestUpdate(Names::Bloom::name);
    }
    if (params.minAmbientFactor().isDirty()) {
        const auto ao = params.minAmbientFactor().consume();
        graphicsParams.minAmbientFactor = ao;
        requestUpdate(Names::MainGraphics::name);
    }
    if (params.scatteringSteps().isDirty()) {
        graphicsParams.scatteringSteps = params.scatteringSteps().consume();
        requestUpdate(Names::MainGraphics::name);
    }
}

std::vector<bool> DeferredGraphics::visibility() const {
    const auto isSeen = [camera = params.cullingCamera](const math::box& worldBox) { return !camera || camera->isVisible(worldBox); };

    std::vector<bool> result;
    for (const auto* object : objects) {
        const auto worldBox = object->worldBoundingBox();
        result.push_back(isSeen(worldBox));
        for (const auto& [light, _] : depthMaps) {
            if (light) result.push_back(light->isVisible(worldBox));
        }
    }
    for (const auto& [light, _] : depthMaps) {
        if (light) result.push_back(isSeen(light->worldBoundingBox()));
    }
    return result;
}

utils::Semaphores DeferredGraphics::prepare(utils::ResourceIndex resourceIndex, const utils::Semaphores& waitSemaphores) {
    updateParameters();

    // the passes leave out what is not seen
    if (auto current = visibility(); current != recordedVisibility) {
        recordedVisibility = std::move(current);
        requestUpdate(Names::MainGraphics::name);
        requestUpdate(Names::Shadow::name);
    }

    const auto& copying = copyCommandBuffers[resourceIndex];
    copying.beginOnce();
    if (params.cameraObject) {
        params.cameraObject->setViewport(float(params.extent[0]), float(params.extent[1]));
        params.cameraObject->update(copying);
    }
    if (params.mediumObject) {
        params.mediumObject->update(copying);
    }
    for (auto& object : objects) {
        if (!object) continue;
        object->update(copying);
    }
    for (auto& light : lights) {
        if (!light) continue;
        light->update(copying);
    }
    // the nodes wait for the copies only before their fragment shaders, the vertex ones read these buffers as well
    VkMemoryBarrier copied{};
        copied.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        copied.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        copied.dstAccessMask = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(copying, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
        0, 1, &copied, 0, nullptr, 0, nullptr);
    copying.end();

    // the application draws there what it wants, and it copies its buffers as it is recorded
    if (overlay) requestUpdate(Names::LayersCombiner::name);
    for (auto& [name, workflow] : workflows) {
        commands.at(name).update(resourceIndex, [&workflow = *workflow](const utils::FrameCommandBuffer& commandBuffer) {
            workflow.record(commandBuffer);
        });
    }

    return nodes.back().submit(resourceIndex, waitSemaphores);
}

void DeferredGraphics::numberPrimitives() {
    uint32_t next = 1;      // 0 is where nothing is drawn: the image is cleared with it
    for (auto* object : objects) next = object->numberPrimitives(next);
}

void DeferredGraphics::create(interfaces::Model *pModel){
    if (!CHECK_M(pModel, "[ DeferredGraphics::create ] : pModel is nullptr") || 
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }

    pModel->create(*link.device, commandPool, link.resourceCount);
    numberPrimitives();     // an object may have been bound before its model is made
}

void DeferredGraphics::bind(interfaces::Camera* cameraObject){
    if (!CHECK_M(cameraObject, "[ DeferredGraphics::bind ] : cameraObject is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }

    params.cameraObject = cameraObject;
    cameraObject->create(*link.device, link.resourceCount);
}

bool DeferredGraphics::remove(interfaces::Camera* cameraObject){
    if (!CHECK_M(cameraObject, "[ DeferredGraphics::remove ] : cameraObject is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return false;
    }

    bool res = params.cameraObject == cameraObject;
    if(res){
        params.cameraObject = nullptr;
    }
    return res;
}

void DeferredGraphics::bind(interfaces::Medium* mediumObject){
    if (!CHECK_M(mediumObject, "[ DeferredGraphics::bind ] : mediumObject is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }

    params.mediumObject = mediumObject;
    mediumObject->create(*link.device, link.resourceCount);

    requestUpdate(Names::MainGraphics::name);
}

bool DeferredGraphics::remove(interfaces::Medium* mediumObject){
    if (!CHECK_M(mediumObject, "[ DeferredGraphics::remove ] : mediumObject is nullptr")) {
        return false;
    }

    bool res = params.mediumObject == mediumObject;
    if (res) {
        bind(&emptyMedium);
    }
    return res;
}

void DeferredGraphics::bind(interfaces::Light* lightSource){
    if (!CHECK_M(lightSource, "[ DeferredGraphics::bind ] : bind is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }

    lightSource->create(*link.device, link.resourceCount);
    lights.push_back(lightSource);

    if (depthMaps.find(lightSource) == depthMaps.end()) {
        const auto lightProps = lightSource->lightMask().property();
        if (lightProps.has(interfaces::LightProperty::enableShadow)) {
            const VkExtent2D shadowsExtent{ params.shadowsExtent[0], params.shadowsExtent[1] };
            const utils::vkDefault::ImageInfo shadowsInfo{ link.resourceCount, VK_FORMAT_D32_SFLOAT, shadowsExtent, VK_SAMPLE_COUNT_1_BIT };
            depthMaps[lightSource] = utils::DepthMap(*link.device, commandPool, shadowsInfo);
            depthMaps[lightSource].update();
        }
    }

    requestUpdate(Names::Shadow::name);
    requestUpdate(Names::MainGraphics::name);
}

bool DeferredGraphics::remove(interfaces::Light* lightSource){
    if (!CHECK_M(lightSource, "[ DeferredGraphics::remove ] : lightSource is nullptr")) {
        return false;
    }
    
    size_t size = lights.size();
    lights.erase(std::remove(lights.begin(), lights.end(), lightSource), lights.end());

    if(depthMaps.find(lightSource) != depthMaps.end()){
        depthMaps.erase(lightSource);
        requestUpdate(Names::Shadow::name);
    }

    requestUpdate(Names::MainGraphics::name);
    return size - lights.size() > 0;
}

void DeferredGraphics::bind(interfaces::Object* object){
    if (!CHECK_M(object, "[ DeferredGraphics::bind ] : object is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }
    if (object->objectMask().type().has(interfaces::ObjectType::custom) &&
        !CHECK_M(object->shaders(), "[ DeferredGraphics::bind ] : the custom object has no shaders, see interfaces::Object::shaders")) {
        return;
    }

    object->create(*link.device, link.resourceCount);
    objects.push_back(object);
    numberPrimitives();

    requestUpdate(Names::Shadow::name);
    requestUpdate(Names::BoundingBox::name);
    requestUpdate(Names::MainGraphics::name);
}

bool DeferredGraphics::remove(interfaces::Object* object){
    if (!CHECK_M(object, "[ DeferredGraphics::remove ] : object is nullptr")) {
        return false;
    }

    size_t size = objects.size();
    objects.erase(std::remove(objects.begin(), objects.end(), object), objects.end());
    numberPrimitives();

    requestUpdate(Names::Shadow::name);
    requestUpdate(Names::BoundingBox::name);
    requestUpdate(Names::MainGraphics::name);
    return size - objects.size() > 0;
}

void DeferredGraphics::bind(std::shared_ptr<workflows::OverlayGraphics> newOverlay) {
    overlay = std::move(newOverlay);
    if (overlay) overlay->setParameters(&overlayParams);
}

void DeferredGraphics::bind(utils::Cursor* cursor) {
    if (!CHECK_M(cursor, "[ DeferredGraphics::bind ] : cursor is nullptr") ||
        !CHECK_M(link.device, std::string("[ DeferredGraphics ] device is nullptr"))) {
        return;
    }
    params.cursor = cursor;
    cursor->create(*link.device);
    requestUpdate(Names::Selector::name);
}

bool DeferredGraphics::remove(utils::Cursor* cursor) {
    if (!CHECK_M(cursor, "[ DeferredGraphics::remove ] : cursor is nullptr")) {
        return false;
    }

	bool res = params.cursor == cursor;
    if (res) {
        params.cursor = nullptr;
    }
	return res;
}

DeferredGraphics& DeferredGraphics::requestUpdate(const WorkflowName& name) {
    auto request = [&](const WorkflowName& workflowName) {
        if (const auto found = workflows.find(workflowName); found != workflows.end()) {
            found->second->updateScene();
            commands.at(workflowName).requestUpdate();
        }
    };

    if (name == Names::MainGraphics::name) {
        for (LayerIndex i{ 0 }; i < LayerIndex(params.layersCount); i++) {
            const auto key = layerPrefix<WorkflowName>(i) + Names::MainGraphics::name;
            request(key);
        };
    }
    else {
        request(name);
    }
    return *this;
}

DeferredGraphics& DeferredGraphics::requestUpdate() {
    for (auto& [name, workflow] : workflows) {
        workflow->updateScene();
        commands.at(name).requestUpdate();
    }
    return *this;
}

DeferredGraphics& DeferredGraphics::setEnable(const ParameterName& name, bool enable){
    if (workflowsParameters.find(name) == workflowsParameters.end()) {
        return *this;
    }
    if (auto& workflowsParameter = workflowsParameters[name]; workflowsParameter) {
        workflowsParameter->enable = enable;
    }
    return *this;
}

bool DeferredGraphics::getEnable(const ParameterName& name){
    if (workflowsParameters.find(name) == workflowsParameters.end()) {
        return false;
    }
    if (auto& workflowsParameter = workflowsParameters[name]; workflowsParameter) {
        return workflowsParameter->enable;
    }
    return false;
}

Parameters& DeferredGraphics::parameters() {
    return params;
}

workflows::BloomParameters& DeferredGraphics::bloomWorkflowParams() {
    return bloomParams;
}

workflows::SSAOParameters& DeferredGraphics::ssaoWorkflowParams() {
    return SSAOParams;
}

PostProcessingParameters& DeferredGraphics::postProcessingWorkflowParams() {
    return postProcessingParams;
}

void DeferredGraphics::drawInWindow(const utils::FrameCommandBuffer& commandBuffer) const {
    postProcessing.draw(commandBuffer, position, postProcessingParams);
}

} // moon::deferredGraphics

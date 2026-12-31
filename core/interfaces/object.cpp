#include "object.h"

#include <utils/operations.h>

namespace moon::interfaces {

Object::Object(ObjectProperty objectMask, Model* model, uint32_t instance)
    : mask(objectMask), pModel(model), instance(instance)
{}

Model* Object::model() {
    return pModel;
}

const Model* Object::model() const {
    return pModel;
}

uint32_t Object::instanceNumber() const {
    return instance;
}

ObjectProperty& Object::objectMask() {
    return mask;
}

const ObjectProperty& Object::objectMask() const {
    return mask;
}

uint32_t Object::primitiveCount() const {
    return pModel ? pModel->primitiveCount() : 1;
}

uint32_t Object::numberPrimitives(uint32_t first) {
    primitive.range = { first, primitiveCount() };
    return primitive.range.last();
}

uint32_t Object::firstPrimitive() const {
    return primitive.range.first;
}

bool Object::comparePrimitive(uint32_t primitiveIndex) const {
    return !(primitiveIndex < primitive.range.first) && (primitiveIndex < primitive.range.last());
}

const ObjectShaders* Object::shaders() const {
    return pModel ? &pModel->shaders() : nullptr;
}

void Object::render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline,
                    const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive) const {
    if (pModel) {
        pModel->render(instance, commandBuffer, pipeline, descriptorSets, firstPrimitive);
    }
}

}

#include "object.h"

#include <utils/operations.h>

namespace moon::interfaces {

Object::Object(ObjectMask objectMask, Model* model, const Range& instanceRange)
    : mask(objectMask), pModel(model), instance({ instanceRange })
{}

Model* Object::model() {
    return pModel;
}

const Model* Object::model() const {
    return pModel;
}

uint32_t Object::getInstanceNumber(utils::ResourceIndex resourceIndex) const {
    return instance.range.count > 1 ? instance.range.first + resourceIndex.get() : instance.range.first;
}

uint32_t Object::instanceCount() const {
    return instance.range.count;
}

ObjectMask& Object::objectMask() {
    return mask;
}

const ObjectMask& Object::objectMask() const {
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

void Object::render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline,
                    const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive) const {
    if (pModel) {
        pModel->render(getInstanceNumber(commandBuffer.resourceIndex()), commandBuffer, pipeline, descriptorSets, firstPrimitive);
    }
}

}

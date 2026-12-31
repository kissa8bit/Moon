#ifndef MOON_INTERFACES_OBJECT_H
#define MOON_INTERFACES_OBJECT_H

#include <vector>

#include <vector.h>

#include <utils/pipeline.h>

#include "model.h"
#include "masksGeneration.h"
#include "sceneElement.h"

namespace moon::interfaces {

struct ObjectShaders;   // see objectShaders.h

// custom - drawn by shaders of its own, see Object::shaders
#define ObjectType_Value							\
	enum Value : uint32_t {							\
		non = 0x0,									\
		simple = 1ul << 0,							\
		pbr = 1ul << 1,								\
		animated = 1ul << 2,						\
		baseTypes = simple | pbr | animated,		\
		skybox = 1ul << 3,							\
		outlining = 1ul << 4,						\
		custom = 1ul << 5,							\
	};
FLAG_GENERATOR(ObjectType, ObjectType_Value)
#undef ObjectType_Value

#define ObjectProperty_Value		\
	enum Value : uint32_t {			\
		non = 0x0,					\
		enable = 1ul << 0,			\
		enableShadow = 1ul << 1,	\
	};
FLAG_GENERATOR(ObjectProperty, ObjectProperty_Value)
#undef ObjectProperty_Value

MASK_GENERATOR(ObjectMask, ObjectType, ObjectProperty)

inline ObjectType objectTypeFromVertexType(Model::VertexType type)
{
	switch (type)
	{
	case Model::VertexType::simple:
		return ObjectType::simple;
	case Model::VertexType::pbr:
		return ObjectType::pbr;
	case Model::VertexType::animated:
		return ObjectType::animated;
	}
	return ObjectType::non;
}

// The application adds objects of its own as heirs of this class: with the type custom and shaders, see shaders().
class Object : public SceneElement {
protected:
	ObjectMask mask{};

	Model* pModel{ nullptr };
	struct { Range range{}; } primitive;
	uint32_t instance{ 0 };

public:
	Object() = default;
	Object(ObjectMask objectMask, Model* model = nullptr, uint32_t instance = 0);

	virtual const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const = 0;

	Model* model();
	const Model* model() const;
	uint32_t instanceNumber() const;	// of the model

	ObjectMask& objectMask();
	const ObjectMask& objectMask() const;

	// of the model; what has none is one primitive
	uint32_t primitiveCount() const;
	// Gives the primitives their numbers, from first on, and returns the next free one. The graphics do it as the scene
	// changes, drawn or not the object keeps them.
	uint32_t numberPrimitives(uint32_t first);
	uint32_t firstPrimitive() const;
	bool comparePrimitive(uint32_t primitiveIndex) const;

	// Of a custom object: how it is drawn. One description for all the objects of a class, it stays where it is as long
	// as the graphics: the pipelines are made and found by it.
	virtual const ObjectShaders* shaders() const { return nullptr; }
	// Binds the sets, the ones of the pass and the first one of the object, and draws: the model does it. A custom object
	// may have no model and do it itself. firstPrimitive - see Model::render, 0 - the pass writes no numbers.
	virtual void render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline,
		const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive = 0) const;

	// empty - it is always drawn
	virtual math::box worldBoundingBox() const { return {}; }
};

using Objects = std::vector<interfaces::Object*>;

} // moon::interfaces

#endif // MOON_INTERFACES_OBJECT_H

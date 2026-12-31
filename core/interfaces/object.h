#ifndef MOON_INTERFACES_OBJECT_H
#define MOON_INTERFACES_OBJECT_H

#include <vector>

#include <vector.h>

#include <utils/pipeline.h>

#include "model.h"
#include "masksGeneration.h"
#include "sceneElement.h"

namespace moon::interfaces {

struct Range {
    uint32_t first{ 0 };
    uint32_t count{ 0 };

    uint32_t last() const {return first + count;}
};

// outlining - with an outline, if there are shaders for it
// skybox - drawn as the sky by the pass of the light: it has no shaders of its own
#define ObjectProperty_Value		\
	enum Value : uint32_t {			\
		non = 0x0,					\
		enable = 1ul << 0,			\
		enableShadow = 1ul << 1,	\
		outlining = 1ul << 2,		\
		skybox = 1ul << 3,			\
	};
FLAG_GENERATOR(ObjectProperty, ObjectProperty_Value)
#undef ObjectProperty_Value

// The application adds objects of its own as heirs of this class: with shaders of their own, see shaders().
class Object : public SceneElement {
protected:
	ObjectProperty mask{};

	Model* pModel{ nullptr };
	struct { Range range{}; } primitive;
	uint32_t instance{ 0 };

public:
	Object() = default;
	Object(ObjectProperty objectMask, Model* model = nullptr, uint32_t instance = 0);

	virtual const utils::DescriptorSet& getDescriptorSet(const utils::FrameCommandBuffer& commandBuffer) const = 0;

	Model* model();
	const Model* model() const;
	uint32_t instanceNumber() const;	// of the model

	ObjectProperty& objectMask();
	const ObjectProperty& objectMask() const;

	// of the model; what has none is one primitive
	uint32_t primitiveCount() const;
	// Gives the primitives their numbers, from first on, and returns the next free one. The graphics do it as the scene
	// changes, drawn or not the object keeps them.
	uint32_t numberPrimitives(uint32_t first);
	uint32_t firstPrimitive() const;
	bool comparePrimitive(uint32_t primitiveIndex) const;

	// How it is drawn: as its model says, or as an object without a model does itself; null - the passes leave it out. There
	// is one description for all the objects of a kind, and it stays where it is as long as the graphics: the pipelines are
	// made and found by it.
	virtual const ObjectShaders* shaders() const;
	// Binds the sets, the ones of the pass and the first one of the object, and draws: the model does it. An object
	// without a model does it itself. firstPrimitive - see Model::render, 0 - the pass writes no numbers.
	virtual void render(const utils::FrameCommandBuffer& commandBuffer, const utils::Pipeline& pipeline,
		const utils::DescriptorSets& descriptorSets, uint32_t firstPrimitive = 0) const;

	// empty - it is always drawn
	virtual math::box worldBoundingBox() const { return {}; }
	// of its parts, for those who want to see them
	virtual std::vector<PlacedBox> worldBoxes() const { return {}; }
};

using Objects = std::vector<interfaces::Object*>;

} // moon::interfaces

#endif // MOON_INTERFACES_OBJECT_H

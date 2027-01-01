#ifndef MOON_INTERFACES_MASKS_GENERATION_H
#define MOON_INTERFACES_MASKS_GENERATION_H

#include <type_traits>

#ifndef FLAG_GENERATOR
#define FLAG_GENERATOR(FlagName, FlagValueEnum)															\
	class FlagName {																					\
	public:																								\
		FlagValueEnum																					\
		using Type = std::underlying_type_t<Value>;														\
																										\
		FlagName() = default;																			\
		FlagName(Value value) : value(value) {}															\
		FlagName(Type value) : value(static_cast<Value>(value)) {}										\
																										\
		operator Value() const { return value; }														\
		explicit operator bool() const = delete;														\
																										\
		bool operator==(FlagName r) const { return value == r.value; }									\
		bool operator!=(FlagName r) const { return value != r.value; }									\
																										\
		bool has(Value type) const { return (value & type) == type; }									\
		bool has_any(Value type) const { return value & type; }											\
		FlagName& set(Value type, bool enable) {														\
			value = static_cast<Value>((value & ~type) | (enable ? type : 0ul));						\
			return *this;																				\
		}																								\
																										\
	private:																							\
		Value value{};																					\
	};

#endif // FLAG_GENERATOR

#endif // MOON_INTERFACES_MASKS_GENERATION_H

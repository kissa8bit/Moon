#ifndef MOON_UTILS_RESULT_H
#define MOON_UTILS_RESULT_H

#include <vulkan.h>

#include <source_location>

namespace moon::utils {

// How a call of the graphics API has ended. Whoever gets it either asks, or lets check throw.
class [[nodiscard]] Result {
private:
    bool isFailed{ false };

protected:
    VkResult code{ VK_SUCCESS };

    Result(VkResult code, bool isFailed);

public:
    Result(VkResult code);

    bool failed() const;
    // throws if it has failed
    void check(const std::source_location& where = std::source_location::current()) const;
};

// The same of a call which works with the window.
class [[nodiscard]] WindowResult : public Result {
public:
    WindowResult(VkResult code);

    // Not a failure: the window has changed, it is time to reset what is made for it.
    bool outdated() const;
};

}
#endif // MOON_UTILS_RESULT_H

#include "result.h"

#include "operations.h"

namespace moon::utils {

namespace {

bool isOutdated(VkResult code) {
    return code == VK_ERROR_OUT_OF_DATE_KHR || code == VK_SUBOPTIMAL_KHR;
}

}

Result::Result(VkResult code, bool isFailed) : isFailed(isFailed), code(code) {}

Result::Result(VkResult code) : Result(code, code != VK_SUCCESS) {}

bool Result::failed() const {
    return isFailed;
}

void Result::check(const std::source_location& where) const {
    if (isFailed) {
        debug::checkResult(code, "in file " + std::string(where.file_name()) + ", line " + std::to_string(where.line()));
    }
}

WindowResult::WindowResult(VkResult code) : Result(code, code != VK_SUCCESS && !isOutdated(code)) {}

bool WindowResult::outdated() const {
    return isOutdated(code);
}

}

#ifndef MOON_UTILS_CHECK_H
#define MOON_UTILS_CHECK_H

#include <string>

namespace moon::utils {

namespace debug {

    // throws if it is false
    bool checkResult(
            bool            result,
            std::string     message);

    void displayError(
            std::string     message);
}

#define CHECK_M(res, message) moon::utils::debug::checkResult(res, "in file " + std::string(__FILE__) + ", line " + std::to_string(__LINE__) + " " + message)

} // moon::utils

#endif // MOON_UTILS_CHECK_H

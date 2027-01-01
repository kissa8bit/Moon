#include "check.h"

#include <iostream>
#include <stdexcept>

#define THROW_EXEPTION

namespace moon::utils {

void debug::displayError(std::string message) {
#ifndef DEBUG_PRINT_DISABLE
    std::cerr << message << std::endl;
#endif
#ifdef THROW_EXEPTION
    throw std::runtime_error(message);
#endif
}

bool debug::checkResult(bool result, std::string message) {
    if (!result){
        debug::displayError(message);
    }
    return result;
}

} // moon::utils

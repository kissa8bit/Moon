#include "workflow.h"

namespace moon::interfaces {

Workflow& Workflow::setDeviceProp(VkPhysicalDevice physical, VkDevice logical){
    physicalDevice = physical;
    device = logical;
    return *this;
}

} // moon::interfaces

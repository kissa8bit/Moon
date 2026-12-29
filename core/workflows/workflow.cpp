#include "workflow.h"

namespace moon::workflows {

Workflow& Workflow::setDeviceProp(VkPhysicalDevice physical, VkDevice logical){
    physicalDevice = physical;
    device = logical;
    return *this;
}

} // moon::workflows

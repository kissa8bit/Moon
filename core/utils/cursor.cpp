#include "cursor.h"

#include <limits>

namespace moon::utils {

void Cursor::create(const PhysicalDevice& device) {
    buffer = Buffer(device, sizeof(CursorBuffer), Buffer::storage, Buffer::Place::host);
}

void Cursor::update(const float& x, const float& y) {
    CursorBuffer cursorBuffer{};
    cursorBuffer.pose.x = x;
    cursorBuffer.pose.y = y;
    cursorBuffer.info.number = std::numeric_limits<uint32_t>::max();
    buffer.copy(&cursorBuffer);
}

const CursorBuffer& Cursor::read() {
    buffer.read(&cursorBuffer);
    return cursorBuffer;
}

Cursor::operator const CursorBuffer& () const {
    return cursorBuffer;
}

ShaderResource Cursor::resource() const {
    return buffer;
}

}

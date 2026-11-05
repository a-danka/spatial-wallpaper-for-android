// Camera model shared by the renderer and the visibility pass (prune.cpp).
#pragma once

#include <cmath>
#include <cstring>

namespace spatial {

// SHARP's PinholeCameraModel: eye at `eye`, looking at (0, 0, focus) with world up -y,
// OpenCV axes. Returns the world->camera matrix, column-major.
inline void lookAt(const float eye[3], float focus, float out[16]) {
    float front[3] = {-eye[0], -eye[1], focus - eye[2]};
    float n = std::sqrt(front[0] * front[0] + front[1] * front[1] + front[2] * front[2]);
    for (float& f : front) f /= n;
    const float up[3] = {0.0f, -1.0f, 0.0f};
    float right[3] = {front[1] * up[2] - front[2] * up[1], front[2] * up[0] - front[0] * up[2],
                      front[0] * up[1] - front[1] * up[0]};
    n = std::sqrt(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]);
    for (float& r : right) r /= n;
    float down[3] = {front[1] * right[2] - front[2] * right[1], front[2] * right[0] - front[0] * right[2],
                     front[0] * right[1] - front[1] * right[0]};
    // Rows of the rotation are right, down, front; translation is -R * eye.
    const float* rows[3] = {right, down, front};
    std::memset(out, 0, 16 * sizeof(float));
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) out[c * 4 + r] = rows[r][c];
        out[12 + r] = -(rows[r][0] * eye[0] + rows[r][1] * eye[1] + rows[r][2] * eye[2]);
    }
    out[15] = 1.0f;
}

}  // namespace spatial

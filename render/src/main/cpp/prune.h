// On-device occlusion pruning and screen crop for the bounded wallpaper camera
// (PLAN.md §5.2 item 2): the desktop pass in tools/convert/spconv/prune.py, evaluated
// at the wallpaper's own framebuffer and framing.
#pragma once

#include <array>
#include <string>
#include <vector>

namespace spatial {

struct PruneParams {
    int width = 0;         // framebuffer the splats are rendered into (after render scale)
    int height = 0;
    float zoom = 1.0f;     // overscan factor on the cover-fit focal length (SplatRenderer::draw)
    float threshold = 4.0f / 255.0f;  // keep splats whose alpha * T reaches this somewhere
    float focus = 0.0f;    // look-at depth (m) to frame and store; 0 = the header's
    float offsetX = 0.0f;  // framing: view centre offset from the photo centre (source px)
    float offsetY = 0.0f;
    std::vector<std::array<float, 3>> eyes;  // eye positions (m) to evaluate
    std::array<float, 3> edges{};  // edgeNearX, edgeNearY, edgeFarMax for the output header
};

struct PruneResult {
    std::string error;  // empty on success
    uint32_t total = 0;
    uint32_t kept = 0;
    double seconds = 0.0;
};

// Reads the .spscene at `in`, keeps the splats that contribute at least `threshold`
// to some pixel from some eye, and writes them (same order, header updated) to `out`.
PruneResult pruneScene(const std::string& in, const std::string& out, const PruneParams& params);

// Automatic depth (PLAN.md section 8): renders views of the scene and counts the pixels
// its splats leave see-through, the disocclusions that open as the eye moves.
struct HoleView {
    std::array<float, 3> eye{};  // m
    float zoom = 1.0f;           // the overscan for this view's depth intensity
};

struct HoleParams {
    int width = 0;  // framebuffer (after render scale)
    int height = 0;
    float focus = 0.0f;    // look-at depth (m); 0 = the header's
    float offsetX = 0.0f;  // framing (source px)
    float offsetY = 0.0f;
    float margin = 0.2f;   // left out of each dimension, half on each side
    float holeTransmittance = 0.1f;  // a pixel is a hole if more than this shows through
    std::vector<HoleView> views;
};

// Per view, the fraction of the inner window's pixels that are holes. Sets `error` on failure.
std::vector<float> measureHoles(const std::string& in, const HoleParams& params, std::string& error);

}  // namespace spatial

#version 450
#extension GL_GOOGLE_include_directive : require
// One 4-vertex triangle strip per visible Gaussian: an instanced indirect draw
// (instance = splat, vertex = corner) over the compacted, still back-to-front array;
// instances rasterise in order, so blending order is kept. The quad spans the ellipse's
// own axes out to its alpha >= 1/255 extent (see splat_project.comp).

#include "common.glsl"

layout(std430, set = 0, binding = 4) readonly buffer Compact { Projected compact[]; };

// Few, 16-bit outputs: this GPU (Mali) writes every per-vertex output to memory, and
// one extra float measured +6 ms per frame at 650k splats. The Gaussian is evaluated in
// the quad's own (eigen) axes, so two interpolated values replace the pixel offset and
// the inverse covariance; the debug mode and cutoff come from push constants.
layout(location = 0) out mediump vec4 vColor;  // linear rgb, opacity
layout(location = 1) out mediump vec2 vQ;      // Mahalanobis coordinates: power = -|vQ|^2 / 2

const vec2 kCorners[4] = vec2[](vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0), vec2(1.0, 1.0));

void main() {
    uint splat = uint(gl_InstanceIndex);
    Projected p = compact[splat];
    vec2 axis1 = p.centreAxis.zw;
    vec2 axis2 = normalize(vec2(-axis1.y, axis1.x)) * p.minorConic.x;
    if (cam.debug.x == 2.0) {  // cost probe: tiny quads
        axis1 = normalize(axis1);
        axis2 = normalize(axis2);
    }
    vec2 corner = kCorners[gl_VertexIndex];
    vec2 offset = corner.x * axis1 + corner.y * axis2;
    vec2 pixel = p.centreAxis.xy + offset;
    // Vulkan NDC: x right, y down, matching OpenCV pixel axes.
    gl_Position = vec4(pixel / cam.viewport.xy * 2.0 - 1.0, 0.0, 1.0);
    // offset = u axis1 + v axis2 with axis1, axis2 along the covariance's eigenvectors, so
    // offset^T Conic offset = u^2 (axis1^T C axis1) + v^2 (axis2^T C axis2): no cross term.
    vec3 conic = p.minorConic.yzw;  // a, b, c of the inverse 2D covariance
    float k1 = sqrt(max(conic.x * axis1.x * axis1.x + 2.0 * conic.y * axis1.x * axis1.y + conic.z * axis1.y * axis1.y, 0.0));
    float k2 = sqrt(max(conic.x * axis2.x * axis2.x + 2.0 * conic.y * axis2.x * axis2.y + conic.z * axis2.y * axis2.y, 0.0));
    vQ = vec2(corner.x * k1, corner.y * k2);
    vColor = vec4(unpackHalf2x16(floatBitsToUint(p.color.x)), unpackHalf2x16(floatBitsToUint(p.color.y)));
}

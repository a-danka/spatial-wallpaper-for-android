#version 450
#extension GL_GOOGLE_include_directive : require
// One 4-vertex triangle strip per visible Gaussian: an instanced indirect draw
// (instance = splat, vertex = corner) over the compacted, still back-to-front array;
// instances rasterise in order, so blending order is kept. The quad spans the ellipse's
// own axes out to its alpha >= 1/255 extent (see splat_project.comp).

#include "common.glsl"

layout(std430, set = 0, binding = 4) readonly buffer Compact { Projected compact[]; };

layout(location = 0) out vec4 vColor;   // linear rgb, opacity
layout(location = 1) out vec2 vOffset;  // pixel offset from the splat centre
layout(location = 2) out vec3 vConic;   // inverse 2D covariance (a, b, c)
layout(location = 3) flat out float vDebug;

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
    vOffset = offset;
    vConic = p.minorConic.yzw;
    vColor = vec4(unpackHalf2x16(floatBitsToUint(p.color.x)), unpackHalf2x16(floatBitsToUint(p.color.y)));
    vDebug = cam.debug.x;
}

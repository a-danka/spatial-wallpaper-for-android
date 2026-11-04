#version 450
// Two triangles per Gaussian from one non-instanced draw (vertex = 6 * splat + corner),
// in the presorted (back-to-front) order of the .spscene file. Mali handles millions
// of 4-vertex instances poorly, so no instancing. splat_project.comp has already
// projected each splat; this only places the 3-sigma quad corners.

struct Projected {
    vec4 centreRadiusA;  // centre (px), radius (px), conic a
    vec4 bcColor;        // conic b, conic c, rgba as 4 x fp16
};

layout(std430, set = 0, binding = 1) readonly buffer ProjectedSplats { Projected projected[]; };

layout(push_constant) uniform Camera {
    mat4 view;
    vec4 intrinsics;
    vec4 viewport;  // width, height, eps2d, splat count
    vec4 debug;     // x: 0 normal, 1 cull all, 2 radius 1 px, 3 flat fragment
} cam;

layout(location = 0) out vec4 vColor;   // linear rgb, opacity
layout(location = 1) out vec2 vOffset;  // pixel offset from the splat centre
layout(location = 2) out vec3 vConic;   // inverse 2D covariance (a, b, c)
layout(location = 3) flat out float vDebug;

const vec2 kCorners[6] = vec2[](
    vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(-1.0, 1.0),
    vec2(-1.0, 1.0), vec2(1.0, -1.0), vec2(1.0, 1.0));

void main() {
    uint splat = uint(gl_VertexIndex) / 6u;
    Projected p = projected[splat];
    float radius = p.centreRadiusA.z;
    if (cam.debug.x == 2.0) radius = min(radius, 1.0);
    if (radius <= 0.0 || cam.debug.x == 1.0) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);  // culled: outside the clip volume
        return;
    }
    vec2 offset = kCorners[uint(gl_VertexIndex) - 6u * splat] * radius;
    vec2 pixel = p.centreRadiusA.xy + offset;
    // Vulkan NDC: x right, y down, matching OpenCV pixel axes.
    gl_Position = vec4(pixel / cam.viewport.xy * 2.0 - 1.0, 0.0, 1.0);
    vOffset = offset;
    vDebug = cam.debug.x;
    vConic = vec3(p.centreRadiusA.w, p.bcColor.x, p.bcColor.y);
    vColor = vec4(unpackHalf2x16(floatBitsToUint(p.bcColor.z)), unpackHalf2x16(floatBitsToUint(p.bcColor.w)));
}

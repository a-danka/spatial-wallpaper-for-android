// Shared declarations for the splat shaders (#include'd; compiled with glslc).

// Per frame, from SplatRenderer::draw.
layout(push_constant) uniform Camera {
    mat4 view;        // world (scene) -> camera, OpenCV axes
    vec4 intrinsics;  // fx, fy, cx, cy in framebuffer pixels
    vec4 viewport;    // width, height, alpha cutoff (1/255 = SHARP's), splat count
    vec4 debug;       // x: 0 normal, 1 cull all, 2 tiny quads, 3 flat fragment; y: 1 / covariance scale;
                      // z: highlight depth (m); w: highlight strength (0 = none)
    vec4 color;       // x: 1 if the splat colours have Display P3 primaries (convert to sRGB);
                      // yzw: the highlight's colour (linear)
} cam;

// Output of splat_project.comp, 48 bytes. The quad is the ellipse's bounding box in
// its own axes, out to where alpha drops below 1/255.
struct Projected {
    vec4 centreAxis;   // centre (px), major half-axis vector (px)
    vec4 minorConic;   // minor half-axis length (px), conic a, b, c
    vec4 color;        // rg, b+opacity as packHalf2x16 bits; z > 0 if visible
};

const uint kGroup = 256u;

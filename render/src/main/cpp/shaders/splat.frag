#version 450
#extension GL_GOOGLE_include_directive : require
// Evaluates the projected Gaussian and outputs premultiplied linear colour; the
// pipeline blends back to front (ONE, ONE_MINUS_SRC_ALPHA) into an sRGB target, so
// blending happens in linear light like SHARP's gsplat renderer.

#include "common.glsl"

layout(location = 0) in mediump vec4 vColor;
layout(location = 1) in mediump vec2 vQ;  // see splat.vert

layout(location = 0) out vec4 outColor;

void main() {
    if (cam.debug.x == 3.0) {  // cost probe: flat colour, no Gaussian
        outColor = vec4(vColor.rgb * 0.05, 0.05);
        return;
    }
    float power = -0.5 * dot(vec2(vQ), vec2(vQ));
    float alpha = min(0.999, vColor.a * exp(power));
    if (alpha < cam.viewport.z) discard;  // the alpha cutoff
    outColor = vec4(vColor.rgb * alpha, alpha);
}

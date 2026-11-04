#version 450
// Evaluates the projected Gaussian and outputs premultiplied linear colour; the
// pipeline blends back to front (ONE, ONE_MINUS_SRC_ALPHA) into an sRGB target, so
// blending happens in linear light like SHARP's gsplat renderer.

layout(location = 0) in vec4 vColor;
layout(location = 1) in vec2 vOffset;
layout(location = 2) in vec3 vConic;
layout(location = 3) flat in float vDebug;  // 3: flat colour, no Gaussian (cost probe)

layout(location = 0) out vec4 outColor;

void main() {
    if (vDebug == 3.0) {
        outColor = vec4(vColor.rgb * 0.05, 0.05);
        return;
    }
    vec2 d = vOffset;
    float power = -0.5 * (vConic.x * d.x * d.x + vConic.z * d.y * d.y) - vConic.y * d.x * d.y;
    if (power > 0.0) discard;
    float alpha = min(0.999, vColor.a * exp(power));
    if (alpha < 1.0 / 255.0) discard;
    outColor = vec4(vColor.rgb * alpha, alpha);
}

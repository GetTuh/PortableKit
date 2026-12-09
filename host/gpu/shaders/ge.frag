#version 450

layout(location = 0) in vec3 frag_texcoord;  // u, v, q
layout(location = 1) in vec4 frag_color;
layout(location = 2) in vec3 frag_specular;
layout(location = 3) in float frag_fog;
layout(location = 4) flat in vec4 frag_uv_rect;
layout(location = 0) out vec4 out_color;

layout(set = 0, binding = 0) uniform sampler2D guest_texture;

// False for pipelines of draws without an alpha test (texture_params.w 0):
// the discard below is then compiled out, so tiled GPUs keep their early
// depth test and hidden surface removal for them.
layout(constant_id = 0) const bool kAlphaTest = true;

// What the draw uses, fixed per pipeline, so the compiler drops the rest: a
// texture read that takes the interpolated coordinates as they are, with no
// division or clamp before it, can be fetched ahead of the shader on tiled
// GPUs (PowerVR), and the branches on the draw's state go away. -1, the
// default, decides all of it per pixel from the push constants instead.
//   bit 0: textured; bits 1-2: texture function (3 for replace and above);
//   bit 3, 4: clamp u, v; bit 5: projective (q); bit 6: the through-mode
//   texel rectangle; bit 7: separate specular; bit 8: fog;
//   bits 9-11: alpha test function.
layout(constant_id = 1) const int kVariant = -1;
const bool kGeneric = kVariant < 0;

layout(push_constant) uniform Push {
    mat4 transform;
    vec4 viewport;
    vec4 texture_params; // x: texture enabled (+2 clamp u, +4 clamp v), y: texture function, z: alpha ref, w: alpha func
    vec4 uv_transform;
    vec4 view_z;
} push;

// Only the fog colour is read here; the block is described in ge.vert.
layout(set = 1, binding = 0) uniform Environment {
    vec4 ambient;
    vec4 fog;
    vec4 fog_color;
} lighting;

void main() {
    vec4 color = frag_color;
    int flags = int(push.texture_params.x + 0.5);
    bool textured = kGeneric ? push.texture_params.x > 0.5 : (kVariant & 1) != 0;
    if (textured) {
        vec2 uv = frag_texcoord.xy;
        // Projection mapping divides by q here, per pixel; q is 1 otherwise.
        if (kGeneric || (kVariant & 32) != 0) {
            float q = abs(frag_texcoord.z) > 1e-7 ? frag_texcoord.z : 1e-7;
            uv /= q;
        }
        if (kGeneric || (kVariant & 64) != 0) uv = clamp(uv, frag_uv_rect.xy, frag_uv_rect.zw);
        // The GE's clamp wrap mode, per axis (texture_params.x bits 1 and 2):
        // the sampler repeats, so the coordinate stays between the centres of
        // the edge texels, which is what clamping to the edge samples.
        bool clamp_u = kGeneric ? (flags & 2) != 0 : (kVariant & 8) != 0;
        bool clamp_v = kGeneric ? (flags & 4) != 0 : (kVariant & 16) != 0;
        if (clamp_u || clamp_v) {
            vec2 half_texel = 0.5 / vec2(textureSize(guest_texture, 0));
            if (clamp_u) uv.x = clamp(uv.x, half_texel.x, 1.0 - half_texel.x);
            if (clamp_v) uv.y = clamp(uv.y, half_texel.y, 1.0 - half_texel.y);
        }
        vec4 texel = texture(guest_texture, uv);
        int function = kGeneric ? int(push.texture_params.y + 0.5) : (kVariant >> 1) & 3;
        if (function == 0) {          // modulate
            color *= texel;
        } else if (function == 1) {   // decal
            color = vec4(mix(color.rgb, texel.rgb, texel.a), color.a);
        } else if (function == 2) {   // blend
            color = vec4(mix(color.rgb, texel.rgb, texel.rgb), color.a * texel.a);
        } else {                      // replace and everything else
            color = texel;
        }
    }

    // A separate specular term is added after texturing, then fog blends
    // towards its colour; neither touches alpha.
    if (kGeneric || (kVariant & 128) != 0) color.rgb = min(color.rgb + frag_specular, vec3(1.0));
    bool fogged = kGeneric ? (int(push.viewport.w + 0.5) & 1) != 0 : (kVariant & 256) != 0;
    if (fogged) color.rgb = mix(lighting.fog_color.rgb, color.rgb, clamp(frag_fog, 0.0, 1.0));

    // PSP alpha test, evaluated per fragment.
    if (!kAlphaTest) {
        out_color = color;
        return;
    }
    int alpha_function = kGeneric ? int(push.texture_params.w + 0.5) : (kVariant >> 9) & 7;
    float reference = push.texture_params.z / 255.0;
    float alpha = color.a;
    bool passed = true;
    if (alpha_function == 1) passed = false;                     // never
    else if (alpha_function == 2) passed = abs(alpha - reference) < 0.002;
    else if (alpha_function == 3) passed = abs(alpha - reference) >= 0.002;
    else if (alpha_function == 4) passed = alpha < reference;
    else if (alpha_function == 5) passed = alpha <= reference;
    else if (alpha_function == 6) passed = alpha > reference;
    else if (alpha_function == 7) passed = alpha >= reference;
    if (!passed) discard;

    out_color = color;
}

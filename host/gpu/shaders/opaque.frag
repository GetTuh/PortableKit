#version 450

// Makes the window's picture opaque. Drawn with only the alpha channel
// writable, over the game frame the blit put in the swapchain image: that
// blit copies the GE's alpha (the PSP's stencil), which a display plane that
// blends by per-pixel alpha shows as dark patches. See
// VulkanRenderer::Impl::opaque_fill.

layout(location = 0) out vec4 color;

void main() {
    color = vec4(0.0, 0.0, 0.0, 1.0);
}

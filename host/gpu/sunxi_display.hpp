#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace portablekit::gpu {

// The game's picture shown straight by an Allwinner display engine (sunxi
// "disp2", as in the A133 of a TrimUI Smart Pro), scaled by its own scaler
// to the panel, in place of a full-size present through Vulkan. Linux only;
// <prefix>_DIRECT_DISPLAY=1 asks for it. Each frame is turned a quarter for
// the panel and written into memory the display engine already maps: the
// unused part of /dev/fb0.
class SunxiDisplay {
public:
    // Null when the device has no such display engine or it is not asked for.
    static std::unique_ptr<SunxiDisplay> open();
    ~SunxiDisplay();
    SunxiDisplay(const SunxiDisplay &) = delete;
    SunxiDisplay &operator=(const SunxiDisplay &) = delete;

    // Whether a picture of that size fits one of the buffers.
    [[nodiscard]] bool fits(std::uint32_t width, std::uint32_t height) const;
    // Shows one landscape picture (rows of width pixels, stride pixels
    // apart; RGBA or BGRA bytes) in the landscape rectangle x, y, w, h of
    // the panel as the player holds it. An overlay of overlay_width x
    // overlay_height RGBA pixels, when given, is laid over its top left.
    // source_uncached: the pixels are in uncached memory, read once in order.
    void show(const std::uint32_t *pixels, std::uint32_t width, std::uint32_t height, std::uint32_t stride, bool bgra,
              bool source_uncached, int x, int y, int w, int h, const std::uint32_t *overlay = nullptr, std::uint32_t overlay_width = 0u,
              std::uint32_t overlay_height = 0u);
    // Takes the layer away: the normal path shows the screen again.
    void hide();
    [[nodiscard]] bool shown() const { return shown_; }
    // The panel's size as the player holds it (landscape).
    [[nodiscard]] std::uint32_t panel_width() const { return panel_height_raw_; }
    [[nodiscard]] std::uint32_t panel_height() const { return panel_width_raw_; }

private:
    SunxiDisplay() = default;
    bool set_layer_on(std::uint32_t channel, std::uint8_t z, bool enable, std::uint64_t address, std::uint32_t width,
                      std::uint32_t height, std::int32_t format, bool turn, int x, int y, int w, int h);

    int disp_ = -1;
    int fb_ = -1;
    std::uint8_t *memory_ = nullptr;
    std::uint64_t memory_size_ = 0u;
    std::uint64_t device_address_ = 0u;  // /dev/fb0's memory as the display engine sees it
    std::uint32_t panel_width_raw_ = 0u;   // the panel's own orientation (portrait on the Smart Pro)
    std::uint32_t panel_height_raw_ = 0u;
    std::uint32_t next_ = 0u;
    bool shown_ = false;
    bool overlay_shown_ = false;
    std::vector<std::uint32_t> scratch_;
};

} // namespace portablekit::gpu

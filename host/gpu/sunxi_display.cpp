#include "sunxi_display.hpp"

#include "profile.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>

#if defined(__linux__) && !defined(__ANDROID__)
#include <fcntl.h>
#include <linux/fb.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace portablekit::gpu {

#if defined(__linux__) && !defined(__ANDROID__)
namespace {

// The disp2 kernel interface (Allwinner's /dev/disp): commands take an array
// of unsigned long, the screen first. Layouts as the Linux 4.9 driver of the
// A133 has them; checked on a TrimUI Smart Pro by reading the system's own
// layer back (DISP_LAYER_GET_CONFIG gives its size, format and address).
constexpr unsigned long kGetScreenWidth = 0x07u;
constexpr unsigned long kGetScreenHeight = 0x08u;
constexpr unsigned long kLayerSetConfig = 0x47u;

struct Rect {
    std::int32_t x, y;
    std::uint32_t width, height;
};
struct RectSize {
    std::uint32_t width, height;
};
struct Rect64 {
    std::int64_t x, y, width, height;  // 32.32 fixed point
};
struct FbInfo {
    std::uint64_t address[3];  // as the display engine sees memory (through its IOMMU)
    RectSize size[3];
    std::uint32_t align[3];
    std::int32_t format;
    std::int32_t color_space;
    std::uint32_t right_eye_address[3];
    std::int32_t premultiplied;
    Rect64 crop;
    std::int32_t flags;
    std::int32_t scan;
};
struct LayerInfo {
    std::int32_t mode;  // 0: a buffer
    std::uint8_t zorder;
    std::uint8_t alpha_mode;  // 1: one alpha for the whole layer
    std::uint8_t alpha_value;
    Rect screen_window;
    std::int32_t stereo_out;
    std::int32_t stereo_mode;
    union {
        std::uint32_t color;
        FbInfo fb;
    };
    std::uint32_t frame_id;
};
struct LayerConfig {
    LayerInfo info;
    std::int32_t enable;
    std::uint32_t channel;
    std::uint32_t layer;
};
static_assert(sizeof(LayerConfig) == 184u, "the A133 driver's disp_layer_config is 184 bytes");

// Formats: ARGB8888 is B, G, R, A in memory; ABGR8888 is R, G, B, A.
constexpr std::int32_t kFormatArgb8888 = 0;
constexpr std::int32_t kFormatAbgr8888 = 1;

// The game on the video channel (it has the better scaler), the overlay on a
// UI channel above it, both above the system's own layer (z 16 on channel 1).
constexpr std::uint32_t kGameChannel = 0u;
constexpr std::uint32_t kOverlayChannel = 2u;
constexpr std::uint8_t kGameZ = 20u;
constexpr std::uint8_t kOverlayZ = 21u;

// Where in /dev/fb0 the buffers go: its first frames (two 1280x720 pictures
// the Vulkan driver presents through) end before 8 MB, and the 64 MB it has
// are otherwise unused on the Smart Pro.
constexpr std::uint64_t kBufferOffset = 48ull << 20u;
constexpr std::uint64_t kBufferBytes = 1ull << 20u;  // up to 512 x 512
constexpr std::uint32_t kGameBuffers = 3u;
constexpr std::uint64_t kOverlayOffset = kBufferOffset + kGameBuffers * kBufferBytes;
constexpr std::uint32_t kOverlayBuffers = 2u;

} // namespace

std::unique_ptr<SunxiDisplay> SunxiDisplay::open() {
    if (!portablekit::env_set("DIRECT_DISPLAY")) return nullptr;
    std::unique_ptr<SunxiDisplay> display(new SunxiDisplay());
    display->disp_ = ::open("/dev/disp", O_RDWR | O_CLOEXEC);
    display->fb_ = ::open("/dev/fb0", O_RDWR | O_CLOEXEC);
    if (display->disp_ < 0 || display->fb_ < 0) {
        std::cout << "[display] no Allwinner display engine (/dev/disp, /dev/fb0): presenting through Vulkan\n";
        return nullptr;
    }
    unsigned long args[4] = {0u, 0u, 0u, 0u};
    const int width = ioctl(display->disp_, kGetScreenWidth, args);
    const int height = ioctl(display->disp_, kGetScreenHeight, args);
    fb_fix_screeninfo fix{};
    if (width <= 0 || height <= 0 || ioctl(display->fb_, FBIOGET_FSCREENINFO, &fix) != 0 ||
        fix.smem_len < kOverlayOffset + kOverlayBuffers * kBufferBytes) {
        std::cout << "[display] the display engine or /dev/fb0 is not as expected: presenting through Vulkan\n";
        return nullptr;
    }
    void *memory = mmap(nullptr, fix.smem_len, PROT_READ | PROT_WRITE, MAP_SHARED, display->fb_, 0);
    if (memory == MAP_FAILED) {
        std::cout << "[display] cannot map /dev/fb0: presenting through Vulkan\n";
        return nullptr;
    }
    display->memory_ = static_cast<std::uint8_t *>(memory);
    display->memory_size_ = fix.smem_len;
    display->device_address_ = fix.smem_start;
    display->panel_width_raw_ = static_cast<std::uint32_t>(width);
    display->panel_height_raw_ = static_cast<std::uint32_t>(height);
    // A layer a crashed run left on screen goes first.
    display->hide();
    std::cout << "[display] the game's picture goes to the display engine directly (" << width << "x" << height
              << " panel, scaled by its own scaler; " << portablekit::env_name("DIRECT_DISPLAY")
              << " unset presents through Vulkan)\n";
    return display;
}

SunxiDisplay::~SunxiDisplay() {
    hide();
    if (memory_ != nullptr) munmap(memory_, memory_size_);
    if (fb_ >= 0) close(fb_);
    if (disp_ >= 0) close(disp_);
}

bool SunxiDisplay::fits(std::uint32_t width, std::uint32_t height) const {
    return width > 0u && height > 0u && width <= 512u && height <= 512u &&
           static_cast<std::uint64_t>(width) * height * 4u <= kBufferBytes;
}

namespace {

bool portrait(std::uint32_t width, std::uint32_t height) { return width < height; }

// Copies a landscape picture into a buffer in the panel's own orientation.
// On a portrait panel held as landscape (the Smart Pro), the picture's
// column u, row v lands at the buffer's column v, row (width - 1 - u),
// worked out from a test pattern photographed on the device. Returns the
// buffer's width and height.
RectSize place(std::uint32_t *destination, const std::uint32_t *source, std::uint32_t width, std::uint32_t height,
               std::uint32_t stride, bool turn, bool swap_red_blue) {
    const auto convert = [swap_red_blue](std::uint32_t pixel) {
        if (!swap_red_blue) return pixel;
        return (pixel & 0xFF00FF00u) | ((pixel & 0xFFu) << 16u) | ((pixel >> 16u) & 0xFFu);
    };
    if (!turn) {
        for (std::uint32_t row = 0; row < height; ++row)
            for (std::uint32_t column = 0; column < width; ++column)
                destination[row * width + column] = convert(source[row * stride + column]);
        return {width, height};
    }
    // In 16x16 tiles: each is gathered in the cache and written out as 16
    // runs of 64 bytes. 0.6 ms a 480x272 frame on the Smart Pro's A53,
    // against 0.9 ms reading whole columns.
    constexpr std::uint32_t kTile = 16u;
    for (std::uint32_t out_row0 = 0; out_row0 < width; out_row0 += kTile) {
        const std::uint32_t rows = std::min(kTile, width - out_row0);
        for (std::uint32_t row0 = 0; row0 < height; row0 += kTile) {
            const std::uint32_t columns = std::min(kTile, height - row0);
            std::uint32_t tile[kTile][kTile];
            for (std::uint32_t i = 0; i < rows; ++i) {
                const std::uint32_t column = width - 1u - (out_row0 + i);
                for (std::uint32_t j = 0; j < columns; ++j)
                    tile[i][j] = convert(source[(row0 + j) * stride + column]);
            }
            for (std::uint32_t i = 0; i < rows; ++i)
                std::memcpy(destination + static_cast<std::size_t>(out_row0 + i) * height + row0, tile[i],
                            columns * sizeof(std::uint32_t));
        }
    }
    return {height, width};
}

} // namespace

void SunxiDisplay::show(const std::uint32_t *pixels, std::uint32_t width, std::uint32_t height, std::uint32_t stride,
                        bool bgra, bool source_uncached, int x, int y, int w, int h, const std::uint32_t *overlay,
                        std::uint32_t overlay_width, std::uint32_t overlay_height) {
    if (!fits(width, height)) return;
    const bool turn = portrait(panel_width_raw_, panel_height_raw_);
    // Uncached memory read in order, once: a turn reads it down columns.
    if (source_uncached) {
        scratch_.resize(static_cast<std::size_t>(stride) * height);
        std::memcpy(scratch_.data(), pixels, scratch_.size() * sizeof(std::uint32_t));
        pixels = scratch_.data();
    }
    // Three buffers: the one shown, the one the engine may still be
    // reading until the next vblank, and the one written now.
    const std::uint32_t index = next_;
    next_ = (next_ + 1u) % kGameBuffers;
    const std::uint64_t offset = kBufferOffset + index * kBufferBytes;
    const RectSize size = place(reinterpret_cast<std::uint32_t *>(memory_ + offset), pixels, width, height, stride,
                                turn, false);
    set_layer_on(kGameChannel, kGameZ, true, device_address_ + offset, size.width, size.height,
                 bgra ? kFormatArgb8888 : kFormatAbgr8888, turn, x, y, w, h);
    if (overlay != nullptr && overlay_width * overlay_height * 4u <= kBufferBytes) {
        const std::uint64_t overlay_offset = kOverlayOffset + (index % kOverlayBuffers) * kBufferBytes;
        // The overlay is RGBA; the game's format decides the layer's.
        const RectSize overlay_size = place(reinterpret_cast<std::uint32_t *>(memory_ + overlay_offset), overlay,
                                            overlay_width, overlay_height, overlay_width, turn, bgra);
        // Twice its size, 8 pixels in from the picture's top left, as the
        // Vulkan path draws it on a 720-line panel.
        const int scale = std::max(1, static_cast<int>(panel_height()) / 360);
        set_layer_on(kOverlayChannel, kOverlayZ, true, device_address_ + overlay_offset, overlay_size.width,
                     overlay_size.height, bgra ? kFormatArgb8888 : kFormatAbgr8888, turn, x + 4 * scale,
                     y + 4 * scale, static_cast<int>(overlay_width) * scale, static_cast<int>(overlay_height) * scale);
        overlay_shown_ = true;
    } else if (overlay_shown_) {
        set_layer_on(kOverlayChannel, kOverlayZ, false, 0u, 0u, 0u, 0, turn, 0, 0, 0, 0);
        overlay_shown_ = false;
    }
    shown_ = true;
}

void SunxiDisplay::hide() {
    if (disp_ < 0) return;
    const bool turn = portrait(panel_width_raw_, panel_height_raw_);
    set_layer_on(kGameChannel, kGameZ, false, 0u, 0u, 0u, 0, turn, 0, 0, 0, 0);
    set_layer_on(kOverlayChannel, kOverlayZ, false, 0u, 0u, 0u, 0, turn, 0, 0, 0, 0);
    shown_ = false;
    overlay_shown_ = false;
}

bool SunxiDisplay::set_layer_on(std::uint32_t channel, std::uint8_t z, bool enable, std::uint64_t address,
                                std::uint32_t width, std::uint32_t height, std::int32_t format, bool turn, int x,
                                int y, int w, int h) {
    LayerConfig config{};
    config.channel = channel;
    config.layer = 0u;
    config.enable = enable ? 1 : 0;
    if (enable) {
        config.info.mode = 0;
        config.info.zorder = z;
        config.info.alpha_mode = 1;
        config.info.alpha_value = 255u;
        // The landscape rectangle in the panel's own coordinates.
        if (turn)
            config.info.screen_window = {y, static_cast<std::int32_t>(panel_height_raw_) - (x + w),
                                         static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(w)};
        else
            config.info.screen_window = {x, y, static_cast<std::uint32_t>(w), static_cast<std::uint32_t>(h)};
        config.info.fb.address[0] = address;
        for (RectSize &size : config.info.fb.size) size = {width, height};
        config.info.fb.format = format;
        config.info.fb.crop = {0, 0, static_cast<std::int64_t>(width) << 32u,
                               static_cast<std::int64_t>(height) << 32u};
    }
    unsigned long args[4] = {0u, reinterpret_cast<unsigned long>(&config), 1u, 0u};
    static bool reported = false;
    if (ioctl(disp_, kLayerSetConfig, args) != 0) {
        if (!reported) std::cout << "[display] the display engine refused a layer\n";
        reported = true;
        return false;
    }
    return true;
}

#else

std::unique_ptr<SunxiDisplay> SunxiDisplay::open() { return nullptr; }
SunxiDisplay::~SunxiDisplay() = default;
bool SunxiDisplay::fits(std::uint32_t, std::uint32_t) const { return false; }
void SunxiDisplay::show(const std::uint32_t *, std::uint32_t, std::uint32_t, std::uint32_t, bool, bool, int, int, int, int,
                        const std::uint32_t *, std::uint32_t, std::uint32_t) {}
void SunxiDisplay::hide() {}

#endif

} // namespace portablekit::gpu

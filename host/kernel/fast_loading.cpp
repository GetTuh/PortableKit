#include "kernel/fast_loading.hpp"

#include "hle/hle_common.hpp"
#include "profile.hpp"
#include "settings/settings.hpp"
#include "adhoc/session.hpp"
#if defined(PORTABLEKIT_HAS_RENDERER)
#include "ui/ui.hpp"
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace portablekit::fast_loading {

namespace {

using Clock = std::chrono::steady_clock;

struct State {
    Detector detector;
    bool buttons_held{};
    // The episode running fast now: when it started, in both clocks.
    Clock::time_point real_start{};
    std::uint64_t emulated_start{};
    // Everything saved in this run.
    double saved_ms{};
    std::uint64_t episodes{};
    // The opening screens running fast (GameProfile::intro_fast_forward_flips).
    std::atomic<std::uint32_t> flips{};
    std::atomic<bool> intro_over{};
    Clock::time_point intro_start{};
};

State &state() {
    static State instance;
    return instance;
}

bool windowed() {
    static const bool value = portablekit::env("NO_RENDER") == nullptr;
    return value;
}

bool intro_running() {
    State &s = state();
    if (s.intro_over.load(std::memory_order_relaxed)) return false;
    static const bool enabled = game().intro_fast_forward_flips > 0u && windowed() &&
                                portablekit::env("NO_INTRO_SKIP") == nullptr && !settings::current().unthrottled;
    if (!enabled) {
        s.intro_over = true;
        return false;
    }
    return true;
}

void end_intro(const char *why) {
    State &s = state();
    if (s.intro_over.load(std::memory_order_relaxed)) return;
    s.intro_over = true;
    const double real_ms = std::chrono::duration<double, std::milli>(Clock::now() - s.intro_start).count();
    std::printf("[intro] opening screens ran fast: %u flips in %.0f ms (%s; %s=1 turns it off)\n", s.flips.load(), real_ms, why,
                portablekit::env_name("NO_INTRO_SKIP").c_str());
    std::fflush(stdout);
}

Guards sample_guards() {
    const settings::Settings &s = settings::current();
    Guards guards;
    guards.enabled = s.fast_loading && !s.unthrottled && windowed();
    guards.buttons_held = state().buttons_held;
    guards.movie = mpeg_active();
    guards.online = adhoc_networking_on() || adhoc_session_active();
    // What only the game can tell, such as a scene that reads the disc in
    // silence while the player watches.
    if (const auto allowed = game().fast_loading_allowed) guards.game = !allowed();
#if defined(PORTABLEKIT_HAS_RENDERER)
    guards.menu = ui::menu_over_game();
#endif
    return guards;
}

void begin_episode() {
    State &s = state();
    s.real_start = Clock::now();
    s.emulated_start = kernel().now_us();
}

void end_episode(Reason reason) {
    State &s = state();
    const double real_ms = std::chrono::duration<double, std::milli>(Clock::now() - s.real_start).count();
    const double emulated_ms = static_cast<double>(kernel().now_us() - s.emulated_start) / 1000.0;
    const double saved = emulated_ms > real_ms ? emulated_ms - real_ms : 0.0;
    s.saved_ms += saved;
    ++s.episodes;
    std::printf("[load] fast %.0f ms of game time in %.0f ms real, %.0f ms saved (%s; %.1f s saved so far)\n",
                emulated_ms, real_ms, saved, reason_name(reason), s.saved_ms / 1000.0);
    std::fflush(stdout);
}

} // namespace

void note_disc_read() { state().detector.disc_read(kernel().now_us()); }

bool note_audio(int peak) {
    // The opening screens' sound would play many times too fast.
    if (intro_running()) return true;
    Detector &detector = state().detector;
    const bool was_fast = detector.fast();
    const bool drop = detector.audio(kernel().now_us(), peak);
    if (was_fast && !detector.fast()) end_episode(detector.reason());
    return drop;
}

void note_buttons(bool held) { state().buttons_held = held; }

void note_flip() {
    State &s = state();
    if (!intro_running()) return;
    if (s.flips++ == 0u) s.intro_start = Clock::now();
    if (s.flips >= game().intro_fast_forward_flips) end_intro("all of them");
}

void update() {
    // A button ends the opening screens' fast run, once they are under way:
    // one still held from starting the game does not.
    if (intro_running() && state().buttons_held && state().flips > 30u) end_intro("a button");
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (intro_running() && ui::menu_over_game()) end_intro("the menu");
#endif
    Detector &detector = state().detector;
    const bool was_fast = detector.fast();
    const bool fast = detector.update(kernel().now_us(), sample_guards());
    if (fast && !was_fast) begin_episode();
    else if (!fast && was_fast) end_episode(detector.reason());
}

bool intro_active() { return !state().intro_over.load(std::memory_order_relaxed) && state().flips > 0u; }

bool active() { return state().detector.fast() || intro_running(); }

} // namespace portablekit::fast_loading

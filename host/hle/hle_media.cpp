// sceDisplay, sceCtrl, sceGe_user, sceAudio and sceSasCore. These keep guest
// timing and callbacks behaving like hardware (vblank-paced input reads, GE
// list completion callbacks, blocking audio output); the drawing and the
// mixing themselves live under gpu/ and audio/.
#include "../profile.hpp"
#include "../thread_name.hpp"
#include "hle_common.hpp"
#include "kernel/stall_watchdog.hpp"
#include "kernel/fast_loading.hpp"
#include "kernel/load_trace.hpp"

#include "overlays.hpp"

#include "audio/audio_sink.hpp"
#include "audio/sas_core.hpp"

#include "psprecomp/common.hpp"

#include "camera_probe.hpp"
#include "camera/camera_input.hpp"
#include "camera/camera_driver.hpp"
#include "input/bindings.hpp"
#include "settings/settings.hpp"
#include "gpu/ge_state.hpp"
#include "perf/frame_stats.hpp"
#if defined(PORTABLEKIT_HAS_RENDERER)
#include "gpu/vulkan_renderer.hpp"
#include "ui/ui.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <thread>
#include <cstring>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <utility>
#include <vector>
#if defined(__linux__)
#include <csignal>
#include <map>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace portablekit {
namespace {

// <prefix>_TRACE_PACING=N prints the calls that pace a game's frames -- the
// flip, the vblank waits, the controller reads and the vcount -- with the
// emulated time, the vblank count, how far into the vblank period the call
// came and the calling thread, N lines of them (3000 when N is not a
// number), from vblank <prefix>_TRACE_PACING_FROM on (0 by default). It is
// what a question like "how many vblanks does this game's frame take, and
// which call waits them" is answered with.
void trace_pacing(const char *call, std::int64_t value = -1) {
    static const long limit = [] {
        const char *text = portablekit::env("TRACE_PACING");
        if (text == nullptr) return 0L;
        const long n = std::strtol(text, nullptr, 10);
        return n > 1 ? n : 3000L;
    }();
    static const std::uint64_t from = [] {
        const char *text = portablekit::env("TRACE_PACING_FROM");
        return text != nullptr ? std::strtoull(text, nullptr, 10) : 0ull;
    }();
    static long lines = 0;
    if (lines >= limit || kernel().vblank_count() < from) return;
    ++lines;
    const std::uint64_t now = kernel().now_us();
    const Thread *thread = kernel().current_thread();
    std::printf("[pacing] %12.3f ms v%-7llu +%5llu us %-20s %s", static_cast<double>(now) / 1000.0,
                static_cast<unsigned long long>(kernel().vblank_count()),
                static_cast<unsigned long long>(now - kernel().last_vblank_us()),
                thread != nullptr ? thread->name.c_str() : "?", call);
    if (value >= 0) std::printf(" %lld", static_cast<long long>(value));
    std::printf("\n");
    if (lines == limit) std::fflush(stdout);
}

constexpr std::uint32_t kEdramBase = 0x04000000u;
constexpr std::uint32_t kEdramSize = 0x00200000u;
constexpr std::uint32_t kAudioSampleRate = 44'100u;

struct DisplayState {
    std::uint32_t mode{};
    std::uint32_t width{480u};
    std::uint32_t height{272u};
    std::uint32_t framebuffer{};
    std::uint32_t buffer_width{};
    std::uint32_t pixel_format{};
};

struct GeCallback {
    std::uint32_t signal_function{};
    std::uint32_t signal_argument{};
    std::uint32_t finish_function{};
    std::uint32_t finish_argument{};
};

struct GeList {
    std::uint32_t pc{};
    std::uint32_t stall{};
    std::int32_t callback{-1};
    bool done{};
};

struct AudioChannel {
    bool reserved{};
    std::uint32_t samples{};
    std::uint32_t format{};
    // Virtual time at which everything handed to this channel has finished
    // playing, and the host ring position its next frames are mixed at.
    std::uint64_t queued_until_us{};
    std::uint64_t cursor{};
};

// Frame skipping keeps the game at full speed when drawing every frame would
// slow it. Each flip measures what a frame took in real time, drawn or
// skipped, against the emulated time it stands for (one vblank, or two for a
// game at 30 frames a second), and skips the share of frames that brings the
// average within it. The skips are spread evenly, never two in a row, so the
// picture loses frames steadily instead of the game stuttering and racing to
// catch up.
struct FrameSkip {
    bool skipping{};       // this game frame draws nothing it redraws every frame
    bool started{};
    std::chrono::steady_clock::time_point last_real{};
    std::uint64_t last_virtual_us{};
    double drawn_ms{};     // average real time of a drawn frame
    double skipped_ms{};   // of a skipped one
    double period_ms{};    // average emulated time of a frame
    double share{};        // of frames to skip, 0 to 0.5
    double owed{};         // skips due, spread over the frames
};

struct MediaState {
    DisplayState display;
    FrameSkip skip;
    std::uint32_t ctrl_cycle{};
    std::uint32_t ctrl_mode{};
    std::map<std::int32_t, GeCallback> ge_callbacks;
    std::int32_t next_ge_callback{};
    std::map<std::uint32_t, GeList> ge_lists;
    std::uint32_t next_ge_list{1u};
    std::array<AudioChannel, 8> audio{};
    // The Output2 channel, reserved through sceAudioOutput2Reserve rather than
    // chosen by the guest. -1 when it has not been reserved.
    std::int32_t output2_channel{-1};
    gpu::GeState ge;
#if defined(PORTABLEKIT_HAS_RENDERER)
    std::unique_ptr<gpu::VulkanRenderer> renderer;
#endif
};

MediaState &media() {
    static MediaState state;
    return state;
}

// <prefix>_PARALLEL_LISTS=1: display lists run on a thread of their own, as a
// PSP's GE runs beside its CPU, while the game's thread goes on with its next
// frame. sceGeListSync and sceGeDrawSync wait for the worker as they wait for
// a PSP's GE, so the list runs beside whatever the game does between
// enqueueing it and waiting for it, which a game written for the PSP already
// keeps clear of what the list reads. Only the calling guest thread waits
// (parallel_lists_yield()); holding the emulation thread starved the game's
// sound and movie threads. <prefix>_PARALLEL_LISTS_SYNC=0 has them
// answer "done" at once instead: more overlap, but the game then rewrites
// vertices a list has yet to read (black triangles). The worker finishes a list
// before the next one starts and before anything else on the game's thread
// touches the GE's state or the renderer (join_lists()); the flip's present
// follows the list on the worker, in order. Only while the render thread
// records (VulkanRenderer::render_thread_active()): that is what lets two
// threads hand the renderer work in turn.
struct ListWorker {
    std::mutex mutex;
    std::condition_variable wake;
    std::condition_variable idle;
    std::deque<std::function<void()>> jobs;
    bool started{};
    bool busy{};
    // Signal and finish callbacks the lists raised, for the game's thread to
    // queue with the kernel.
    std::vector<InterruptCall> interrupts;
};

ListWorker &list_worker() {
    // Never destroyed: its thread may still run at exit.
    static ListWorker *worker = new ListWorker();
    return *worker;
}

thread_local bool tls_list_worker = false;

bool parallel_lists_wanted() {
    static const bool on = [] {
        const char *text = portablekit::env("PARALLEL_LISTS");
        const bool wanted = text != nullptr && *text == '1';
        if (wanted)
            std::cout << "[ge] display lists run beside the game (" << portablekit::env_name("PARALLEL_LISTS")
                      << "=0 turns it off)" << std::endl;
        return wanted;
    }();
    return on;
}

// Whether sceGeListSync and sceGeDrawSync wait for the worker (the default).
bool parallel_lists_sync() {
    static const bool on = [] {
        const char *text = portablekit::env("PARALLEL_LISTS_SYNC");
        return text == nullptr || *text != '0';
    }();
    return on;
}

// Whether a waiting sceGeListSync or sceGeDrawSync blocks only the calling
// guest thread while the worker finishes, as on a PSP, so the game's other
// threads (sound, movies, loading) run meanwhile (the default).
// <prefix>_PARALLEL_LISTS_YIELD=0 has it hold the whole emulation thread.
bool parallel_lists_yield() {
    static const bool on = [] {
        const char *text = portablekit::env("PARALLEL_LISTS_YIELD");
        return text == nullptr || *text != '0';
    }();
    return on;
}

bool parallel_lists_active() {
#if defined(PORTABLEKIT_HAS_RENDERER)
    return parallel_lists_wanted() && media().renderer && media().renderer->available() &&
           media().renderer->render_thread_active();
#else
    return false;
#endif
}

// <prefix>_TRACE_GE_CALLS: the GE calls, and waits for the list worker and
// lists on it that take long.
bool ge_calls_traced() {
    static const bool trace = portablekit::env("TRACE_GE_CALLS") != nullptr;
    return trace;
}
constexpr double kSlowListMs = 30.0;

void list_worker_main() {
    portablekit::name_this_thread("pk-lists");
    tls_list_worker = true;
    ListWorker &worker = list_worker();
    std::unique_lock lock(worker.mutex);
    for (;;) {
        worker.wake.wait(lock, [&worker] { return !worker.jobs.empty(); });
        worker.busy = true;
        while (!worker.jobs.empty()) {
            std::function<void()> job = std::move(worker.jobs.front());
            worker.jobs.pop_front();
            lock.unlock();
            const auto begin = std::chrono::steady_clock::now();
            job();
            if (ge_calls_traced()) {
                const double ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                if (ms > kSlowListMs) std::printf("[gecall] a worker job ran %.1f ms\n", ms);
            }
            lock.lock();
        }
        worker.busy = false;
        worker.idle.notify_all();
    }
}

void post_list_job(std::function<void()> job) {
    ListWorker &worker = list_worker();
    {
        const std::lock_guard guard(worker.mutex);
        if (!worker.started) {
            worker.started = true;
            std::thread(list_worker_main).detach();
        }
        worker.jobs.push_back(std::move(job));
    }
    worker.wake.notify_one();
}

bool lists_idle() {
    ListWorker &worker = list_worker();
    const std::lock_guard guard(worker.mutex);
    return !worker.busy && worker.jobs.empty();
}

void wait_lists_idle() {
    if (tls_list_worker) return;
    ListWorker &worker = list_worker();
    std::unique_lock lock(worker.mutex);
    if (!worker.busy && worker.jobs.empty()) return;
    const perf::Clock::time_point start = perf::Clock::now();
    worker.idle.wait(lock, [&worker] { return !worker.busy && worker.jobs.empty(); });
    perf::add_pacing_time(perf::Clock::now() - start);
    if (ge_calls_traced()) {
        const double ms = std::chrono::duration<double, std::milli>(perf::Clock::now() - start).count();
        if (ms > kSlowListMs) std::printf("[gecall] waited %.1f ms for the list worker\n", ms);
    }
}

// The callbacks lists on the worker raised, to the kernel. On the game's thread.
void deliver_list_interrupts() {
    if (tls_list_worker) return;
    std::vector<InterruptCall> calls;
    {
        ListWorker &worker = list_worker();
        const std::lock_guard guard(worker.mutex);
        calls.swap(worker.interrupts);
    }
    for (InterruptCall &call : calls) kernel().queue_interrupt(std::move(call));
}

// Before the game's thread touches the GE's state or the renderer.
void join_lists() {
    wait_lists_idle();
    deliver_list_interrupts();
}

// Runs a display list: the GE state machine produces draw calls for the
// renderer and raises the guest's signal/finish callbacks in interrupt context.
// A GE block transfer, row by row. A source in a framebuffer the renderer drew
// is written back to guest memory first: the game copies the last frame of a
// hunt this way and textures the quest reward screen's background from it.
void block_transfer(Runtime &rt, const gpu::BlockTransfer &transfer) {
    psprecomp::GuestMemory &memory = rt.memory();
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (media().renderer && media().renderer->available())
        media().renderer->read_back_framebuffer(transfer.source, memory);
#endif
    const std::size_t row_bytes = static_cast<std::size_t>(transfer.width) * transfer.bytes_per_pixel;
    for (std::uint32_t row = 0; row < transfer.height; ++row) {
        const std::uint32_t from =
            transfer.source +
            ((transfer.source_y + row) * transfer.source_stride + transfer.source_x) * transfer.bytes_per_pixel;
        const std::uint32_t to = transfer.destination + ((transfer.destination_y + row) * transfer.destination_stride +
                                                          transfer.destination_x) *
                                                             transfer.bytes_per_pixel;
        const std::uint8_t *source = memory.raw_pointer(from, row_bytes);
        std::uint8_t *destination = memory.raw_pointer(to, row_bytes);
        if (source == nullptr || destination == nullptr) {
            log_once("ge-transfer-range", "[ge] block transfer outside guest memory skipped");
            return;
        }
        std::memmove(destination, source, row_bytes);
    }
#if defined(PORTABLEKIT_HAS_RENDERER)
    // Textures already looked up in this list may have changed.
    if (media().renderer && media().renderer->available()) media().renderer->begin_display_list();
#endif
}

// <prefix>_TRACE_LIST_HAZARDS=1 (Linux, lists on the game's thread): which
// guest memory a display list reads that the game rewrites before its next
// list, which a list running beside the game (<prefix>_PARALLEL_LISTS) could
// read half rewritten. While a list runs, guest RAM is protected so that each
// page it touches faults once and is noted; at its end those pages are
// hashed, and at the next enqueue hashed again. Every 300 lists the changed
// pages are printed as ranges of guest addresses, with how many lists saw each
// change. Pages a host thread touched at the same time (audio) are noted too.
namespace list_hazards {
#if defined(__linux__)
constexpr std::size_t kPage = 4096u;
struct State {
    std::uint8_t *first{};  // first whole page of guest RAM
    std::size_t pages{};
    std::uint32_t guest_first{};
    std::vector<std::uint8_t> touched;
    std::vector<std::pair<std::size_t, std::uint64_t>> hashes;  // page, hash at the list's end
    std::map<std::size_t, std::uint32_t> changed;               // page, lists it changed after
    std::uint32_t lists{};
    struct sigaction previous{};
};
State &state() {
    static State s;
    return s;
}
std::atomic<bool> armed{false};

void on_fault(int signal, siginfo_t *info, void *context) {
    State &s = state();
    auto *address = static_cast<std::uint8_t *>(info->si_addr);
    if (armed.load() && address >= s.first && address < s.first + s.pages * kPage) {
        const std::size_t page = static_cast<std::size_t>(address - s.first) / kPage;
        s.touched[page] = 1u;
        mprotect(s.first + page * kPage, kPage, PROT_READ | PROT_WRITE);
        return;
    }
    // Not ours: the handler there was before, for the fault to run into again.
    sigaction(signal, &s.previous, nullptr);
    (void)context;
}

bool enabled() {
    static const bool on = portablekit::env("TRACE_LIST_HAZARDS") != nullptr;
    return on;
}

std::uint64_t hash_page(const std::uint8_t *page) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < kPage; i += 8u) {
        std::uint64_t word;
        std::memcpy(&word, page + i, 8u);
        h = (h ^ word) * 1099511628211ull;
    }
    return h;
}

void begin(Runtime &rt) {
    State &s = state();
    if (s.first == nullptr) {
        constexpr std::uint32_t kRamBase = 0x08000000u;
        auto *ram = rt.memory().raw_pointer(kRamBase, rt.memory().size());
        const auto start = (reinterpret_cast<std::uintptr_t>(ram) + kPage - 1u) & ~(kPage - 1u);
        const auto end = (reinterpret_cast<std::uintptr_t>(ram) + rt.memory().size()) & ~(kPage - 1u);
        s.first = reinterpret_cast<std::uint8_t *>(start);
        s.pages = (end - start) / kPage;
        s.guest_first = kRamBase + static_cast<std::uint32_t>(start - reinterpret_cast<std::uintptr_t>(ram));
        s.touched.assign(s.pages, 0u);
        struct sigaction action{};
        action.sa_sigaction = on_fault;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        sigaction(SIGSEGV, &action, &s.previous);
        std::cout << "[hazard] tracing the guest memory display lists read, " << s.pages << " pages" << std::endl;
    }
    std::fill(s.touched.begin(), s.touched.end(), 0u);
    armed = true;
    mprotect(s.first, s.pages * kPage, PROT_NONE);
}

void end() {
    State &s = state();
    mprotect(s.first, s.pages * kPage, PROT_READ | PROT_WRITE);
    armed = false;
    s.hashes.clear();
    for (std::size_t page = 0; page < s.pages; ++page)
        if (s.touched[page] != 0u) s.hashes.emplace_back(page, hash_page(s.first + page * kPage));
}

// At the next enqueue: what changed since the last list's end.
void check() {
    State &s = state();
    if (s.first == nullptr) return;
    for (const auto &[page, hash] : s.hashes)
        if (hash_page(s.first + page * kPage) != hash) ++s.changed[page];
    if (++s.lists % 300u != 0u) return;
    std::cout << "[hazard] after " << s.lists << " lists, pages read by a list and rewritten before the next ("
              << s.hashes.size() << " pages read by the last list):\n";
    // Contiguous pages as one range, with the most lists any of them changed after.
    std::size_t run_start = 0u, run_end = 0u;
    std::uint32_t run_most = 0u;
    bool open = false;
    const auto flush = [&] {
        if (!open) return;
        std::printf("  0x%08X-0x%08X  %zu KiB, changed after up to %u lists\n",
                    s.guest_first + static_cast<std::uint32_t>(run_start * kPage),
                    s.guest_first + static_cast<std::uint32_t>(run_end * kPage), (run_end - run_start) * kPage / 1024u, run_most);
        open = false;
    };
    for (const auto &[page, count] : s.changed) {
        if (open && page == run_end) {
            run_end = page + 1u;
            run_most = std::max(run_most, count);
            continue;
        }
        flush();
        run_start = page;
        run_end = page + 1u;
        run_most = count;
        open = true;
    }
    flush();
    std::fflush(stdout);
    s.changed.clear();
}
#else
bool enabled() { return false; }
void begin(Runtime &) {}
void end() {}
void check() {}
#endif
} // namespace list_hazards

void run_ge_list(Runtime &rt, std::uint32_t id) {
    auto found = media().ge_lists.find(id);
    if (found == media().ge_lists.end()) return;
    const perf::Clock::time_point start = perf::Clock::now();
    GeList &list = found->second;
    const GeCallback *callback = nullptr;
    if (const auto cb = media().ge_callbacks.find(list.callback); cb != media().ge_callbacks.end())
        callback = &cb->second;

    media().ge.set_signal_sink([callback](std::uint32_t signal, std::uint32_t pc) {
        if (callback == nullptr) return;
        const bool finish = (signal & 0x10000u) != 0u;
        const std::uint32_t function = finish ? callback->finish_function : callback->signal_function;
        if (function == 0u) return;
        InterruptCall call{};
        call.function = function;
        call.arguments = {signal & 0xFFFFu, finish ? callback->finish_argument : callback->signal_argument, pc, 0u};
        if (tls_list_worker) {
            ListWorker &worker = list_worker();
            const std::lock_guard guard(worker.mutex);
            worker.interrupts.push_back(std::move(call));
            return;
        }
        kernel().queue_interrupt(std::move(call));
    });
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (media().renderer && media().renderer->available()) {
        gpu::VulkanRenderer &renderer = *media().renderer;
        const psprecomp::GuestMemory &memory = rt.memory();
        renderer.begin_display_list();
        media().ge.set_raw_vertices(renderer.gpu_decode(), renderer.check_gpu_decode());
        media().ge.set_draw_sink([&renderer, &memory](gpu::DrawCall &call) { renderer.submit(call, memory); });
        if (media().skip.skipping)
            media().ge.set_skip_draw([&renderer](std::uint32_t address) { return renderer.redrawn_every_frame(address); });
    }
#endif
    media().ge.set_transfer_sink([&rt](const gpu::BlockTransfer &transfer) { block_transfer(rt, transfer); });

    bool finished = false;
    const bool trace_hazards = list_hazards::enabled() && !tls_list_worker;
    if (trace_hazards) list_hazards::begin(rt);
    try {
        const perf::SplitScope split(perf::Split::Lists);
        list.pc = media().ge.execute(rt.memory(), list.pc, list.stall, finished);
    } catch (const psprecomp::Error &error) {
        // A malformed list must not take the whole run down: drop it and carry on.
        log_once("ge-list-error", std::string("[ge] display list aborted: ") + error.what());
        finished = true;
    }
    if (trace_hazards) list_hazards::end();
    list.done = finished;
    media().ge.set_draw_sink(nullptr);
    media().ge.set_skip_draw(nullptr);
    media().ge.set_transfer_sink(nullptr);
    if (tls_list_worker) perf::add_render_thread_time(perf::Clock::now() - start);
    else perf::add_render_time(perf::Clock::now() - start);
}

#if defined(PORTABLEKIT_HAS_RENDERER)
// The mouse's motion since the previous pump, as degrees for the camera
// layer. Added after the flip, so whoever drives the camera takes it in the
// update this frame leads to.
// At each flip: what the frame took, and whether the next one is skipped.
// <prefix>_FRAME_SKIP_SHARE=0.5 skips that share of frames whatever they
// take, to see skipping on a machine that keeps up.
void decide_frame_skip(gpu::VulkanRenderer &renderer, std::chrono::steady_clock::time_point now) {
    FrameSkip &f = media().skip;
    const std::uint64_t virtual_us = kernel().now_us();
    const bool was_skipped = f.skipping;
    f.skipping = false;
    // The opening screens running fast: the GPU, not the game, would hold
    // them back, so seven frames in eight are not drawn.
    if (fast_loading::intro_active()) {
        static std::uint32_t intro_flips = 0u;
        f.skipping = ++intro_flips % 8u != 0u;
        return;
    }
    if (!renderer.can_skip_frames()) {
        f = FrameSkip{};
        return;
    }
    if (!f.started) {
        f.started = true;
        f.last_real = now;
        f.last_virtual_us = virtual_us;
        return;
    }
    const double real_ms = std::chrono::duration<double, std::milli>(now - f.last_real).count();
    const double virtual_ms = static_cast<double>(virtual_us - f.last_virtual_us) / 1000.0;
    f.last_real = now;
    f.last_virtual_us = virtual_us;
    // A pause, a load or a hitch says nothing about the frames around it.
    if (real_ms <= 0.0 || real_ms > 100.0 || virtual_ms <= 0.0 || virtual_ms > 100.0) return;
    const auto average = [](double &value, double sample) { value = value == 0.0 ? sample : value * 0.9 + sample * 0.1; };
    average(was_skipped ? f.skipped_ms : f.drawn_ms, real_ms);
    average(f.period_ms, virtual_ms);
    static const double forced = [] {
        const char *text = portablekit::env("FRAME_SKIP_SHARE");
        return text != nullptr ? std::clamp(std::atof(text), 0.0, 0.5) : -1.0;
    }();
    if (forced >= 0.0) {
        f.share = forced;
    } else if (settings::current().half_rate) {
        // Limit to 30 fps: every other frame while the game makes 60, as a
        // game made for 30 draws; none while it makes 30 itself (its movies
        // and menus), which would leave 15.
        f.share = f.period_ms < 25.0 ? 0.5 : 0.0;
    } else {
        // The share s of skipped frames that makes the average fit the
        // period: (1 - s) * drawn + s * skipped = period. A skipped frame not
        // measured yet is taken to cost half a drawn one.
        const double skipped = f.skipped_ms > 0.0 ? f.skipped_ms : f.drawn_ms * 0.5;
        const double saving = f.drawn_ms - skipped;
        // Two percent of slack, so a game that just keeps up is left alone.
        const double over = f.drawn_ms - f.period_ms * 1.02;
        f.share = over > 0.0 && saving > 0.0 ? std::clamp(over / saving, 0.0, 0.5) : 0.0;
    }
    f.owed = std::min(f.owed + f.share, 1.0);
    if (!was_skipped && f.owed >= 1.0) {
        f.owed -= 1.0;
        f.skipping = true;
    }
}

void feed_mouse(gpu::VulkanRenderer &renderer) {
    const settings::Settings &s = settings::current();
    // A drag on the touch screen: Touch camera speed degrees for the screen's
    // height, slowed while aiming as the mouse is.
    const gpu::MouseMotion drag = renderer.take_touch_motion();
    if (drag.x != 0.0f || drag.y != 0.0f) {
        const float scale = camera::game_camera_degrees_per_second() / std::max(s.camera_speed, 1.0f);
        const float degrees = s.touch_camera_speed * scale;
        camera::add_motion(camera::Source::Touch, drag.x * degrees, drag.y * degrees);
    }
    const gpu::MouseMotion motion = renderer.take_mouse_motion();
    if (motion.x == 0.0f && motion.y == 0.0f) return;
    // While a bow or a bowgun aims, Aim speed's share of Camera speed, as
    // for the stick.
    const float scale = camera::game_camera_degrees_per_second() / std::max(s.camera_speed, 1.0f);
    const input::MouseTurn turn =
        input::mouse_turn(motion.x, motion.y, s.mouse_sensitivity, s.invert_mouse_x, s.invert_mouse_y, scale);
    camera::add_motion(camera::Source::Mouse, turn.yaw, turn.pitch);
    static const bool trace = portablekit::env("TRACE_PAD") != nullptr;
    if (trace)
        std::cout << "[pad] mouse " << motion.x << "," << motion.y << " -> " << turn.yaw << "," << turn.pitch
                  << " degrees" << std::endl;
}
#endif

// The emulated time of the vblank the frame being flipped started from. A
// game at 30 frames a second starts a frame every other vblank, when its
// vblank handler has counted two since the last one; the flip comes when the
// frame's code has run, and on a slower machine that is often after the
// vblank between, so the latest vblank is not the frame's own. Frames are
// kept on a grid of the game's frame (GameProfile::frame_vblanks) from the
// one before: the latest start on that grid not after the latest vblank. A
// flip that comes before a whole step, or two steps late, starts the grid
// again at its latest vblank.
std::uint64_t frame_start_us(std::uint64_t latest_vblank_us) {
    static std::uint64_t previous = 0u;
    static bool known = false;
    static const std::uint64_t kStep = std::max<std::uint64_t>(portablekit::game().frame_vblanks, 1u) * kVBlankPeriodUs;
    std::uint64_t start = latest_vblank_us;
    if (known && latest_vblank_us >= previous + kStep && latest_vblank_us < previous + 3u * kStep)
        start = previous + kStep * ((latest_vblank_us - previous) / kStep);
    previous = start;
    known = true;
    return start;
}

void present_frame(Runtime &rt) {
    load_trace::note_flip();
    fast_loading::note_flip();
    // Overlays are swapped between frames; re-check before drawing the next one.
    revalidate_overlays(rt);
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (!media().renderer || !media().renderer->available()) {
        perf::end_frame(kernel().now_us());
        return;
    }
    gpu::VulkanRenderer &renderer = *media().renderer;
    static const bool pump_set = [&rt] {
        // A stalled game still answers closing the window and SIGTERM.
        stall_watchdog::set_stalled_pump([&rt] {
            if (media().renderer && !media().renderer->pump_events()) {
                std::cerr << "[stall] the window was closed while the game stalled; stopping" << std::endl;
                rt.stop("window closed");
            }
        });
        return true;
    }();
    (void)pump_set;
    // The guest passes a VRAM offset when the high byte is zero.
    const std::uint32_t address = (media().display.framebuffer & 0xFF000000u) == 0u
                                      ? (media().display.framebuffer | 0x04000000u)
                                      : media().display.framebuffer;
    const perf::Clock::time_point present_start = perf::Clock::now();
    // The GE only draws into VRAM, so a framebuffer in main memory was
    // written by the CPU (the movie player's sceJpegCsc) and has to be shown
    // from memory.
    constexpr std::uint32_t kPixelFormat8888 = 3u;
    const DisplayState &display = media().display;
    const bool cpu_picture = (address & 0x1F000000u) != kEdramBase && display.pixel_format == kPixelFormat8888;
    // With the lists beside the game, the present follows the frame's list on
    // the list worker, unless this flip needs the renderer here: a picture
    // the CPU drew, or the interface to draw over the game.
    const bool parallel = parallel_lists_active() && !cpu_picture && !ui::over_game_uses_renderer();
    if (!parallel) join_lists();
    if (cpu_picture) {
        const std::size_t bytes = static_cast<std::size_t>(display.buffer_width) * display.height * 4u;
        renderer.upload_frame(address, rt.memory().raw_pointer(address, bytes), display.width, display.height,
                              display.buffer_width);
    }
    // With nothing to draw it only moves the input script on.
    ui::draw_over_game();
    bool presented = false;
    if (parallel) {
        const bool fast = fast_loading::active();
        const bool skipping = media().skip.skipping;
        const auto moment = kernel().real_time_of(frame_start_us(kernel().last_vblank_us()));
        post_list_job([&rt, &renderer, address, fast, skipping, moment, present_start] {
            renderer.write_back_frame(rt.memory());
            renderer.set_fast_forward(fast);
            if (skipping) renderer.skip_flip();
            else (void)renderer.present(address, moment);
            decide_frame_skip(renderer, present_start);
            probe::camera_frame(rt, media().ge.view_matrix_source());
        });
        presented = !skipping;
    } else {
        renderer.write_back_frame(rt.memory());
        // A load running fast flips far more often than the display refreshes.
        renderer.set_fast_forward(fast_loading::active());
        // The real time the frame stands for, which frame interpolation spaces
        // its presents by: that of the vblank the game's frame started from.
        if (media().skip.skipping) renderer.skip_flip();
        else presented = renderer.present(address, kernel().real_time_of(frame_start_us(kernel().last_vblank_us())));
        decide_frame_skip(renderer, present_start);
        // The frame's camera has been measured by now, so the hunt for the guest
        // variables behind it can compare RAM against it.
        probe::camera_frame(rt, media().ge.view_matrix_source());
    }
    // The game's flip is the camera's frame: the camera update runs once
    // between two flips, however many presents interpolation adds. The stick is
    // already shaped and inverted by the input layer; its rate becomes degrees
    // over the real time since the previous flip.
    {
        static perf::Clock::time_point previous_flip = present_start;
        const float seconds = std::chrono::duration<float>(present_start - previous_flip).count();
        previous_flip = present_start;
        camera::set_rate(camera::Source::Stick, (static_cast<int>(renderer.pad().right_x) - 0x80) / 127.0f,
                         (static_cast<int>(renderer.pad().right_y) - 0x80) / 127.0f);
        camera::game_camera_frame(rt);
        // The view's shape follows the picture's: the game builds its next
        // projection with the aspect ratio of the target it will draw into.
        camera::game_aspect_frame(rt, renderer.game_aspect());
        camera::advance(seconds, camera::game_camera_degrees_per_second());
    }
    perf::add_render_time(perf::Clock::now() - present_start);
    // A frame ends when its image has been handed to the swapchain, or with
    // frame interpolation when the presents after it are scheduled.
    perf::end_frame(kernel().now_us(), presented);

    // Optional frame capture, independent of the window.
    static const char *screenshot_dir = portablekit::env("SCREENSHOT_DIR");
    static const std::uint64_t screenshot_every = [] {
        const char *text = portablekit::env("SCREENSHOT_EVERY");
        return text != nullptr ? std::strtoull(text, nullptr, 10) : 60ull;
    }();
    // With the lists beside the game, every screenshot_every-th flip, once
    // the worker has presented it.
    static std::uint64_t flips = 0u;
    ++flips;
    const bool capture_due = parallel ? flips % std::max<std::uint64_t>(screenshot_every, 1u) == 0u
                                      : screenshot_every != 0u && renderer.frames_presented() % screenshot_every == 0u;
    if (screenshot_dir != nullptr && screenshot_every != 0u && capture_due) {
        join_lists();
        const std::string path = std::string(screenshot_dir) + "/frame_" +
                                 std::to_string(renderer.frames_presented()) + ".bmp";
        if (renderer.capture_frame(path)) {
            std::cout << "[render] frame " << renderer.frames_presented() << " (" << renderer.draws_submitted()
                      << " draws, game time " << kernel().now_us() / 1000u << " ms) -> " << path << "\n";
        } else {
            // A capture that fails silently reads as "the game drew nothing",
            // which is a different problem entirely and sends you looking in
            // the wrong place.
            log_once("capture-failed", "[render] cannot capture the frame to " + path +
                                           "; no further capture is reported");
        }
    }
    const bool window_open = renderer.pump_events();
    feed_mouse(renderer);
    if (!window_open) {
        rt.stop("window closed");
    } else if (ui::take_quit_request()) {
        rt.stop("quit from the menu");
    } else if (!ui::menu_over_game() && ui::menu_requested()) {
        join_lists();
        if (ui::menu_pauses()) {
            // The menu pauses the game: guest code and emulated time stand
            // still while it runs in here, and the device stops playing.
            renderer.pause_interpolation();
            audio::AudioSink::instance().set_paused(true);
            stall_watchdog::note_menu(true);
            const bool keep_playing = ui::run_menu();
            stall_watchdog::note_menu(false);
            audio::AudioSink::instance().set_paused(false);
            // Resume at normal speed rather than racing to make up the pause,
            // and keep the pause out of the frame statistics.
            kernel().resync_real_time();
            perf::restart_measurement();
            if (!keep_playing) rt.stop("quit from the menu");
        } else {
            // The game keeps running, sound and pacing included; the menu is
            // drawn over each frame and takes all input until it closes.
            ui::open_menu_over_game();
        }
    }
#else
    (void)rt;
    perf::end_frame(kernel().now_us());
#endif
}

// One sample of the pad, as the game reads it.
struct CtrlSample {
    std::uint32_t buttons = 0u;
    std::uint8_t analog_x = 0x80u;
    std::uint8_t analog_y = 0x80u;
    std::uint8_t right_x = 0x80u;
    std::uint8_t right_y = 0x80u;
};

CtrlSample sample_ctrl() {
    CtrlSample sample;
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (media().renderer && media().renderer->available()) {
        // The pad as it is now, not as it was at the last flip (#8).
        // <prefix>_PAD_AT_FLIP keeps the state of the flip, as before.
        static const bool at_flip = portablekit::env("PAD_AT_FLIP") != nullptr;
        if (!at_flip) media().renderer->sample_pad();
        const gpu::PadState pad = media().renderer->pad();
        sample.buttons = pad.buttons;
        stall_watchdog::note_pad(sample.buttons);
        fast_loading::note_buttons(sample.buttons != 0u);
        sample.analog_x = pad.analog_x;
        sample.analog_y = pad.analog_y;
        sample.right_x = pad.right_x;
        sample.right_y = pad.right_y;
        // Keep the game's digital commands neutral while the analog
        // camera consumes these axes: otherwise the game's one-shot
        // vertical command fires from the same push and glides the camera
        // against what the port is doing. The physical D-pad stays available.
        if (camera::game_camera_driving()) {
            sample.right_x = 0x80u;
            sample.right_y = 0x80u;
        } else if (camera::game_camera_aim_boost()) {
            // Past the dead zone, any push reaches the game at full
            // length in the same direction, so its aim steps and the
            // driver decides how far. With the stick idle, the mouse's
            // direction stands in for it.
            int dx = static_cast<int>(sample.right_x) - 0x80;
            int dy = static_cast<int>(sample.right_y) - 0x80;
            if (dx == 0 && dy == 0) {
                if (const auto mouse = camera::game_camera_mouse_aim()) {
                    dx = static_cast<int>(std::lround(mouse->x * 127.0f));
                    dy = static_cast<int>(std::lround(mouse->y * 127.0f));
                }
            }
            const float length = std::sqrt(static_cast<float>(dx * dx + dy * dy));
            if (length > 0.0f) {
                sample.right_x = static_cast<std::uint8_t>(std::clamp(0x80 + static_cast<int>(std::lround(dx * 127.0f / length)), 0, 255));
                sample.right_y = static_cast<std::uint8_t>(std::clamp(0x80 + static_cast<int>(std::lround(dy * 127.0f / length)), 0, 255));
            }
        } else if (sample.right_x == 0x80u && sample.right_y == 0x80u &&
                   settings::current().right_stick == settings::RightStick::Camera) {
            // The game's own camera: the mouse switches its turn on while
            // it moves sideways. Not in the D-pad mode, where the same
            // bits move cursors in the game's menus.
            if (const int turn = camera::game_camera_mouse_stock_turn()) sample.right_x = turn > 0 ? 0xFFu : 0x01u;
        }
    }
#endif
    return sample;
}

// Writes `count` SceCtrlData entries of the same sample.
void write_ctrl_buffer(psprecomp::GuestMemory &memory, std::uint32_t address, std::uint32_t count,
                       const CtrlSample &sample) {
    for (std::uint32_t i = 0; i < count; ++i) {
        const std::uint32_t entry = address + i * 16u;
        memory.store32(entry, static_cast<std::uint32_t>(kernel().now_us()));
        memory.store32(entry + 4u, sample.buttons);
        memory.store8(entry + 8u, sample.analog_x);
        memory.store8(entry + 9u, sample.analog_y);
        // Bytes 10 and 11 are the HD release's second stick, not padding.
        // Leaving them zero reads as a full diagonal deflection and turns
        // the camera every frame; 0x80 is the centre the guest tests for.
        memory.store8(entry + 10u, sample.right_x);
        memory.store8(entry + 11u, sample.right_y);
        for (std::uint32_t j = 12u; j < 16u; ++j) memory.store8(entry + j, 0u);
    }
}

// The latch: which buttons went down and which came up since the game last
// read it. The PSP samples the pad once a vblank and accumulates the edges
// between reads, so a press shorter than the game's frame is still seen.
struct CtrlLatch {
    bool sampling = false;
    std::uint32_t previous = 0u;
    std::uint32_t make = 0u;
    std::uint32_t release = 0u;
    std::uint32_t samples = 0u;
};

CtrlLatch &ctrl_latch() {
    static CtrlLatch latch;
    return latch;
}

void sample_latch() {
    CtrlLatch &latch = ctrl_latch();
    const std::uint32_t now = sample_ctrl().buttons;
    latch.make |= now & ~latch.previous;
    latch.release |= latch.previous & ~now;
    latch.previous = now;
    ++latch.samples;
}

// SceCtrlLatch: make, break, press, release. Reading it starts the next
// accumulation. Returns the number of samples since the last read.
std::uint32_t read_latch(psprecomp::GuestMemory &memory, std::uint32_t address) {
    CtrlLatch &latch = ctrl_latch();
    if (!latch.sampling) {
        // Start sampling the first time a game asks; until then there were
        // no edges to see.
        latch.sampling = true;
        latch.previous = sample_ctrl().buttons;
        kernel().add_vblank_hook(sample_latch);
    }
    if (address != 0u) {
        memory.store32(address, latch.make);
        memory.store32(address + 4u, latch.release);
        memory.store32(address + 8u, latch.previous);
        memory.store32(address + 12u, ~latch.previous);
    }
    const std::uint32_t samples = latch.samples;
    latch.make = 0u;
    latch.release = 0u;
    latch.samples = 0u;
    return samples;
}

bool ctrl_reads_wait() {
    static const bool value = portablekit::env("CTRL_READ_WAITS") != nullptr;
    return value;
}

// Samples the pad has taken since the game last read the buffer: one a
// vblank, at most the 64 the PSP's ring holds.
std::uint32_t &ctrl_unread() {
    static std::uint32_t unread = 0u;
    return unread;
}

// Set while a read waits for the next sample: that sample is the read's.
bool &ctrl_read_waiting() {
    static bool waiting = false;
    return waiting;
}

// Takes up to `count` of the samples not read yet, and returns how many.
// Counting starts at the first read, as sampling does on the PSP once a game
// asks for it; until then a read waits for the next vblank.
std::uint32_t take_ctrl_samples(std::uint32_t count) {
    static bool counting = false;
    if (!counting) {
        counting = true;
        kernel().add_vblank_hook([] {
            if (std::exchange(ctrl_read_waiting(), false)) return;
            ctrl_unread() = std::min<std::uint32_t>(ctrl_unread() + 1u, 64u);
        });
    }
    if (ctrl_reads_wait()) return 0u;
    const std::uint32_t taken = std::min(ctrl_unread(), count);
    ctrl_unread() = 0u;
    return taken;
}

void register_display_ctrl(HleRegistrar &hle) {
    hle.add("sceDisplay", "sceDisplaySetMode", [](Runtime &, AllegrexContext &ctx) {
        media().display.mode = arg(ctx, 0);
        media().display.width = arg(ctx, 1);
        media().display.height = arg(ctx, 2);
        kernel().finish(ctx, 0u);
    });
    // The guest flipping the framebuffer is the end of a frame.
    //
    // The display reads the framebuffer at the vblank, so setting the buffer
    // already set, within the same vblank period and with nothing drawn since,
    // shows nothing new: it is not presented again. A game seen setting it
    // ten times a frame paid for ten presents, about 10 ms each on MoltenVK,
    // which the busy clock then made up with a 100 ms hold. <prefix>_PRESENT_EVERY_FLIP presents every call, as
    // before.
    hle.add("sceDisplay", "sceDisplaySetFrameBuf", [](Runtime &rt, AllegrexContext &ctx) {
        DisplayState &display = media().display;
        const bool same_buffer = display.framebuffer == arg(ctx, 0) && display.buffer_width == arg(ctx, 1) &&
                                 display.pixel_format == arg(ctx, 2);
        display.framebuffer = arg(ctx, 0);
        display.buffer_width = arg(ctx, 1);
        display.pixel_format = arg(ctx, 2);
        trace_pacing("sceDisplaySetFrameBuf");
        stall_watchdog::note_frame();
        static const bool every_flip = portablekit::env("PRESENT_EVERY_FLIP") != nullptr;
        static std::uint64_t presented_vblank = ~0ull;
        static std::uint64_t presented_draws = ~0ull;
        std::uint64_t draws = 0u;
#if defined(PORTABLEKIT_HAS_RENDERER)
        if (media().renderer) draws = media().renderer->draws_submitted();
#endif
        if (every_flip || !same_buffer || presented_vblank != kernel().vblank_count() || presented_draws != draws) {
            present_frame(rt);
            presented_vblank = kernel().vblank_count();
#if defined(PORTABLEKIT_HAS_RENDERER)
            presented_draws = media().renderer ? media().renderer->draws_submitted() : 0u;
#endif
        }
        // At most one flip a vblank for a game that asks for it
        // (GameProfile::flips_wait_for_vblank).
        static const bool limit = portablekit::game().flips_wait_for_vblank && !portablekit::env_set("FLIP_UNLIMITED");
        static std::uint64_t flipped_vblank = ~0ull;
        const std::uint64_t vblank = kernel().vblank_count();
        const bool again = flipped_vblank == vblank;
        // The vblank at which the game goes on after this flip.
        std::uint64_t release = limit && again ? vblank + 1u : vblank;
        // Limit to 30 fps, for a game that steps by the time a frame took
        // (GameProfile::half_rate_holds_flips): two vblanks or more between
        // the moments the game goes on. A frame that took longer waits for
        // nothing.
        static std::uint64_t released_vblank = 0u;
        static const bool holds = portablekit::game().half_rate_holds_flips;
        const settings::Settings &player = settings::current();
        if (holds && player.half_rate && !player.unthrottled)
            release = std::max(release, released_vblank + 2u);
        released_vblank = release;
        flipped_vblank = std::max(again ? vblank + 1u : vblank, release);
        if (release > vblank) {
            WaitState wait{};
            wait.type = WaitType::VBlank;
            // Kernel::on_vblank counts a wait for several vblanks down.
            wait.object = static_cast<SceUID>(release - vblank);
            kernel().block(ctx, wait, 0u);
            return;
        }
        kernel().finish(ctx, 0u);
    });

    // When pad input cancels the console's idle timer: there is none here.
    hle.add("sceCtrl", "sceCtrlSetIdleCancelThreshold", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, 0u);
    });
    hle.add("sceCtrl", "sceCtrlSetSamplingCycle", [](Runtime &, AllegrexContext &ctx) {
        const std::uint32_t previous = media().ctrl_cycle;
        media().ctrl_cycle = arg(ctx, 0);
        kernel().finish(ctx, previous);
    });
    hle.add("sceCtrl", "sceCtrlSetSamplingMode", [](Runtime &, AllegrexContext &ctx) {
        const std::uint32_t previous = media().ctrl_mode;
        media().ctrl_mode = arg(ctx, 0);
        // The mode is recorded but not acted on: the game subtracts 128 from Lx
        // unconditionally, so reporting the neutral 0x80 is right in both modes.
        if (portablekit::env("TRACE_PAD") != nullptr && media().ctrl_mode != previous)
            std::cout << "[pad] sceCtrlSetSamplingMode " << media().ctrl_mode << "\n";
        kernel().finish(ctx, previous);
    });
    // Reading the controller buffer returns the samples taken since the last
    // read, and waits for the next one only when there are none. The PSP
    // samples the pad once a vblank into a ring the read drains, so a game
    // that reads once a frame, after a vblank has passed, is not held up by
    // it: Purun's main loop reads it straight after the flip, and waiting
    // there cost it a vblank a frame. <prefix>_CTRL_READ_WAITS=1 always
    // waits for the next vblank, as the framework did before.
    hle.add("sceCtrl", "sceCtrlReadBufferPositive", [](Runtime &rt, AllegrexContext &ctx) {
        const std::uint32_t count = std::clamp<std::uint32_t>(arg(ctx, 1), 1u, 64u);
        const std::uint32_t unread = take_ctrl_samples(count);
        trace_pacing("sceCtrlReadBufferPositive", unread);
        if (unread != 0u) {
            write_ctrl_buffer(rt.memory(), arg(ctx, 0), unread, sample_ctrl());
            kernel().finish(ctx, unread);
            return;
        }
        write_ctrl_buffer(rt.memory(), arg(ctx, 0), count, sample_ctrl());
        ctrl_read_waiting() = true;
        WaitState wait{};
        wait.type = WaitType::VBlank;
        kernel().block(ctx, wait, count);
    });
    // Peeking returns the latest sample at once.
    hle.add("sceCtrl", "sceCtrlPeekBufferPositive", [](Runtime &rt, AllegrexContext &ctx) {
        const std::uint32_t count = std::clamp<std::uint32_t>(arg(ctx, 1), 1u, 64u);
        write_ctrl_buffer(rt.memory(), arg(ctx, 0), count, sample_ctrl());
        kernel().finish(ctx, count);
    });
    hle.add("sceCtrl", "sceCtrlPeekLatch", [](Runtime &rt, AllegrexContext &ctx) {
        kernel().finish(ctx, read_latch(rt.memory(), arg(ctx, 0)));
    });
    // Reading the latch returns the edges gathered since the last read and
    // starts gathering again; unlike reading the buffer it never waits.
    // Waiting here cost Purun, which reads the latch once a frame after the
    // buffer, a second vblank a frame (20 frames a second where its loop
    // allows 60). <prefix>_CTRL_READ_WAITS=1 waits for the next vblank, as
    // the framework did before.
    hle.add("sceCtrl", "sceCtrlReadLatch", [](Runtime &rt, AllegrexContext &ctx) {
        const std::uint32_t samples = read_latch(rt.memory(), arg(ctx, 0));
        trace_pacing("sceCtrlReadLatch", samples);
        if (!ctrl_reads_wait()) {
            kernel().finish(ctx, samples);
            return;
        }
        WaitState wait{};
        wait.type = WaitType::VBlank;
        kernel().block(ctx, wait, std::max(samples, 1u));
    });
}

// How long the display's vertical blank lasts at the start of each 16.683 ms
// period: 14 of its 286 lines.
constexpr std::uint64_t kVBlankDurationUs = kVBlankPeriodUs * 14u / 286u;

// Waiting for the display to start its vertical blank, which is how a game
// paces its frame loop. Without these the loop spins: a stub returns at once,
// the game draws again, and nothing else ever gets the processor.
void register_vblank_waits(HleRegistrar &hle) {
    const auto wait_for_vblank = [](Runtime &, AllegrexContext &ctx) {
        trace_pacing("sceDisplayWaitVblankStart");
        WaitState wait{};
        wait.type = WaitType::VBlank;
        kernel().block(ctx, wait, 0u);
    };
    hle.add("sceDisplay", "sceDisplayWaitVblankStart", wait_for_vblank);
    // The CB forms also run the thread's pending callbacks. The kernel runs
    // them at the next scheduling point either way, so they wait the same.
    hle.add("sceDisplay", "sceDisplayWaitVblankStartCB", wait_for_vblank);
    // MultiCB waits for that many vblanks: the wait's object counts them
    // down (Kernel::on_vblank). Tenkawa waits two at a time while it loads a
    // fight.
    hle.add("sceDisplay", "sceDisplayWaitVblankStartMultiCB", [](Runtime &, AllegrexContext &ctx) {
        trace_pacing("sceDisplayWaitVblankStartMultiCB", arg(ctx, 0));
        WaitState wait{};
        wait.type = WaitType::VBlank;
        wait.object = static_cast<SceUID>(std::max<std::uint32_t>(arg(ctx, 0), 1u));
        kernel().block(ctx, wait, 0u);
    });
    hle.add("sceDisplay", "sceDisplayWaitVblank", [](Runtime &, AllegrexContext &ctx) {
        trace_pacing("sceDisplayWaitVblank");
        static const bool returns = portablekit::env("VBLANK_WAIT_RETURNS") != nullptr;
        if (returns || kernel().now_us() - kernel().last_vblank_us() < kVBlankDurationUs) {
            kernel().finish(ctx, 1u);
            return;
        }
        WaitState wait{};
        wait.type = WaitType::VBlank;
        kernel().block(ctx, wait, 0u);
    });
    // sceDisplayGetFramePerSec() -> float in $f0: the refresh rate, 60000/1001
    // (59.94) on a PSP. God of War (UCES00842) and Patapon (UCES00995) ask.
    hle.add("sceDisplay", "sceDisplayGetFramePerSec", [](Runtime &, AllegrexContext &ctx) {
        ctx.fpr[0] = 60000.0f / 1001.0f;
        kernel().finish(ctx, 0u);
    });
    // sceDisplayGetFrameBuf(void **top, int *width, int *format, sync): what
    // sceDisplaySetFrameBuf was last given.
    hle.add("sceDisplay", "sceDisplayGetFrameBuf", [](Runtime &rt, AllegrexContext &ctx) {
        auto &memory = rt.memory();
        if (arg(ctx, 0) != 0u) memory.store32(arg(ctx, 0), media().display.framebuffer);
        if (arg(ctx, 1) != 0u) memory.store32(arg(ctx, 1), media().display.buffer_width);
        if (arg(ctx, 2) != 0u) memory.store32(arg(ctx, 2), media().display.pixel_format);
        kernel().finish(ctx, 0u);
    });
    // The display's position in its frame, from emulated time since the last
    // vblank: 286 lines a frame, the last 14 of them the vertical blank.
    // Chinatown Wars and Vice City Stories import these; no game has been
    // seen calling them yet.
    hle.add("sceDisplay", "sceDisplayGetCurrentHcount", [](Runtime &, AllegrexContext &ctx) {
        log_once("display-hcount", "[display] sceDisplayGetCurrentHcount (UNVERIFIED: no game traced yet)");
        const std::uint64_t since = kernel().now_us() - kernel().last_vblank_us();
        kernel().finish(ctx, static_cast<std::uint32_t>(since * 286u / 16683u % 286u));
    });
    hle.add("sceDisplay", "sceDisplayIsVblank", [](Runtime &, AllegrexContext &ctx) {
        log_once("display-isvblank", "[display] sceDisplayIsVblank (UNVERIFIED: no game traced yet)");
        const std::uint64_t since = kernel().now_us() - kernel().last_vblank_us();
        kernel().finish(ctx, since * 286u / 16683u % 286u >= 272u ? 1u : 0u);
    });
    hle.add("sceDisplay", "sceDisplayGetVcount", [](Runtime &, AllegrexContext &ctx) {
        trace_pacing("sceDisplayGetVcount", static_cast<std::int64_t>(kernel().vblank_count()));
        kernel().finish(ctx, static_cast<std::uint32_t>(kernel().vblank_count()));
    });
}

// <prefix>_TRACE_GE_CALLS: each list call with the real time it took and
// the real time since the previous one, to see how a game feeds the GE.
void trace_ge_call(const char *name, std::uint32_t id, std::chrono::steady_clock::time_point start,
                   std::uint32_t list_start = 0u) {
    if (!ge_calls_traced()) return;
    static std::chrono::steady_clock::time_point previous = start;
    const auto now = std::chrono::steady_clock::now();
    std::printf("[gecall] %s %u took %.2f ms, %.2f ms after the previous call ended", name, id,
                std::chrono::duration<double, std::milli>(now - start).count(),
                std::chrono::duration<double, std::milli>(start - previous).count());
    if (list_start != 0u) {
        const auto found = media().ge_lists.find(id);
        std::printf(", list 0x%08x", list_start);
        if (found != media().ge_lists.end()) std::printf(" to 0x%08x", found->second.pc);
    }
    std::printf("\n");
    previous = now;
}

// sceGeListSync's answer for list `id` once the worker is idle: 0 = completed,
// 2 = still stalled (drawing).
std::uint32_t list_sync_state(std::uint32_t id) {
    const auto found = media().ge_lists.find(id);
    return found == media().ge_lists.end() || found->second.done ? 0u : 2u;
}

// A guest thread's wait for the worker that let the game's other threads run.
void trace_list_wait(perf::Clock::time_point start) {
    if (!ge_calls_traced()) return;
    const double ms = std::chrono::duration<double, std::milli>(perf::Clock::now() - start).count();
    if (ms > kSlowListMs) std::printf("[gecall] a guest thread waited %.1f ms for the list worker\n", ms);
}

void register_ge(HleRegistrar &hle) {
    hle.add("sceGe_user", "sceGeEdramGetAddr", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, kEdramBase); });
    hle.add("sceGe_user", "sceGeEdramGetSize", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, kEdramSize); });
    hle.add("sceGe_user", "sceGeEdramSetAddrTranslation", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, 0u); });
    hle.add("sceGe_user", "sceGeSetCallback", [](Runtime &rt, AllegrexContext &ctx) {
        join_lists();
        const std::uint32_t data = arg(ctx, 0);
        auto &memory = rt.memory();
        const std::int32_t id = media().next_ge_callback++;
        media().ge_callbacks[id] = GeCallback{memory.load32(data), memory.load32(data + 4u), memory.load32(data + 8u),
                                              memory.load32(data + 12u)};
        kernel().finish(ctx, static_cast<std::uint32_t>(id));
    });
    hle.add("sceGe_user", "sceGeUnsetCallback", [](Runtime &, AllegrexContext &ctx) {
        join_lists();
        media().ge_callbacks.erase(static_cast<std::int32_t>(arg(ctx, 0)));
        kernel().finish(ctx, 0u);
    });
    const auto enqueue = [](Runtime &rt, AllegrexContext &ctx) {
        // One list at a time on the worker: the previous one is done first.
        join_lists();
        const bool parallel = parallel_lists_active();
        // Lists finished on the worker are forgotten here too: a game may
        // never call sceGeDrawSync while they run beside it.
        if (parallel) std::erase_if(media().ge_lists, [](const auto &item) { return item.second.done; });
        if (list_hazards::enabled() && !parallel) list_hazards::check();
        const std::uint32_t id = media().next_ge_list++;
        GeList list{};
        list.pc = arg(ctx, 0) & 0x0FFFFFFFu;
        list.stall = arg(ctx, 1) & 0x0FFFFFFFu;
        list.callback = static_cast<std::int32_t>(arg(ctx, 2));
        media().ge_lists[id] = std::move(list);
        perf::count_display_list();
        const auto start = std::chrono::steady_clock::now();
        const std::uint32_t list_start = arg(ctx, 0) & 0x0FFFFFFFu;
        if (parallel)
            post_list_job([&rt, id] {
                // <prefix>_LIST_WORKER_DELAY_MS: each list starts that much
                // later, so the game runs further ahead of it: what a slow GPU
                // holding the worker back does, on demand, for testing.
                static const int delay_ms = [] {
                    const char *text = portablekit::env("LIST_WORKER_DELAY_MS");
                    return text != nullptr ? std::atoi(text) : 0;
                }();
                if (delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
                const auto begin = std::chrono::steady_clock::now();
                run_ge_list(rt, id);
                if (ge_calls_traced()) {
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
                    if (ms > kSlowListMs) std::printf("[gecall] list %u ran %.1f ms on the worker\n", id, ms);
                }
            });
        else run_ge_list(rt, id);
        trace_ge_call("enqueue", id, start, list_start);
        kernel().finish(ctx, id);
    };
    hle.add("sceGe_user", "sceGeListEnQueue", enqueue);
    hle.add("sceGe_user", "sceGeListEnQueueHead", enqueue);
    hle.add("sceGe_user", "sceGeListUpdateStallAddr", [](Runtime &rt, AllegrexContext &ctx) {
        join_lists();
        auto found = media().ge_lists.find(arg(ctx, 0));
        if (found == media().ge_lists.end()) {
            kernel().finish(ctx, error::kIllegalArgument);
            return;
        }
        found->second.stall = arg(ctx, 1) & 0x0FFFFFFFu;
        const auto start = std::chrono::steady_clock::now();
        run_ge_list(rt, arg(ctx, 0));
        trace_ge_call("stall", arg(ctx, 0), start);
        kernel().finish(ctx, 0u);
    });
    hle.add("sceGe_user", "sceGeListSync", [](Runtime &, AllegrexContext &ctx) {
        trace_ge_call(arg(ctx, 1) == 0u ? "listsync wait" : "listsync peek", arg(ctx, 0),
                      std::chrono::steady_clock::now());
        if (parallel_lists_active()) {
            if (!parallel_lists_sync()) {
                // Every list counts as completed at once.
                deliver_list_interrupts();
                kernel().finish(ctx, 0u);
                return;
            }
            // A peek while the worker runs a list: that one, the latest, is
            // drawing; any earlier one is done.
            if (arg(ctx, 1) != 0u && !lists_idle()) {
                deliver_list_interrupts();
                kernel().finish(ctx, arg(ctx, 0) + 1u == media().next_ge_list ? 2u : 0u);
                return;
            }
            if (!lists_idle() && parallel_lists_yield()) {
                const std::uint32_t id = arg(ctx, 0);
                const auto start = perf::Clock::now();
                kernel().wait_host(ctx, std::nullopt, [id, start](bool) -> std::optional<std::uint32_t> {
                    if (!lists_idle()) return std::nullopt;
                    trace_list_wait(start);
                    join_lists();
                    return list_sync_state(id);
                });
                return;
            }
        }
        join_lists();
        kernel().finish(ctx, list_sync_state(arg(ctx, 0)));
    });
    hle.add("sceGe_user", "sceGeDrawSync", [](Runtime &, AllegrexContext &ctx) {
        trace_ge_call(arg(ctx, 0) == 0u ? "drawsync wait" : "drawsync peek", 0u, std::chrono::steady_clock::now());
        if (parallel_lists_active()) {
            if (!parallel_lists_sync()) {
                deliver_list_interrupts();
                kernel().finish(ctx, 0u);
                return;
            }
            if (arg(ctx, 0) != 0u && !lists_idle()) {
                deliver_list_interrupts();
                kernel().finish(ctx, 2u);
                return;
            }
            if (!lists_idle() && parallel_lists_yield()) {
                const auto start = perf::Clock::now();
                kernel().wait_host(ctx, std::nullopt, [start](bool) -> std::optional<std::uint32_t> {
                    if (!lists_idle()) return std::nullopt;
                    trace_list_wait(start);
                    join_lists();
                    std::erase_if(media().ge_lists, [](const auto &item) { return item.second.done; });
                    return 0u;
                });
                return;
            }
        }
        join_lists();
        std::erase_if(media().ge_lists, [](const auto &item) { return item.second.done; });
        kernel().finish(ctx, 0u);
    });
    hle.add("sceGe_user", "sceGeBreak", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, 0u); });
    hle.add("sceGe_user", "sceGeContinue", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, 0u); });
}

// sceAudioOutput*Blocking returns once the previously submitted buffer has
// drained, which is what paces the guest's audio thread: the channel's queue
// is tracked in virtual time and the thread waits on the kernel clock, never
// on the host. The samples themselves go straight to the sink.
void audio_output(Runtime &rt, AllegrexContext &ctx) {
    const std::uint32_t channel = arg(ctx, 0);
    if (channel >= media().audio.size()) {
        kernel().finish(ctx, 0x80260002u);
        return;
    }
    AudioChannel &state = media().audio[channel];
    const std::uint32_t left = arg(ctx, 1);
    const std::uint32_t right = arg(ctx, 2);
    const std::uint32_t buffer = arg(ctx, 3);
    const std::uint32_t frames = state.samples;
    // Format 0x10 is mono: one sample per frame instead of a stereo pair.
    const bool mono = (state.format & 0x10u) != 0u;
    const std::size_t words = frames * (mono ? 1u : 2u);

    if (buffer != 0u && frames != 0u) {
        static std::vector<std::int16_t> staging;
        staging.resize(frames * 2u);
        if (const std::uint8_t *source = rt.memory().raw_pointer(buffer, words * 2u)) {
            for (std::uint32_t frame = 0; frame < frames; ++frame) {
                const std::size_t index = mono ? frame : frame * 2u;
                const auto sample = static_cast<std::int16_t>(source[index * 2u] | (source[index * 2u + 1u] << 8));
                staging[frame * 2u] = sample;
                staging[frame * 2u + 1u] = mono ? sample
                                                : static_cast<std::int16_t>(source[(index + 1u) * 2u] |
                                                                            (source[(index + 1u) * 2u + 1u] << 8));
            }
            // How loud the buffer is after the channel's volume, worked out
            // as the sink mixes it (0x8000 is full volume): 0 means the sink
            // would add nothing but zeros.
            const std::int32_t gains[2] = {static_cast<std::int32_t>(std::min<std::uint32_t>(left, 0x8000u)),
                                           static_cast<std::int32_t>(std::min<std::uint32_t>(right, 0x8000u))};
            int peak = 0;
            for (std::size_t i = 0; i < frames * 2u; ++i)
                peak = std::max(peak, std::abs((static_cast<std::int32_t>(staging[i]) * gains[i & 1u]) >> 15));
            load_trace::note_audio_peak(peak);
            // While a load runs faster than real time its silence is dropped:
            // played, it would pile up faster than the device plays it. The
            // channel's cursor stays where it was and catches up with the
            // device when sound comes back.
            if (!fast_loading::note_audio(peak))
                audio::AudioSink::instance().mix(state.cursor, staging.data(), frames, left, right);
        } else {
            log_once("audio-buffer", "[audio] output buffer is not a single mapped range; dropping it");
        }
    }

    const std::uint64_t now = kernel().now_us();
    if (state.queued_until_us < now) state.queued_until_us = now;
    const std::uint64_t previous_end = state.queued_until_us;
    state.queued_until_us += static_cast<std::uint64_t>(frames) * 1'000'000u / kAudioSampleRate;
    if (previous_end > now)
        kernel().delay_current(ctx, previous_end - now, frames);
    else
        kernel().finish(ctx, frames);
}

// __sceSasCore renders one grain into a guest buffer; the guest then hands that
// buffer to a sceAudio channel itself, so nothing here reaches the sink.
void sas_render(Runtime &rt, std::uint32_t core, std::uint32_t output, bool mix,
                std::uint32_t left_volume, std::uint32_t right_volume) {
    audio::SasCore &sas = audio::sas_core(core);
    const std::size_t frames = sas.grain();
    static std::vector<std::int16_t> staging;
    staging.resize(frames * 2u);
    sas.render(rt.memory(), staging.data(), frames);

    std::uint8_t *destination = rt.memory().raw_pointer(output, frames * 4u);
    if (destination == nullptr) {
        log_once("sas-output", "[sas] output buffer is not a single mapped range; dropping the grain");
        return;
    }
    for (std::size_t frame = 0; frame < frames; ++frame) {
        for (std::size_t side = 0; side < 2u; ++side) {
            const std::size_t index = frame * 2u + side;
            std::int32_t value = staging[index];
            if (mix) {
                const std::uint32_t gain = side == 0u ? left_volume : right_volume;
                value = (value * static_cast<std::int32_t>(std::min(gain, 0x1000u))) >> 12;
                value += static_cast<std::int16_t>(destination[index * 2u] | (destination[index * 2u + 1u] << 8));
                value = std::clamp(value, -32768, 32767);
            }
            destination[index * 2u] = static_cast<std::uint8_t>(value);
            destination[index * 2u + 1u] = static_cast<std::uint8_t>(static_cast<std::uint32_t>(value) >> 8u);
        }
    }
}

// <prefix>_TRACE_SAS: voices set, keyed on and off, and each change of the
// end flags the game polls.
bool trace_sas() {
    static const bool enabled = portablekit::env("TRACE_SAS") != nullptr;
    return enabled;
}

void register_audio(HleRegistrar &hle) {
    audio::AudioSink::instance().initialize();

    hle.add("sceAudio", "sceAudioChReserve", [](Runtime &, AllegrexContext &ctx) {
        auto channel = static_cast<std::int32_t>(arg(ctx, 0));
        auto &channels = media().audio;
        if (channel < 0) {
            channel = -1;
            for (std::size_t i = 0; i < channels.size(); ++i) {
                if (!channels[i].reserved) {
                    channel = static_cast<std::int32_t>(i);
                    break;
                }
            }
        }
        if (channel < 0 || channel >= static_cast<std::int32_t>(channels.size()) || channels[static_cast<std::size_t>(channel)].reserved) {
            kernel().finish(ctx, 0x80260002u);
            return;
        }
        channels[static_cast<std::size_t>(channel)] = AudioChannel{true, arg(ctx, 1), arg(ctx, 2), 0u, 0u};
        kernel().finish(ctx, static_cast<std::uint32_t>(channel));
    });
    hle.add("sceAudio", "sceAudioChRelease", [](Runtime &, AllegrexContext &ctx) {
        if (arg(ctx, 0) < media().audio.size()) media().audio[arg(ctx, 0)].reserved = false;
        kernel().finish(ctx, 0u);
    });
    hle.add("sceAudio", "sceAudioSetChannelDataLen", [](Runtime &, AllegrexContext &ctx) {
        if (arg(ctx, 0) < media().audio.size()) media().audio[arg(ctx, 0)].samples = arg(ctx, 1);
        kernel().finish(ctx, 0u);
    });
    hle.add("sceAudio", "sceAudioChangeChannelConfig", [](Runtime &, AllegrexContext &ctx) {
        if (arg(ctx, 0) < media().audio.size()) media().audio[arg(ctx, 0)].format = arg(ctx, 1);
        kernel().finish(ctx, 0u);
    });
    hle.add("sceAudio", "sceAudioChangeChannelVolume", [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, 0u); });
    // How much of what the channel was given is still to play, in samples.
    hle.add("sceAudio", "sceAudioGetChannelRestLength", [](Runtime &, AllegrexContext &ctx) {
        const std::uint32_t channel = arg(ctx, 0);
        if (channel >= media().audio.size()) {
            kernel().finish(ctx, 0x80260002u);
            return;
        }
        const std::uint64_t now = kernel().now_us();
        const AudioChannel &state = media().audio[channel];
        const std::uint64_t remaining = state.queued_until_us > now ? state.queued_until_us - now : 0u;
        kernel().finish(ctx, static_cast<std::uint32_t>(remaining * kAudioSampleRate / 1'000'000u));
    });
    hle.add("sceAudio", "sceAudioOutputPannedBlocking", audio_output);
    hle.try_add("sceAudio", "sceAudioOutputPanned", audio_output);
    // sceAudioOutputBlocking(channel, volume, buffer): the same output with one
    // volume for both sides.
    hle.add("sceAudio", "sceAudioOutputBlocking", [](Runtime &rt, AllegrexContext &ctx) {
        const std::uint32_t channel = arg(ctx, 0);
        const std::uint32_t volume = arg(ctx, 1);
        const std::uint32_t buffer = arg(ctx, 2);
        ctx.set_gpr(4, channel);
        ctx.set_gpr(5, volume);
        ctx.set_gpr(6, volume);
        ctx.set_gpr(7, buffer);
        audio_output(rt, ctx);
    });

    // Output2 is a single stereo channel a game reserves once and then feeds,
    // instead of picking a channel of its own. It is the same output
    // underneath, and the same pacing: the blocking form returns once the
    // previous buffer has drained, which is what stops a game's audio thread
    // from spinning at a priority above everything else.
    hle.add("sceAudio", "sceAudioOutput2Reserve", [](Runtime &, AllegrexContext &ctx) {
        auto &channels = media().audio;
        std::int32_t channel = media().output2_channel;
        if (channel < 0) {
            for (std::size_t i = 0; i < channels.size(); ++i) {
                if (!channels[i].reserved) {
                    channel = static_cast<std::int32_t>(i);
                    break;
                }
            }
        }
        if (channel < 0) {
            kernel().finish(ctx, 0x80260002u);
            return;
        }
        // Output2 is always stereo 16-bit; format 0 is the stereo pair.
        channels[static_cast<std::size_t>(channel)] = AudioChannel{true, arg(ctx, 0), 0u, 0u, 0u};
        media().output2_channel = channel;
        kernel().finish(ctx, 0u);
    });
    // sceAudioOutput2ChangeLength(samples): the output's block size.
    hle.add("sceAudio", "sceAudioOutput2ChangeLength", [](Runtime &, AllegrexContext &ctx) {
        if (media().output2_channel < 0) {
            kernel().finish(ctx, 0x80260002u);
            return;
        }
        log_once("audio-output2-length", "[audio] sceAudioOutput2ChangeLength (UNVERIFIED: no game traced yet)");
        media().audio[static_cast<std::size_t>(media().output2_channel)].samples = arg(ctx, 0);
        kernel().finish(ctx, 0u);
    });
    hle.add("sceAudio", "sceAudioOutput2Release", [](Runtime &, AllegrexContext &ctx) {
        if (media().output2_channel >= 0) {
            media().audio[static_cast<std::size_t>(media().output2_channel)].reserved = false;
            media().output2_channel = -1;
        }
        kernel().finish(ctx, 0u);
    });
    // sceAudioOutput2OutputBlocking(volume, buffer).
    hle.add("sceAudio", "sceAudioOutput2OutputBlocking", [](Runtime &rt, AllegrexContext &ctx) {
        if (media().output2_channel < 0) {
            kernel().finish(ctx, 0x80260002u);
            return;
        }
        const std::uint32_t volume = arg(ctx, 0);
        const std::uint32_t buffer = arg(ctx, 1);
        ctx.set_gpr(4, static_cast<std::uint32_t>(media().output2_channel));
        ctx.set_gpr(5, volume);
        ctx.set_gpr(6, volume);
        ctx.set_gpr(7, buffer);
        audio_output(rt, ctx);
    });

    hle.add("sceSasCore", "__sceSasInit", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).init(arg(ctx, 1), arg(ctx, 2), arg(ctx, 3));
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetVoice", [](Runtime &, AllegrexContext &ctx) {
        if (trace_sas())
            std::cerr << "[sas] voice " << arg(ctx, 1) << " vag=" << psprecomp::hex32(arg(ctx, 2)) << " size=" << arg(ctx, 3)
                      << " loop=" << arg(ctx, 4) << "\n";
        audio::sas_core(arg(ctx, 0)).set_voice(arg(ctx, 1), arg(ctx, 2), arg(ctx, 3), arg(ctx, 4) != 0u);
        kernel().finish(ctx, 0u);
    });
    hle.try_add("sceSasCore", "__sceSasSetVoicePCM", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_voice_pcm(arg(ctx, 1), arg(ctx, 2), arg(ctx, 3),
                                                   static_cast<std::int32_t>(arg(ctx, 4)));
        kernel().finish(ctx, 0u);
    });
    // __sceSasSetNoise(core, voice, clock): the voice plays the noise
    // generator at that clock instead of a sample, from its next key on.
    hle.try_add("sceSasCore", "__sceSasSetNoise", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_noise(arg(ctx, 1), arg(ctx, 2));
        if (portablekit::env("TRACE_AUDIO") != nullptr)
            std::cout << "[sas] noise voice " << arg(ctx, 1) << " clock " << arg(ctx, 2) << "\n";
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetPitch", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_pitch(arg(ctx, 1), arg(ctx, 2));
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetVolume", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_volume(arg(ctx, 1), static_cast<std::int32_t>(arg(ctx, 2)),
                                                static_cast<std::int32_t>(arg(ctx, 3)));
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetSimpleADSR", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_simple_adsr(arg(ctx, 1), arg(ctx, 2), arg(ctx, 3));
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetKeyOn", [](Runtime &, AllegrexContext &ctx) {
        if (trace_sas()) std::cerr << "[sas] key on " << arg(ctx, 1) << "\n";
        audio::sas_core(arg(ctx, 0)).key_on(arg(ctx, 1));
        kernel().finish(ctx, 0u);
    });
    hle.add("sceSasCore", "__sceSasSetKeyOff", [](Runtime &, AllegrexContext &ctx) {
        if (trace_sas()) std::cerr << "[sas] key off " << arg(ctx, 1) << "\n";
        audio::sas_core(arg(ctx, 0)).key_off(arg(ctx, 1));
        kernel().finish(ctx, 0u);
    });
    hle.try_add("sceSasCore", "__sceSasSetPause", [](Runtime &, AllegrexContext &ctx) {
        audio::sas_core(arg(ctx, 0)).set_pause(arg(ctx, 1), arg(ctx, 2) != 0u);
        kernel().finish(ctx, 0u);
    });
    // __sceSasSetADSR(core, voice, flag, attack, decay, sustain, release) and
    // __sceSasSetADSRmode with the same arguments: the explicit envelope's
    // rates and curves, the stages `flag` names. __sceSasSetSL(core, voice,
    // level): its sustain level.
    hle.try_add("sceSasCore", "__sceSasSetADSR", [](Runtime &, AllegrexContext &ctx) {
        const std::array<std::int32_t, 4> rates{static_cast<std::int32_t>(arg(ctx, 3)), static_cast<std::int32_t>(arg(ctx, 4)),
                                                static_cast<std::int32_t>(arg(ctx, 5)), static_cast<std::int32_t>(arg(ctx, 6))};
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).set_adsr_rates(arg(ctx, 1), arg(ctx, 2), rates));
    });
    hle.try_add("sceSasCore", "__sceSasSetADSRmode", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).set_adsr_curves(
                                 arg(ctx, 1), arg(ctx, 2), {arg(ctx, 3), arg(ctx, 4), arg(ctx, 5), arg(ctx, 6)}));
    });
    hle.try_add("sceSasCore", "__sceSasSetSL", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).set_sustain_level(arg(ctx, 1), static_cast<std::int32_t>(arg(ctx, 2))));
    });
    // __sceSasGetAllEnvelopeHeights(core, heights): 32 words, one per voice.
    hle.try_add("sceSasCore", "__sceSasGetAllEnvelopeHeights", [](Runtime &rt, AllegrexContext &ctx) {
        auto &core = audio::sas_core(arg(ctx, 0));
        for (std::uint32_t voice = 0; voice < audio::kSasMaxVoices; ++voice)
            rt.memory().store32(arg(ctx, 1) + voice * 4u, static_cast<std::uint32_t>(core.envelope_height(voice)));
        kernel().finish(ctx, 0u);
    });
    hle.try_add("sceSasCore", "__sceSasGetGrain", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).grain());
    });
    hle.try_add("sceSasCore", "__sceSasSetGrain", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).set_grain(arg(ctx, 1)));
    });
    hle.try_add("sceSasCore", "__sceSasSetOutputmode", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).set_output_mode(arg(ctx, 1)));
    });
    hle.try_add("sceSasCore", "__sceSasGetPauseFlag", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).pause_flag());
    });
    hle.try_add("sceSasCore", "__sceSasGetEnvelopeHeight", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, static_cast<std::uint32_t>(audio::sas_core(arg(ctx, 0)).envelope_height(arg(ctx, 1))));
    });
    // __sceSasGetAllEnvelopeHeights(core, heights): every voice's envelope
    // height, 32 words. Stubbed, the game read back whatever the buffer held.
    hle.try_add("sceSasCore", "__sceSasGetAllEnvelopeHeights", [](Runtime &rt, AllegrexContext &ctx) {
        const audio::SasCore &sas = audio::sas_core(arg(ctx, 0));
        const std::uint32_t heights = arg(ctx, 1);
        auto &memory = rt.memory();
        if (memory.contains(heights, audio::kSasMaxVoices * 4u))
            for (std::uint32_t voice = 0; voice < audio::kSasMaxVoices; ++voice)
                memory.store32(heights + voice * 4u, static_cast<std::uint32_t>(sas.envelope_height(voice)));
        kernel().finish(ctx, 0u);
    });
    hle.try_add("sceSasCore", "__sceSasGetPauseFlag", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).pause_flags());
    });
    // Reverb is not modelled, so the sends are accepted and dropped.
    for (const char *name : {"__sceSasRevType", "__sceSasRevParam", "__sceSasRevEVOL", "__sceSasRevVON"})
        hle.add("sceSasCore", name, [](Runtime &, AllegrexContext &ctx) { kernel().finish(ctx, 0u); });
    hle.add("sceSasCore", "__sceSasGetOutputmode", [](Runtime &, AllegrexContext &ctx) {
        kernel().finish(ctx, audio::sas_core(arg(ctx, 0)).output_mode());
    });
    hle.add("sceSasCore", "__sceSasGetEndFlag", [](Runtime &, AllegrexContext &ctx) {
        const std::uint32_t flags = audio::sas_core(arg(ctx, 0)).end_flag();
        static std::uint32_t last = 0u;
        if (trace_sas() && flags != last) std::cerr << "[sas] end flags " << psprecomp::hex32(flags) << "\n";
        last = flags;
        kernel().finish(ctx, flags);
    });
    hle.add("sceSasCore", "__sceSasCore", [](Runtime &rt, AllegrexContext &ctx) {
        sas_render(rt, arg(ctx, 0), arg(ctx, 1), false, 0u, 0u);
        kernel().finish(ctx, 0u);
    });
    hle.try_add("sceSasCore", "__sceSasCoreWithMix", [](Runtime &rt, AllegrexContext &ctx) {
        sas_render(rt, arg(ctx, 0), arg(ctx, 1), true, arg(ctx, 2), arg(ctx, 3));
        kernel().finish(ctx, 0u);
    });
}

} // namespace

void initialize_renderer() {
#if defined(PORTABLEKIT_HAS_RENDERER)
    (void)ensure_renderer();
#else
    std::cout << "Renderer: not built\n";
#endif
}

// A picture the CPU wrote straight into a VRAM framebuffer (the movie
// player decoding into the display buffers, as God of War's does): the
// renderer keeps each framebuffer on the GPU, so the pixels go to that
// framebuffer's target, and what the GE draws afterwards (subtitles) lands
// on top. 32-bit pixels only. <prefix>_NO_VRAM_UPLOAD turns it off.
void show_cpu_picture_in_vram(Runtime &rt, std::uint32_t address, std::uint32_t width, std::uint32_t height,
                              std::uint32_t stride, std::uint32_t pixel_mode) {
#if defined(PORTABLEKIT_HAS_RENDERER)
    static const bool off = portablekit::env("NO_VRAM_UPLOAD") != nullptr;
    if (off || (address & 0x1F000000u) != kEdramBase || !media().renderer || !media().renderer->available()) return;
    if (pixel_mode != 3u) {
        log_once("vram-upload-format", "[mpeg] a picture decoded into VRAM in a 16-bit format is not shown");
        return;
    }
    const std::size_t bytes = static_cast<std::size_t>(stride) * height * 4u;
    join_lists();
    media().renderer->upload_frame(address | kEdramBase, rt.memory().raw_pointer(address, bytes), width, height, stride);
#else
    (void)rt, (void)address, (void)width, (void)height, (void)stride, (void)pixel_mode;
#endif
}

namespace {
std::string &movie_file() {
    static std::string path;
    return path;
}
} // namespace

void remember_movie_file(const std::string &path) {
    if (path.size() > 4u) {
        std::string tail = path.substr(path.size() - 4u);
        for (char &c : tail) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        if (tail == ".PMF") movie_file() = path;
    }
}

std::string last_movie_file() { return movie_file(); }

void show_large_picture_in_vram(std::uint32_t address, const std::uint8_t *rgba, std::uint32_t width,
                                std::uint32_t height) {
#if defined(PORTABLEKIT_HAS_RENDERER)
    if ((address & 0x1F000000u) != kEdramBase || !media().renderer || !media().renderer->available()) return;
    join_lists();
    media().renderer->upload_frame(address | kEdramBase, rgba, width, height, width);
#else
    (void)address, (void)rgba, (void)width, (void)height;
#endif
}

std::uint32_t host_pad_buttons() {
#if defined(PORTABLEKIT_HAS_RENDERER)
    if (!media().renderer || !media().renderer->available()) return 0u;
    media().renderer->sample_pad();
    return media().renderer->pad().buttons;
#else
    return 0u;
#endif
}

void register_media(HleRegistrar &hle) {
    initialize_renderer();
    register_display_ctrl(hle);
    register_vblank_waits(hle);
    register_ge(hle);
    register_audio(hle);
}

#if defined(PORTABLEKIT_HAS_RENDERER)
gpu::VulkanRenderer *active_renderer() {
    join_lists();
    return media().renderer && media().renderer->available() ? media().renderer.get() : nullptr;
}

gpu::VulkanRenderer *ensure_renderer() {
    static bool tried = false;
    if (tried) return active_renderer();
    tried = true;
    if (portablekit::env("NO_RENDER") != nullptr) {
        std::cout << "Renderer: disabled by " << portablekit::env_name("NO_RENDER") << "\n";
        return nullptr;
    }
    auto renderer = std::make_unique<gpu::VulkanRenderer>();
    std::string error;
    gpu::RendererConfig config;
    // Tells windows apart when several instances run side by side, e.g. two
    // players testing ad hoc play on one machine.
    if (const char *title = portablekit::env("WINDOW_TITLE"); title != nullptr && *title != '\0')
        config.title = title;
    if (!renderer->initialize(config, error)) {
        std::cerr << "Renderer: unavailable (" << error << "); running headless\n";
        return nullptr;
    }
    media().renderer = std::move(renderer);
    ui::attach(*media().renderer);
    // Frame interpolation presents between flips: while the kernel waits for
    // real time, and while the game's code runs.
    // Not while the list worker has work: interpolation is off then anyway
    // (the render thread records), and waiting for it here would stop the
    // game's thread at every wait.
    kernel().set_idle_hook([](std::chrono::steady_clock::time_point wake) {
        if (!lists_idle()) return;
        if (gpu::VulkanRenderer *active = active_renderer()) active->present_until(wake);
    });
    kernel().set_poll_hook([] {
        // A thread that blocks may be waiting for a list's callback.
        deliver_list_interrupts();
        if (!lists_idle()) return;
        if (gpu::VulkanRenderer *active = active_renderer()) active->present_due();
    });
    return media().renderer.get();
}
#endif

} // namespace portablekit

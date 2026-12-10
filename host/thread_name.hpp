#pragma once

// Names the calling thread, so a profiler, top -H or /proc/<pid>/task/*/comm
// tells the framework's threads apart. Linux only (15 characters at most);
// elsewhere it does nothing.
#if defined(__linux__)
#include <pthread.h>
#endif

namespace portablekit {

inline void name_this_thread(const char *name) {
#if defined(__linux__)
    pthread_setname_np(pthread_self(), name);
#else
    (void)name;
#endif
}

}  // namespace portablekit

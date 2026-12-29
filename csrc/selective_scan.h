#ifndef AUDYN_SELECTIVE_SCAN_H
#define AUDYN_SELECTIVE_SCAN_H

#include <cstdint>
#include <type_traits>

namespace audyn {
    inline int get_scan_threads_per_block(int64_t timesteps) {
        if (timesteps <= 512) {
            return 32;
        }
        if (timesteps <= 1024) {
            return 64;
        }
        return 128;
    }

    template <typename Function>
    void dispatch_scan_threads(int64_t timesteps, Function &&function) {
        switch (get_scan_threads_per_block(timesteps)) {
        case 32:
            function(std::integral_constant<int, 32>{});
            break;
        case 64:
            function(std::integral_constant<int, 64>{});
            break;
        default:
            function(std::integral_constant<int, 128>{});
            break;
        }
    }
}  // namespace audyn

#endif  // AUDYN_SELECTIVE_SCAN_H

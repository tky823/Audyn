#include "audyn.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward_cpu", &audyn::selective_scan_forward_cpu);
    m.def("backward_cpu", &audyn::selective_scan_backward_cpu,
          "First-order gradients for (input, delta, a, b, c, d, initial_state); recomputes hidden "
          "states.");
}

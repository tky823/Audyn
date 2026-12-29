#include "audyn.h"
#include "selective_scan.h"

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include <tuple>

std::tuple<at::Tensor, at::Tensor> selective_scan_forward_cuda(
    const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
    const at::Tensor &c, const at::Tensor &d);
std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
selective_scan_backward_cuda(const at::Tensor &grad_output, const at::Tensor &input,
                             const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
                             const at::Tensor &c, const at::Tensor &d,
                             const at::Tensor &last_states);

namespace {
    void check_tensor(const at::Tensor &tensor, const char *name, int dims,
                      const at::Tensor &reference) {
        TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA");
        TORCH_CHECK(tensor.dim() == dims, name, " has incorrect rank");
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(tensor.device() == reference.device(), name, " must use the same device");
        TORCH_CHECK(tensor.scalar_type() == reference.scalar_type(), name,
                    " must use the same dtype");
    }

    void check_inputs(const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a,
                      const at::Tensor &b, const at::Tensor &c, const at::Tensor &d) {
        TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 3,
                    "input must be contiguous CUDA (batch, feature, time)");
        TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kDouble,
                    "selective_scan supports float32 and float64");
        check_tensor(a, "a", 2, input);
        check_tensor(b, "b", 3, input);
        check_tensor(c, "c", 3, input);
        check_tensor(d, "d", 1, input);
        check_tensor(delta, "delta", 3, input);
        const auto batch_size = input.size(0), num_features = input.size(1),
                   timesteps = input.size(2);
        const auto num_states = a.size(1);
        TORCH_CHECK(batch_size > 0 && num_features > 0 && timesteps > 0 && num_states > 0,
                    "all dimensions must be positive");
        const auto *device_properties = at::cuda::getDeviceProperties(input.get_device());
        const int64_t max_num_features = device_properties->maxGridSize[1];
        TORCH_CHECK(num_features <= max_num_features, "num_features must be at most ",
                    max_num_features, " (device grid.y limit)");
        TORCH_CHECK(a.size(0) == num_features, "a must be (feature, state)");
        TORCH_CHECK(b.size(0) == batch_size && b.size(1) == num_states && b.size(2) == timesteps,
                    "b must be (batch, state, time)");
        TORCH_CHECK(c.sizes() == b.sizes(), "c must match b");
        TORCH_CHECK(d.numel() == num_features, "d must be (feature,)");
        TORCH_CHECK(delta.sizes() == input.sizes(), "delta must match input");
    }
}  // namespace

namespace audyn {
    std::tuple<at::Tensor, at::Tensor> selective_scan_forward(
        const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
        const at::Tensor &c, const at::Tensor &d) {
        check_inputs(input, delta, a, b, c, d);
        return selective_scan_forward_cuda(input, delta, a, b, c, d);
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
    selective_scan_backward(const at::Tensor &grad_output, const at::Tensor &input,
                            const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
                            const at::Tensor &c, const at::Tensor &d,
                            const at::Tensor &last_states) {
        check_inputs(input, delta, a, b, c, d);
        check_tensor(grad_output, "grad_output", 3, input);
        check_tensor(last_states, "last_states", 4, input);
        TORCH_CHECK(grad_output.sizes() == input.sizes(), "grad_output must match input");
        const int scan_threads_per_block = get_scan_threads_per_block(input.size(2));
        TORCH_CHECK(last_states.size(0) == input.size(0) && last_states.size(1) == input.size(1) &&
                        last_states.size(2) == (input.size(2) + scan_threads_per_block - 1) /
                                                   scan_threads_per_block &&
                        last_states.size(3) == a.size(1),
                    "invalid last_states shape");
        return selective_scan_backward_cuda(grad_output, input, delta, a, b, c, d, last_states);
    }
}  // namespace audyn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("forward", &audyn::selective_scan_forward,
          "input,delta: (batch_size,num_features,timesteps); a: (num_features,num_states); b,c: "
          "(batch_size,num_states,timesteps); d: "
          "(num_features,). Returns (output, last_states).");
    m.def("backward", &audyn::selective_scan_backward,
          "Return gradients for (input, delta, a, b, c, d), in that order.");
}

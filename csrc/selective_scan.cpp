#include "audyn.h"

torch::Tensor selective_scan_forward_cuda(const torch::Tensor &input, const torch::Tensor &drive);
std::vector<torch::Tensor> selective_scan_backward_cuda(const torch::Tensor &grad_hidden_state,
                                                        const torch::Tensor &input,
                                                        const torch::Tensor &hidden_state);

namespace
{
    void check_sequence(const torch::Tensor &tensor, const char *name)
    {
        TORCH_CHECK(tensor.is_cuda(), name, " must be a CUDA tensor");
        TORCH_CHECK(tensor.dim() == 4, name,
                    " must have shape (batch_size, timesteps, num_features, num_states)");
        TORCH_CHECK(
            tensor.size(0) > 0 && tensor.size(1) > 0 && tensor.size(2) > 0 && tensor.size(3) > 0,
            name, " must have positive dimensions");
        TORCH_CHECK(tensor.scalar_type() == at::kFloat || tensor.scalar_type() == at::kDouble,
                    name, " must have dtype float32 or float64");
        TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous");
    }
}  // namespace

namespace audyn
{
    /**
     * Compute hidden_state[t] = input[t] * hidden_state[t-1] + drive[t], with zero initial state.
     * @param input Discrete recurrence coefficient a, shape (batch_size, timesteps, num_features,
     * num_states).
     * @param drive Input contribution b * u, same shape as input.
     * @return hidden_state, same shape as input.
     */
    torch::Tensor selective_scan_forward(const torch::Tensor &input, const torch::Tensor &drive)
    {
        check_sequence(input, "input");
        check_sequence(drive, "drive");
        TORCH_CHECK(input.device() == drive.device(),
                    "input and drive must be on the same CUDA device");
        TORCH_CHECK(input.sizes() == drive.sizes(), "input and drive must have the same shape");
        TORCH_CHECK(input.scalar_type() == drive.scalar_type(),
                    "input and drive must have the same dtype");

        return selective_scan_forward_cuda(input, drive);
    }

    /**
     * Differentiate the recurrence computed by selective_scan_forward().
     * @param grad_hidden_state Gradient of hidden_state, shape (batch_size, timesteps,
     * num_features, num_states).
     * @param input Recurrence coefficient a, same shape as grad_hidden_state.
     * @param hidden_state Hidden states returned by selective_scan_forward(), same shape as
     * grad_hidden_state.
     * @return Gradients of input and drive, in that order, each with the same shape as
     * grad_hidden_state.
     */
    std::vector<torch::Tensor> selective_scan_backward(const torch::Tensor &grad_hidden_state,
                                                       const torch::Tensor &input,
                                                       const torch::Tensor &hidden_state)
    {
        check_sequence(input, "input");
        check_sequence(hidden_state, "hidden_state");
        check_sequence(grad_hidden_state, "grad_hidden_state");
        TORCH_CHECK(input.device() == hidden_state.device() &&
                        input.device() == grad_hidden_state.device(),
                    "input, hidden_state, and grad_hidden_state must be on the same CUDA device");
        TORCH_CHECK(
            input.sizes() == hidden_state.sizes() && input.sizes() == grad_hidden_state.sizes(),
            "input, hidden_state, and grad_hidden_state must have the same shape");
        TORCH_CHECK(input.scalar_type() == hidden_state.scalar_type() &&
                        input.scalar_type() == grad_hidden_state.scalar_type(),
                    "input, hidden_state, and grad_hidden_state must have the same dtype");

        return selective_scan_backward_cuda(grad_hidden_state, input, hidden_state);
    }
}  // namespace audyn

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("forward", &audyn::selective_scan_forward,
          "Compute hidden states from input=a and drive=b*u.\n"
          "input, drive, and returned hidden states: (batch_size, timesteps, num_features, "
          "num_states).");
    m.def("backward", &audyn::selective_scan_backward,
          "Return (grad_input, grad_drive) for the state recurrence.\n"
          "grad_hidden_state, input, hidden_state, and both returned gradients: (batch_size, "
          "timesteps, num_features, "
          "num_states).");
}

#include "audyn.h"

#include <ATen/Parallel.h>
#include <algorithm>
#include <cmath>
#include <vector>

namespace audyn {
    static void check_cpu_inputs(const at::Tensor &input, const at::Tensor &delta,
                                 const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
                                 const at::Tensor &d, const at::Tensor &initial_state) {
        const std::vector<at::Tensor> tensors{input, delta, a, b, c, d, initial_state};
        const int ranks[] = {3, 3, 2, 3, 3, 1, 3};

        TORCH_CHECK(input.scalar_type() == at::kFloat || input.scalar_type() == at::kDouble,
                    "expected float32 or float64");

        for (size_t series_index = 0; series_index < tensors.size(); ++series_index) {
            const auto &tensor = tensors[series_index];

            TORCH_CHECK(tensor.device().is_cpu() && tensor.is_contiguous(),
                        "expected contiguous CPU inputs");
            TORCH_CHECK(tensor.scalar_type() == input.scalar_type(), "inputs must share dtype");
            TORCH_CHECK(tensor.dim() == ranks[series_index], "incorrect input rank");
        }

        const auto batch_size = input.size(0), num_features = input.size(1),
                   timesteps = input.size(2), num_states = a.size(1);

        TORCH_CHECK(batch_size > 0 && num_features > 0 && timesteps > 0 && num_states > 0,
                    "dimensions must be positive");
        TORCH_CHECK(initial_state.size(0) == batch_size && initial_state.size(1) == num_features &&
                        initial_state.size(2) == num_states,
                    "invalid initial_state shape");
        TORCH_CHECK(delta.sizes() == input.sizes() && a.size(0) == num_features &&
                        b.size(0) == batch_size && b.size(1) == num_states &&
                        b.size(2) == timesteps && c.sizes() == b.sizes() &&
                        d.size(0) == num_features,
                    "incompatible shapes");
    }

    std::tuple<at::Tensor, at::Tensor> selective_scan_forward_cpu(
        const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
        const at::Tensor &c, const at::Tensor &d, const at::Tensor &initial_state) {
        check_cpu_inputs(input, delta, a, b, c, d, initial_state);

        for (const auto &tensor : {input, delta, a, b, c, d, initial_state}) {
            TORCH_CHECK(!at::GradMode::is_enabled() || !tensor.requires_grad(),
                        "forward_cpu requires torch.no_grad(); use backward_cpu for gradients");
        }

        const auto batch_size = input.size(0), num_features = input.size(1),
                   timesteps = input.size(2), num_states = a.size(1);
        auto output = at::empty_like(input);
        auto last_state = at::empty_like(initial_state);

        AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "selective_scan_forward_cpu", [&] {
            const auto *input_ptr = input.data_ptr<scalar_t>();
            const auto *delta_ptr = delta.data_ptr<scalar_t>();
            const auto *a_ptr = a.data_ptr<scalar_t>();
            const auto *b_ptr = b.data_ptr<scalar_t>();
            const auto *c_ptr = c.data_ptr<scalar_t>();
            const auto *d_ptr = d.data_ptr<scalar_t>();
            auto *output_ptr = output.data_ptr<scalar_t>();

            at::parallel_for(0, batch_size * num_features, 1, [&](int64_t start, int64_t end) {
                std::vector<scalar_t> hidden_state(num_states);
                for (auto series_index = start; series_index < end; ++series_index) {
                    std::copy_n(initial_state.data_ptr<scalar_t>() + series_index * num_states,
                                num_states, hidden_state.begin());
                    const auto batch_index = series_index / num_features;
                    const auto feature_index = series_index % num_features;

                    for (int64_t timestep = 0; timestep < timesteps; ++timestep) {
                        const auto input_offset = series_index * timesteps + timestep;
                        const scalar_t _delta = delta_ptr[input_offset];
                        const scalar_t _input = input_ptr[input_offset];
                        scalar_t sum = 0;

                        for (int64_t state_index = 0; state_index < num_states; ++state_index) {
                            const auto bc_offset =
                                (batch_index * num_states + state_index) * timesteps + timestep;
                            const scalar_t scaled_input = _delta * _input;
                            const scalar_t _a = a_ptr[feature_index * num_states + state_index];
                            const scalar_t transition = std::exp(_delta * _a);
                            hidden_state[state_index] = transition * hidden_state[state_index] +
                                                        scaled_input * b_ptr[bc_offset];
                            sum += hidden_state[state_index] * c_ptr[bc_offset];
                        }

                        output_ptr[input_offset] = sum + d_ptr[feature_index] * _input;
                    }
                    std::copy(hidden_state.begin(), hidden_state.end(),
                              last_state.data_ptr<scalar_t>() + series_index * num_states);
                }
            });
        });

        return {output, last_state};
    }

    // Recompute states per series, then differentiate the recurrence in reverse time.
    // Batch ownership avoids races in b/c; a/d are reduced across batches below.
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
    selective_scan_backward_cpu(const at::Tensor &grad_output, const at::Tensor &grad_last_state,
                                const at::Tensor &input, const at::Tensor &delta,
                                const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
                                const at::Tensor &d, const at::Tensor &initial_state) {
        check_cpu_inputs(input, delta, a, b, c, d, initial_state);
        TORCH_CHECK(grad_output.device() == input.device() && grad_output.is_contiguous() &&
                        grad_output.scalar_type() == input.scalar_type() &&
                        grad_output.sizes() == input.sizes(),
                    "grad_output must match input shape, dtype and device and be contiguous");

        TORCH_CHECK(grad_last_state.device() == input.device() &&
                        grad_last_state.scalar_type() == input.scalar_type() &&
                        grad_last_state.is_contiguous() &&
                        grad_last_state.sizes() == initial_state.sizes(),
                    "invalid grad_last_state");
        at::NoGradGuard no_grad;
        const auto batch_size = input.size(0), num_features = input.size(1),
                   timesteps = input.size(2), num_states = a.size(1);
        auto grad_initial_state = at::empty_like(initial_state);
        auto grad_input = at::empty_like(input), grad_delta = at::empty_like(delta);
        auto grad_b = at::zeros_like(b), grad_c = at::zeros_like(c);
        auto batch_grad_a = at::zeros({batch_size, num_features, num_states}, input.options());
        auto batch_grad_d = at::zeros({batch_size, num_features}, input.options());

        AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "selective_scan_backward_cpu", [&] {
            const auto *input_ptr = input.data_ptr<scalar_t>();
            const auto *delta_ptr = delta.data_ptr<scalar_t>();
            const auto *a_ptr = a.data_ptr<scalar_t>();
            const auto *b_ptr = b.data_ptr<scalar_t>();
            const auto *c_ptr = c.data_ptr<scalar_t>();
            const auto *d_ptr = d.data_ptr<scalar_t>();
            const auto *grad_output_ptr = grad_output.data_ptr<scalar_t>();
            auto *grad_input_ptr = grad_input.data_ptr<scalar_t>();
            auto *grad_delta_ptr = grad_delta.data_ptr<scalar_t>();
            auto *grad_a_ptr = batch_grad_a.data_ptr<scalar_t>();
            auto *grad_b_ptr = grad_b.data_ptr<scalar_t>();
            auto *grad_c_ptr = grad_c.data_ptr<scalar_t>();
            auto *grad_d_ptr = batch_grad_d.data_ptr<scalar_t>();

            at::parallel_for(0, batch_size, 1, [&](int64_t start, int64_t end) {
                std::vector<scalar_t> hidden_states((timesteps + 1) * num_states);
                std::vector<scalar_t> grad_hidden_state(num_states);

                for (auto batch_index = start; batch_index < end; ++batch_index) {
                    for (int64_t feature_index = 0; feature_index < num_features;
                         ++feature_index) {
                        const auto series_index = batch_index * num_features + feature_index;
                        std::copy_n(initial_state.data_ptr<scalar_t>() + series_index * num_states,
                                    num_states, hidden_states.begin());
                        std::copy_n(
                            grad_last_state.data_ptr<scalar_t>() + series_index * num_states,
                            num_states, grad_hidden_state.begin());
                        for (int64_t timestep = 0; timestep < timesteps; ++timestep) {
                            const auto input_offset = series_index * timesteps + timestep;
                            const scalar_t _delta = delta_ptr[input_offset];
                            const scalar_t _input = input_ptr[input_offset];

                            for (int64_t state_index = 0; state_index < num_states;
                                 ++state_index) {
                                const auto a_offset = feature_index * num_states + state_index;
                                const auto bc_offset =
                                    (batch_index * num_states + state_index) * timesteps +
                                    timestep;
                                const auto state_offset = timestep * num_states + state_index;
                                hidden_states[state_offset + num_states] =
                                    std::exp(_delta * a_ptr[a_offset]) *
                                        hidden_states[state_offset] +
                                    (_delta * _input) * b_ptr[bc_offset];
                            }
                        }
                        for (int64_t timestep = timesteps - 1; timestep >= 0; --timestep) {
                            const auto input_offset = series_index * timesteps + timestep;
                            const scalar_t _delta = delta_ptr[input_offset];
                            const scalar_t _input = input_ptr[input_offset];
                            const scalar_t _grad_output = grad_output_ptr[input_offset];
                            scalar_t _grad_input = _grad_output * d_ptr[feature_index];
                            scalar_t _grad_delta = 0;
                            grad_d_ptr[series_index] += _grad_output * _input;

                            for (int64_t state_index = 0; state_index < num_states;
                                 ++state_index) {
                                const auto bc_offset =
                                    (batch_index * num_states + state_index) * timesteps +
                                    timestep;
                                const auto state_offset = timestep * num_states + state_index;
                                const auto a_offset = feature_index * num_states + state_index;
                                const scalar_t transition = std::exp(_delta * a_ptr[a_offset]);
                                const scalar_t grad_state = grad_hidden_state[state_index] +
                                                            _grad_output * c_ptr[bc_offset];
                                const scalar_t grad_transition =
                                    grad_state * hidden_states[state_offset] * transition;
                                _grad_input += grad_state * _delta * b_ptr[bc_offset];
                                _grad_delta += grad_transition * a_ptr[a_offset] +
                                               grad_state * _input * b_ptr[bc_offset];
                                grad_a_ptr[series_index * num_states + state_index] +=
                                    grad_transition * _delta;
                                grad_b_ptr[bc_offset] += grad_state * (_delta * _input);
                                grad_c_ptr[bc_offset] +=
                                    _grad_output * hidden_states[state_offset + num_states];
                                grad_hidden_state[state_index] = grad_state * transition;
                            }
                            grad_input_ptr[input_offset] = _grad_input;
                            grad_delta_ptr[input_offset] = _grad_delta;
                        }
                        std::copy(
                            grad_hidden_state.begin(), grad_hidden_state.end(),
                            grad_initial_state.data_ptr<scalar_t>() + series_index * num_states);
                    }
                }
            });
        });

        return {grad_input, grad_delta,          batch_grad_a.sum(0), grad_b,
                grad_c,     batch_grad_d.sum(0), grad_initial_state};
    }
}  // namespace audyn

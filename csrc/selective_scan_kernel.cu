#include <torch/extension.h>

#include "selective_scan.h"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>

#include <tuple>

namespace {
    template <typename scalar_t>
    struct Affine {
        scalar_t weight;
        scalar_t bias;
    };

    template <typename scalar_t>
    struct Compose {
        __device__ Affine<scalar_t> operator()(const Affine<scalar_t> &left,
                                               const Affine<scalar_t> &right) const {
            return {right.weight * left.weight, right.weight * left.bias + right.bias};
        }
    };

    template <typename scalar_t, int scan_threads_per_block>
    __global__ void forward_kernel(const scalar_t *input, const scalar_t *delta, const scalar_t *a,
                                   const scalar_t *b, const scalar_t *c, const scalar_t *d,
                                   scalar_t *output, scalar_t *last_states,
                                   const scalar_t *initial_state, scalar_t *last_state,
                                   int64_t num_features, int64_t num_states, int64_t timesteps,
                                   int64_t num_chunks) {
        constexpr int kChunk = scan_threads_per_block;
        using Scan = cub::BlockScan<Affine<scalar_t>, scan_threads_per_block>;
        __shared__ typename Scan::TempStorage storage;
        const int64_t batch_index = blockIdx.x, feature_index = blockIdx.y;
        const int64_t thread_index = threadIdx.x;
        const int64_t input_offset = (batch_index * num_features + feature_index) * timesteps;
        const int64_t chunk_offset =
            (batch_index * num_features + feature_index) * num_chunks * num_states;

        for (int64_t chunk = 0; chunk < num_chunks; ++chunk) {
            const int64_t timestep = chunk * kChunk + thread_index;
            const bool valid = timestep < timesteps;
            const scalar_t _input = valid ? input[input_offset + timestep] : scalar_t(0);
            const scalar_t step = valid ? delta[input_offset + timestep] : scalar_t(0);
            scalar_t sum = valid ? d[feature_index] * _input : scalar_t(0);

            for (int64_t state_index = 0; state_index < num_states; ++state_index) {
                __syncthreads();

                const scalar_t initial =
                    chunk == 0
                        ? initial_state[(batch_index * num_features + feature_index) * num_states +
                                        state_index]
                        : last_states[chunk_offset + (chunk - 1) * num_states + state_index];
                const int64_t bc_offset =
                    (batch_index * num_states + state_index) * timesteps + timestep;
                const scalar_t _a = a[feature_index * num_states + state_index];
                Affine<scalar_t> item{scalar_t(1), scalar_t(0)};

                if (valid) {
                    item = {exp(step * _a), step * b[bc_offset] * _input};
                }

                Affine<scalar_t> prefix;
                Scan(storage).InclusiveScan(item, prefix, Compose<scalar_t>{});
                const scalar_t hidden_state = prefix.weight * initial + prefix.bias;

                if (valid) {
                    sum += c[bc_offset] * hidden_state;
                }

                const int64_t chunk_size =
                    timesteps - chunk * kChunk < kChunk ? timesteps - chunk * kChunk : kChunk;

                if (thread_index == chunk_size - 1) {
                    last_states[chunk_offset + chunk * num_states + state_index] = hidden_state;

                    if (chunk == num_chunks - 1)
                        last_state[(batch_index * num_features + feature_index) * num_states +
                                   state_index] = hidden_state;
                }

                __syncthreads();
            }

            if (valid) {
                output[input_offset + timestep] = sum;
            }

            __syncthreads();
        }
    }

    template <typename scalar_t, int scan_threads_per_block>
    __global__ void backward_kernel(const scalar_t *grad_output, const scalar_t *input,
                                    const scalar_t *delta, const scalar_t *a, const scalar_t *b,
                                    const scalar_t *c, const scalar_t *d,
                                    const scalar_t *last_states, const scalar_t *initial_state,
                                    const scalar_t *grad_last_state, scalar_t *grad_initial_state,
                                    scalar_t *grad_carry, scalar_t *grad_input,
                                    scalar_t *grad_delta, scalar_t *grad_a, scalar_t *grad_b,
                                    scalar_t *grad_c, scalar_t *grad_d, int64_t num_features,
                                    int64_t num_states, int64_t timesteps, int64_t num_chunks) {
        constexpr int kChunk = scan_threads_per_block;
        using Scan = cub::BlockScan<Affine<scalar_t>, scan_threads_per_block>;
        using Reduce = cub::BlockReduce<scalar_t, scan_threads_per_block>;
        __shared__ typename Scan::TempStorage storage;
        __shared__ typename Reduce::TempStorage reduction_storage;
        __shared__ scalar_t hidden_state[kChunk];
        const int64_t batch_index = blockIdx.x, feature_index = blockIdx.y;
        const int64_t thread_index = threadIdx.x;
        const int64_t input_offset = (batch_index * num_features + feature_index) * timesteps;
        const int64_t chunk_offset =
            (batch_index * num_features + feature_index) * num_chunks * num_states;
        const int64_t carry_offset = (batch_index * num_features + feature_index) * num_states;
        scalar_t _grad_d = scalar_t(0);

        for (int64_t chunk = num_chunks - 1; chunk >= 0; --chunk) {
            const int64_t chunk_start = chunk * kChunk;
            const int64_t chunk_size =
                timesteps - chunk_start < kChunk ? timesteps - chunk_start : kChunk;
            const bool valid = thread_index < chunk_size;
            const int64_t reverse_timestep = chunk_start + chunk_size - 1 - thread_index;
            const int64_t reverse_offset = input_offset + reverse_timestep;
            const scalar_t _input = valid ? input[reverse_offset] : scalar_t(0);
            const scalar_t _grad_output = valid ? grad_output[reverse_offset] : scalar_t(0);
            scalar_t _grad_input = valid ? _grad_output * d[feature_index] : scalar_t(0);
            scalar_t _grad_delta = scalar_t(0);

            if (valid) {
                _grad_d += _grad_output * _input;
            }

            for (int64_t state_index = 0; state_index < num_states; ++state_index) {
                __syncthreads();

                const scalar_t _a = a[feature_index * num_states + state_index];
                const int64_t bc_offset = (batch_index * num_states + state_index) * timesteps;
                const scalar_t initial =
                    chunk == 0
                        ? initial_state[(batch_index * num_features + feature_index) * num_states +
                                        state_index]
                        : last_states[chunk_offset + (chunk - 1) * num_states + state_index];

                // Recompute this chunk's states from its saved boundary state.
                const int64_t forward_timestep = chunk_start + thread_index;
                Affine<scalar_t> forward_item{scalar_t(1), scalar_t(0)};

                if (valid) {
                    const int64_t forward_offset = input_offset + forward_timestep;
                    const scalar_t step = delta[forward_offset];
                    forward_item = {exp(step * _a), step * b[bc_offset + forward_timestep] *
                                                        input[forward_offset]};
                }

                Affine<scalar_t> forward_prefix;
                Scan(storage).InclusiveScan(forward_item, forward_prefix, Compose<scalar_t>{});

                if (valid) {
                    hidden_state[thread_index] =
                        forward_prefix.weight * initial + forward_prefix.bias;
                }
                __syncthreads();

                // Scan time in reverse order for the state gradient.
                Affine<scalar_t> reverse_item{scalar_t(1), scalar_t(0)};

                if (valid) {
                    const scalar_t next_transition = reverse_timestep + 1 < timesteps
                                                         ? exp(delta[reverse_offset + 1] * _a)
                                                         : scalar_t(1);
                    reverse_item = {next_transition,
                                    _grad_output * c[bc_offset + reverse_timestep]};
                }

                const scalar_t next_grad = chunk == num_chunks - 1
                                               ? grad_last_state[carry_offset + state_index]
                                               : grad_carry[carry_offset + state_index];

                __syncthreads();

                Affine<scalar_t> reverse_prefix;
                Scan(storage).InclusiveScan(reverse_item, reverse_prefix, Compose<scalar_t>{});
                const scalar_t grad = reverse_prefix.weight * next_grad + reverse_prefix.bias;

                if (thread_index == kChunk - 1) {
                    grad_carry[carry_offset + state_index] = grad;
                }

                scalar_t _grad_a = scalar_t(0);

                if (valid) {
                    const int64_t _bc_offset = bc_offset + reverse_timestep;
                    const scalar_t _delta = delta[reverse_offset];
                    const scalar_t transition = exp(_delta * _a);

                    if (reverse_timestep == 0)
                        grad_initial_state[carry_offset + state_index] = grad * transition;

                    const int64_t forward_index = chunk_size - 1 - thread_index;
                    const scalar_t previous =
                        forward_index == 0 ? initial : hidden_state[forward_index - 1];
                    _grad_a = grad * _delta * transition * previous;
                    atomicAdd(grad_b + _bc_offset, grad * _delta * _input);
                    atomicAdd(grad_c + _bc_offset, _grad_output * hidden_state[forward_index]);
                    _grad_input += grad * _delta * b[_bc_offset];
                    _grad_delta += grad * (_a * transition * previous + b[_bc_offset] * _input);
                }

                const scalar_t grad_a_sum = Reduce(reduction_storage).Sum(_grad_a);

                if (thread_index == 0) {
                    atomicAdd(grad_a + feature_index * num_states + state_index, grad_a_sum);
                }

                __syncthreads();
            }

            if (valid) {
                grad_input[reverse_offset] = _grad_input;
                grad_delta[reverse_offset] = _grad_delta;
            }

            __syncthreads();
        }
        __syncthreads();

        const scalar_t grad_d_sum = Reduce(reduction_storage).Sum(_grad_d);

        if (thread_index == 0) {
            atomicAdd(grad_d + feature_index, grad_d_sum);
        }
    }
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> selective_scan_forward_cuda(
    const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
    const at::Tensor &c, const at::Tensor &d, const at::Tensor &initial_state) {
    const c10::cuda::CUDAGuard guard(input.device());
    const auto batch_size = input.size(0), num_features = input.size(1), timesteps = input.size(2);
    const auto num_states = a.size(1);
    const int scan_threads_per_block = audyn::get_scan_threads_per_block(timesteps);
    const int64_t num_chunks = (timesteps + scan_threads_per_block - 1) / scan_threads_per_block;
    auto output = torch::empty_like(input);
    auto last_state = torch::empty_like(initial_state);
    auto last_states =
        torch::empty({batch_size, num_features, num_chunks, num_states}, input.options());
    const dim3 grid(batch_size, num_features);
    const auto stream = at::cuda::getCurrentCUDAStream().stream();

    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "selective_scan_forward", [&] {
        audyn::dispatch_scan_threads(timesteps, [&](auto threads) {
            using ScanThreads = decltype(threads);
            forward_kernel<scalar_t, ScanThreads::value><<<grid, ScanThreads::value, 0, stream>>>(
                input.data_ptr<scalar_t>(), delta.data_ptr<scalar_t>(), a.data_ptr<scalar_t>(),
                b.data_ptr<scalar_t>(), c.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(),
                output.data_ptr<scalar_t>(), last_states.data_ptr<scalar_t>(),
                initial_state.data_ptr<scalar_t>(), last_state.data_ptr<scalar_t>(), num_features,
                num_states, timesteps, num_chunks);
        });
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {output, last_state, last_states};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
selective_scan_backward_cuda(const at::Tensor &grad_output, const at::Tensor &grad_last_state,
                             const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a,
                             const at::Tensor &b, const at::Tensor &c, const at::Tensor &d,
                             const at::Tensor &initial_state, const at::Tensor &last_states) {
    const c10::cuda::CUDAGuard guard(input.device());
    const auto batch_size = input.size(0), num_features = input.size(1), timesteps = input.size(2);
    const auto num_states = a.size(1), num_chunks = last_states.size(2);
    const int scan_threads_per_block = audyn::get_scan_threads_per_block(timesteps);
    TORCH_CHECK(num_chunks == (timesteps + scan_threads_per_block - 1) / scan_threads_per_block,
                "last_states chunk count does not match timestep dispatch");
    auto grad_initial_state = torch::empty_like(initial_state);
    auto grad_input = torch::empty_like(input);
    auto grad_a = torch::zeros_like(a);
    auto grad_b = torch::zeros_like(b);
    auto grad_c = torch::zeros_like(c);
    auto grad_d = torch::zeros_like(d);
    auto grad_delta = torch::zeros_like(delta);
    auto grad_carry = torch::empty({batch_size, num_features, num_states}, input.options());
    const auto stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 grid(batch_size, num_features);

    AT_DISPATCH_FLOATING_TYPES(input.scalar_type(), "selective_scan_backward", [&] {
        audyn::dispatch_scan_threads(timesteps, [&](auto threads) {
            using ScanThreads = decltype(threads);
            backward_kernel<scalar_t, ScanThreads::value><<<grid, ScanThreads::value, 0, stream>>>(
                grad_output.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                delta.data_ptr<scalar_t>(), a.data_ptr<scalar_t>(), b.data_ptr<scalar_t>(),
                c.data_ptr<scalar_t>(), d.data_ptr<scalar_t>(), last_states.data_ptr<scalar_t>(),
                initial_state.data_ptr<scalar_t>(), grad_last_state.data_ptr<scalar_t>(),
                grad_initial_state.data_ptr<scalar_t>(), grad_carry.data_ptr<scalar_t>(),
                grad_input.data_ptr<scalar_t>(), grad_delta.data_ptr<scalar_t>(),
                grad_a.data_ptr<scalar_t>(), grad_b.data_ptr<scalar_t>(),
                grad_c.data_ptr<scalar_t>(), grad_d.data_ptr<scalar_t>(), num_features, num_states,
                timesteps, num_chunks);
        });
    });

    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_input, grad_delta, grad_a, grad_b, grad_c, grad_d, grad_initial_state};
}

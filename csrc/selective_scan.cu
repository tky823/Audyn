#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cub/block/block_scan.cuh>

#include <vector>

namespace
{
    template <typename scalar_t>
    struct AffineTransform
    {
        scalar_t weight;
        scalar_t bias;
    };

    template <typename scalar_t>
    struct ComposeAffine
    {
        __device__ AffineTransform<scalar_t> operator()(
            const AffineTransform<scalar_t> &left, const AffineTransform<scalar_t> &right) const
        {
            return {right.weight * left.weight, right.weight * left.bias + right.bias};
        }
    };

    /**
     * Compute the recurrence for one (batch, feature) pair per block.
     * Each pointer uses contiguous (batch_size, timesteps, num_features, num_states) storage.
     * Threads scan time in chunks for each state; the initial hidden state is zero.
     * @param input Discrete recurrence coefficient a.
     * @param drive Input contribution b * u.
     * @param hidden_state Output states, with zero initial state.
     * @param batch_size Number of batches.
     * @param timesteps Number of time steps.
     * @param num_features Number of features per batch.
     * @param num_states Number of states per feature.
     */
    template <typename scalar_t, int scan_threads_per_block>
    __global__ void forward_kernel(const scalar_t *input, const scalar_t *drive,
                                   scalar_t *hidden_state, int64_t batch_size, int64_t timesteps,
                                   int64_t num_features, int64_t num_states)
    {
        using Transform = AffineTransform<scalar_t>;
        using BlockScan = cub::BlockScan<Transform, scan_threads_per_block>;
        __shared__ typename BlockScan::TempStorage storage;
        __shared__ scalar_t carry;

        const int64_t batch_index = blockIdx.x;
        const int64_t feature_index = blockIdx.y;

        if (batch_index >= batch_size || feature_index >= num_features)
        {
            return;
        }

        for (int64_t state_index = 0; state_index < num_states; ++state_index)
        {
            if (threadIdx.x == 0)
            {
                carry = scalar_t(0);
            }

            __syncthreads();

            for (int64_t chunk_start = 0; chunk_start < timesteps;
                 chunk_start += scan_threads_per_block)
            {
                const scalar_t initial_state = carry;

                __syncthreads();

                const int64_t timestep = chunk_start + threadIdx.x;
                Transform step{scalar_t(1), scalar_t(0)};
                int64_t offset = 0;

                if (timestep < timesteps)
                {
                    offset =
                        ((batch_index * timesteps + timestep) * num_features + feature_index) *
                            num_states +
                        state_index;
                    step = {input[offset], drive[offset]};
                }

                Transform prefix;
                BlockScan(storage).InclusiveScan(step, prefix, ComposeAffine<scalar_t>{});
                const scalar_t state = prefix.weight * initial_state + prefix.bias;

                if (timestep < timesteps)
                {
                    hidden_state[offset] = state;
                }

                if (threadIdx.x == scan_threads_per_block - 1)
                {
                    carry = state;
                }

                __syncthreads();
            }
        }
    }

    /**
     * Differentiate the recurrence for one (batch, feature) pair per block.
     * Each pointer uses contiguous (batch_size, timesteps, num_features, num_states) storage.
     * Threads scan time in reverse order for each state.
     * @param grad_output Gradient of hidden_state from the next operation.
     * @param input Discrete recurrence coefficient a from the forward pass.
     * @param hidden_state Output states from the forward pass.
     * @param grad_input Output gradient of input.
     * @param grad_drive Output gradient of drive.
     * @param batch_size Number of batches.
     * @param timesteps Number of time steps.
     * @param num_features Number of features per batch.
     * @param num_states Number of states per feature.
     */
    template <typename scalar_t, int scan_threads_per_block>
    __global__ void backward_kernel(const scalar_t *grad_output, const scalar_t *input,
                                    const scalar_t *hidden_state, scalar_t *grad_input,
                                    scalar_t *grad_drive, int64_t batch_size, int64_t timesteps,
                                    int64_t num_features, int64_t num_states)
    {
        using Transform = AffineTransform<scalar_t>;
        using BlockScan = cub::BlockScan<Transform, scan_threads_per_block>;
        __shared__ typename BlockScan::TempStorage storage;
        __shared__ scalar_t carry;

        const int64_t batch_index = blockIdx.x;
        const int64_t feature_index = blockIdx.y;

        if (batch_index >= batch_size || feature_index >= num_features)
        {
            return;
        }

        for (int64_t state_index = 0; state_index < num_states; ++state_index)
        {
            if (threadIdx.x == 0)
            {
                carry = scalar_t(0);
            }
            __syncthreads();

            for (int64_t chunk_start = 0; chunk_start < timesteps;
                 chunk_start += scan_threads_per_block)
            {
                const scalar_t next_grad_state = carry;

                __syncthreads();

                const int64_t reverse_index = chunk_start + threadIdx.x;
                Transform step{scalar_t(1), scalar_t(0)};
                int64_t offset = 0;

                if (reverse_index < timesteps)
                {
                    const int64_t timestep = timesteps - 1 - reverse_index;
                    offset =
                        ((batch_index * timesteps + timestep) * num_features + feature_index) *
                            num_states +
                        state_index;
                    // grad_state[t] = weight * grad_state[t+1] + bias,
                    // where weight = input[t+1] (or 1 at the last timestep)
                    // and bias = grad_output[t].
                    const scalar_t weight = timestep + 1 < timesteps
                                                ? input[offset + num_features * num_states]
                                                : scalar_t(1);
                    step = {weight, grad_output[offset]};
                }

                Transform prefix;
                BlockScan(storage).InclusiveScan(step, prefix, ComposeAffine<scalar_t>{});
                const scalar_t grad_state = prefix.weight * next_grad_state + prefix.bias;

                if (reverse_index < timesteps)
                {
                    const int64_t timestep = timesteps - 1 - reverse_index;
                    const scalar_t previous =
                        timestep == 0 ? scalar_t(0)
                                      : hidden_state[offset - num_features * num_states];
                    grad_input[offset] = grad_state * previous;
                    grad_drive[offset] = grad_state;
                }

                if (threadIdx.x == scan_threads_per_block - 1)
                {
                    carry = grad_state;
                }

                __syncthreads();
            }
        }
    }

    template <typename scalar_t, int scan_threads_per_block>
    void selective_scan_state_forward_cuda_impl(const torch::Tensor &input,
                                                const torch::Tensor &drive,
                                                torch::Tensor &hidden_state)
    {
        const dim3 grid(static_cast<unsigned int>(input.size(0)),
                        static_cast<unsigned int>(input.size(2)));
        const auto stream = at::cuda::getCurrentCUDAStream().stream();
        forward_kernel<scalar_t, scan_threads_per_block>
            <<<grid, scan_threads_per_block, 0, stream>>>(
                input.data_ptr<scalar_t>(), drive.data_ptr<scalar_t>(),
                hidden_state.data_ptr<scalar_t>(), input.size(0), input.size(1), input.size(2),
                input.size(3));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    template <typename scalar_t, int scan_threads_per_block>
    void selective_scan_state_backward_cuda_impl(const torch::Tensor &grad_hidden_state,
                                                 const torch::Tensor &input,
                                                 const torch::Tensor &hidden_state,
                                                 torch::Tensor &grad_input,
                                                 torch::Tensor &grad_drive)
    {
        const dim3 grid(static_cast<unsigned int>(input.size(0)),
                        static_cast<unsigned int>(input.size(2)));
        const auto stream = at::cuda::getCurrentCUDAStream().stream();
        backward_kernel<scalar_t, scan_threads_per_block>
            <<<grid, scan_threads_per_block, 0, stream>>>(
                grad_hidden_state.data_ptr<scalar_t>(), input.data_ptr<scalar_t>(),
                hidden_state.data_ptr<scalar_t>(), grad_input.data_ptr<scalar_t>(),
                grad_drive.data_ptr<scalar_t>(), input.size(0), input.size(1), input.size(2),
                input.size(3));
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
}  // namespace

/**
 * @param input Recurrence coefficient a, shape (batch_size, timesteps, num_features, num_states).
 * @param drive Input contribution b * u, same shape as input.
 * @return Hidden states with the same shape as input.
 */
torch::Tensor selective_scan_state_forward_cuda(const torch::Tensor &input,
                                                const torch::Tensor &drive)
{
    const c10::cuda::CUDAGuard device_guard(input.device());
    auto hidden_state = torch::empty_like(input);
    const int64_t timesteps = input.size(1);

    // based on official implementation
    AT_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "selective_scan_state_forward",
        [&]
        {
            if (timesteps <= 512)
            {
                selective_scan_state_forward_cuda_impl<scalar_t, 32>(input, drive, hidden_state);
            }
            else if (timesteps <= 1024)
            {
                selective_scan_state_forward_cuda_impl<scalar_t, 64>(input, drive, hidden_state);
            }
            else
            {
                selective_scan_state_forward_cuda_impl<scalar_t, 128>(input, drive, hidden_state);
            }
        });

    return hidden_state;
}

/**
 * @param grad_hidden_state Gradient of hidden_state, shape (batch_size, timesteps, num_features,
 * num_states).
 * @param input Recurrence coefficient a from the forward pass, same shape.
 * @param hidden_state Hidden states from the forward pass, same shape.
 * @return Gradients of input and drive, in that order, each with the same shape.
 */
std::vector<torch::Tensor> selective_scan_state_backward_cuda(
    const torch::Tensor &grad_hidden_state, const torch::Tensor &input,
    const torch::Tensor &hidden_state)
{
    const c10::cuda::CUDAGuard device_guard(input.device());
    auto grad_input = torch::empty_like(input);
    auto grad_drive = torch::empty_like(input);
    const int64_t timesteps = input.size(1);

    AT_DISPATCH_FLOATING_TYPES(
        input.scalar_type(), "selective_scan_state_backward",
        [&]
        {
            if (timesteps <= 512)
            {
                selective_scan_state_backward_cuda_impl<scalar_t, 32>(
                    grad_hidden_state, input, hidden_state, grad_input, grad_drive);
            }
            else if (timesteps <= 1024)
            {
                selective_scan_state_backward_cuda_impl<scalar_t, 64>(
                    grad_hidden_state, input, hidden_state, grad_input, grad_drive);
            }
            else
            {
                selective_scan_state_backward_cuda_impl<scalar_t, 128>(
                    grad_hidden_state, input, hidden_state, grad_input, grad_drive);
            }
        });

    return {grad_input, grad_drive};
}

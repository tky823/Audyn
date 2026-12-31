#ifndef AUDYN_H
#define AUDYN_H

#include <torch/extension.h>

#include <tuple>
#include <vector>

namespace audyn {
    at::Tensor search_monotonic_alignment_by_viterbi(const at::Tensor &probs,
                                                     const at::Tensor &tgt_lengths,
                                                     const at::Tensor &src_lengths,
                                                     const bool take_log);
    std::tuple<at::Tensor, at::Tensor, at::Tensor> compute_bipartite_match_precision_recall_fscore(
        at::Tensor input, at::Tensor target, at::Tensor input_lengths, at::Tensor target_lengths,
        const float tolerance);
    at::Tensor hungarian(const at::Tensor &cost);
    std::tuple<at::Tensor, at::Tensor> selective_scan_forward_cpu(
        const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
        const at::Tensor &c, const at::Tensor &d, const at::Tensor &initial_state);
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
    selective_scan_backward_cpu(const at::Tensor &grad_output, const at::Tensor &grad_last_state,
                                const at::Tensor &input, const at::Tensor &delta,
                                const at::Tensor &a, const at::Tensor &b, const at::Tensor &c,
                                const at::Tensor &d, const at::Tensor &initial_state);
    std::tuple<at::Tensor, at::Tensor, at::Tensor> selective_scan_forward(
        const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a, const at::Tensor &b,
        const at::Tensor &c, const at::Tensor &d, const at::Tensor &initial_state);
    std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor, at::Tensor>
    selective_scan_backward(const at::Tensor &grad_output, const at::Tensor &grad_last_state,
                            const at::Tensor &input, const at::Tensor &delta, const at::Tensor &a,
                            const at::Tensor &b, const at::Tensor &c, const at::Tensor &d,
                            const at::Tensor &initial_state, const at::Tensor &last_states);
}

#endif  // AUDYN_H

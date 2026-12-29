import math
import os
from numbers import Number
from types import ModuleType
from typing import List, Optional, Tuple, Union

import torch

__all__ = [
    "note_to_hz",
    "midi_to_hz",
    "hz_to_midi",
]


def note_to_hz(note: Union[str, List[str]]) -> Union[float, List[float]]:
    """Convert note to frequency.

    Args:
        note: Note or sequence of note.

    Returns:
        str or list: Frequency or sequence of frequency.

    Examples:

        >>> from audyn.utils.music import note_to_hz
        >>> note_to_hz("A4")
        440.0  # 440Hz
        >>> note_to_hz(["G5", "E6", "Bb5"])
        [783.9908719634984, 1318.5102276514795, 932.3275230361796]

    .. note::

        We assume ``A0`` is ``27.5`` Hz, i.e. ``A4`` is assumed to be 440Hz.

    """
    octave = 12
    freq_a0 = 27.5

    if isinstance(note, list):
        return [note_to_hz(_note) for _note in note]

    assert len(note) in [2, 3], "Invalid format is given as note."

    offset_mapping = {
        "Cb": -1,
        "C": 0,
        "C#": 1,
        "Db": 1,
        "D": 2,
        "D#": 3,
        "Eb": 3,
        "E": 4,
        "E#": 5,
        "Fb": 4,
        "F": 5,
        "F#": 6,
        "Gb": 6,
        "G": 7,
        "G#": 8,
        "Ab": 8,
        "A": 9,
        "A#": 10,
        "Bb": 10,
        "B": 11,
        "B#": 12,
    }

    note_pitch = int(note[-1])
    note_idx = octave * note_pitch + offset_mapping[note[:-1]] - offset_mapping["A"]

    freq = freq_a0 * 2 ** (note_idx / octave)

    return freq


def midi_to_hz(
    midi: Union[Number, List[Number], torch.Tensor],
) -> Union[float, List[float], torch.Tensor]:
    """Convert MIDI number to frequency.

    Args:
        midi: MIDI number or sequence of MIDI number. Numeric (``float`` and ``int``),
            and ``torch.Tensor`` are expected types.

    Returns:
        float, list, or torch.Tensor: Frequency or sequence of frequency.

    Examples:

        >>> import torch
        >>> from audyn.utils.music import midi_to_hz
        >>> midi = 69  # MIDI number of A4
        >>> midi_to_hz(midi)
        440.0  # 440Hz
        >>> midi_to_hz([69, 70, 81])
        [440.0, 466.1637615180898, 880.0]
        >>> midi_to_hz(torch.tensor([69, 70, 81]))
        tensor([440.0000, 466.1638, 880.0000])

    .. note::

        We assume ``A0`` is ``27.5`` Hz, i.e. ``A4`` is assumed to be 440Hz.

    """
    octave = 12
    freq_a0 = 27.5

    if isinstance(midi, list):
        return [midi_to_hz(_midi) for _midi in midi]

    # 69: MIDI number of A0
    #  4: Number of octaves between A4 and A0
    note_idx = midi - 69 + 4 * octave
    freq = freq_a0 * 2 ** (note_idx / octave)

    return freq


def hz_to_midi(
    freq: Union[Number, List[Number], torch.Tensor],
) -> Union[float, List[float], torch.Tensor]:
    """Convert frequency to (continuous) MIDI number.

    Args:
        freq: Frequency or sequence of frequency. Numeric (``float`` and ``int``),
            and ``torch.Tensor`` are expected types.

    Returns:
        float, list, or torch.Tensor: MIDI number or sequence of MIDI numbers.

    Examples:

        >>> import torch
        >>> from audyn.utils.music import hz_to_midi
        >>> freq = 440  # frequency of A4
        >>> hz_to_midi(freq)
        69.0  # MIDI number of A4
        >>> hz_to_midi([440.0, 466.1637615180898, 880.0])
        [69.0, 70.0, 81.0]
        >>> hz_to_midi(torch.tensor([440.0, 466.1637615180898, 880.0]))
        tensor([69., 70., 81.])

    .. note::

        We assume ``A0`` is ``27.5`` Hz, i.e. ``A4`` is assumed to be 440Hz.

    """
    octave = 12
    freq_a0 = 27.5

    if isinstance(freq, list):
        return [hz_to_midi(_freq) for _freq in freq]

    # 69: MIDI number of A0
    #  4: Number of octaves between A4 and A0
    if isinstance(freq, torch.Tensor):
        log_freq = torch.log2(freq / freq_a0)
    else:
        log_freq = math.log2(freq / freq_a0)

    midi = 12 * log_freq + 69 - 4 * octave

    return midi


@torch.no_grad()
def compute_bipartite_match_precision_recall_fscore(
    input: torch.Tensor,
    target: torch.Tensor,
    input_lengths: Optional[torch.LongTensor] = None,
    target_lengths: Optional[torch.LongTensor] = None,
    tolerance: float = 0.5,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute precision, recall, and F-score for batched 1D bipartite matching.

    .. note::

        Unlike the Hopcroft-Karp algorithm which minimizes the total time deviation,
        this approach purely maximizes the number of matches.

    Args:
        input (torch.Tensor): Estimated boundary timestamps of shape
            (batch_size, max_input_length). Must be sorted in ascending order.
        target (torch.Tensor): Groundtruth boundary timestamps of shape
            (batch_size, max_target_length). Must be sorted in ascending order.
        input_lengths (torch.LongTensor, optional): Lengths of each sequence in input of shape
            (batch_size,).
        target_lengths (torch.LongTensor, optional): Lengths of each sequence in target of shape
            (batch_size,).
        tolerance (float, optional): Maximum allowed absolute time difference (in seconds)
            between an input and target boundary to be considered match. Default: ``0.5``.

    Returns:
        tuple: Tuple of tensors containing:
            - torch.Tensor: Precision scores of shape (batch_size,)
            - torch.Tensor: Recall scores of shape (batch_size,)
            - torch.Tensor: F-scores of shape (batch_size,)

    Supported input and target dtypes are float16, bfloat16, float32, and float64.
    Both tensors must have the same dtype. Computation is performed on CPU;
    float16 and bfloat16 are converted to float32. Scores use the computation
    dtype and are returned on the input device.

    """
    if input.dtype not in [torch.float16, torch.bfloat16, torch.float32, torch.float64]:
        raise ValueError("input must have float16, bfloat16, float32, or float64 dtype.")

    if target.dtype != input.dtype:
        raise ValueError("input and target must have the same dtype.")

    batch_size = input.size(0)
    src_device = input.device

    if input.dtype in [torch.float16, torch.bfloat16]:
        input = input.to(device="cpu", dtype=torch.float32)
        target = target.to(device="cpu", dtype=torch.float32)
    else:
        input = input.cpu()
        target = target.cpu()

    if input_lengths is None:
        input_lengths = torch.full(
            (batch_size,), input.size(-1), device=input.device, dtype=torch.long
        )

    if target_lengths is None:
        target_lengths = torch.full(
            (batch_size,), target.size(-1), device=target.device, dtype=torch.long
        )

    input_lengths = input_lengths.cpu()
    target_lengths = target_lengths.cpu()

    bipartite_match = _load_bipartite_match()
    precision, recall, f_score = bipartite_match.compute_bipartite_match_precision_recall_fscore(
        input, target, input_lengths, target_lengths, tolerance
    )

    precision = precision.to(src_device)
    recall = recall.to(src_device)
    f_score = f_score.to(src_device)

    return precision, recall, f_score


def _load_bipartite_match() -> ModuleType:
    """Load the prebuilt bipartite matcher or JIT-compile it on demand."""
    try:
        from ..._C import bipartite_match
    except ImportError:
        from os.path import dirname

        from torch.utils.cpp_extension import load

        source_dir = os.path.join(
            dirname(dirname(dirname(dirname(os.path.abspath(__file__))))),
            "csrc",
        )

        return load(
            name="audyn._C.bipartite_match",
            sources=[os.path.join(source_dir, "bipartite_match.cpp")],
            extra_include_paths=[source_dir],
        )

    return bipartite_match

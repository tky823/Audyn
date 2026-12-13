import csv
import hashlib
import math
import os
import shutil
import tempfile
import uuid
import zipfile

import torch
import torch.nn.functional as F
import torchaudio
import torchaudio.functional as aF
from omegaconf import DictConfig

from ..utils import audyn_cache_dir
from ..utils._github import download_file_from_github_release
from ..utils._hydra import main as audyn_main
from ..utils.data.download import DEFAULT_CHUNK_SIZE
from ..utils.logging import get_logger

try:
    from tqdm import tqdm

    IS_TQDM_AVAILABLE = True
except ImportError:
    IS_TQDM_AVAILABLE = False


@audyn_main(config_name="generate-librimix")
def main(config: DictConfig) -> None:
    """Generate LibriMix audio from downloaded LibriSpeech, WHAM!, and metadata.

    .. code-block:: shell

        num_sources=2
        sample_rate=16000
        mode=min  # min or max

        data_root="./data"
        librispeech_root="${data_root}/LibriSpeech"
        wham_noise_root="${data_root}/wham_noise"
        librimix_root="${data_root}/Libri${num_sources}Mix/wav$((sample_rate / 1000))k/${mode}"

        audyn-generate-librimix \
        root="${data_root}" \
        librispeech_root="${librispeech_root}" \
        wham_noise_root="${wham_noise_root}" \
        librimix_root="${librimix_root}" \
        num_sources=${num_sources} \
        sample_rate=${sample_rate} \
        mode=${mode}

    """
    generate_librimix(config)


def generate_librimix(config: DictConfig) -> None:
    root = config.root
    num_sources = config.num_sources
    sample_rate = config.sample_rate
    mode = config.mode
    subsets = config.subsets
    mixture_type = config.mixture_type
    seed = config.system.seed

    metadata_url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/librimix_metadata.zip"

    if root is None:
        raise ValueError("Set root directory.")

    if num_sources < 2:
        raise ValueError("num_sources must be at least 2.")

    if sample_rate not in [8000, 16000]:
        raise ValueError("sample_rate must be 8000 or 16000.")

    if mode not in ["min", "max"]:
        raise ValueError("mode must be min or max.")

    supported_subsets = [
        "train-clean-100",
        "train-clean-360",
        "dev-clean",
        "test-clean",
    ]
    supported_types = {"mix_clean"}

    if not subsets:
        raise ValueError("subsets must contain supported LibriMix subsets.")

    for subset in subsets:
        if subset not in supported_subsets:
            raise ValueError(f"Unsupported LibriMix subset: {subset}")

    if not mixture_type:
        raise ValueError("mixture_type must contain supported mixture types.")

    if mixture_type not in supported_types:
        raise ValueError(f"Unsupported mixture type: {mixture_type}")

    librispeech_root = config.librispeech_root or os.path.join(root, "LibriSpeech")
    wham_noise_root = config.wham_noise_root or os.path.join(root, "wham_noise")
    librimix_root = config.librimix_root or os.path.join(root, f"Libri{num_sources}Mix")
    metadata_root = config.metadata_root

    if metadata_root is None:
        if num_sources in [2, 3]:
            common_metadata_root = os.path.join(audyn_cache_dir, "data", "librimix")
            metadata_root = os.path.join(common_metadata_root, f"libri{num_sources}mix")

            logger = get_logger("generate_librimix")
            logger.info(f"Generate Libri{num_sources}Mix from {common_metadata_root}.")

            archive_path = os.path.join(common_metadata_root, "librimix_metadata.zip")

            if not os.path.exists(archive_path):
                temp_path = f"{archive_path}.{uuid.uuid4().hex[:8]}"

                try:
                    download_file_from_github_release(
                        metadata_url, temp_path, chunk_size=DEFAULT_CHUNK_SIZE
                    )
                    os.replace(temp_path, archive_path)
                finally:
                    if os.path.exists(temp_path):
                        os.remove(temp_path)

            metadata_names = []

            for subset in subsets:
                metadata_names.append(f"libri{num_sources}mix/libri{num_sources}mix_{subset}.csv")

            missing = []

            for name in metadata_names:
                if not os.path.isfile(os.path.join(common_metadata_root, name)):
                    missing.append(name)

            with zipfile.ZipFile(archive_path) as archive:
                if not set(missing).issubset(archive.namelist()):
                    raise ValueError("LibriMix metadata archive is missing required CSV files.")

                for name in missing:
                    archive.extract(name, common_metadata_root)
        else:
            metadata_root = "metadata"

    for subset in subsets:
        metadata_path = os.path.join(metadata_root, f"libri{num_sources}mix_{subset}.csv")

        if not os.path.isfile(metadata_path):
            if num_sources <= 3:
                if config.metadata_root is None:
                    message = (
                        "Official LibriMix metadata CSV was not found after downloading "
                        f"and extracting the metadata archive: {metadata_path}"
                    )
                else:
                    message = (
                        f"LibriMix metadata CSV was not found: {metadata_path}. "
                        "Provide the CSV under metadata_root, or omit metadata_root "
                        "to download the official metadata automatically."
                    )

                raise FileNotFoundError(message)

            is_training = subset.startswith("train-")

            if is_training:
                _augment_training_noises(wham_noise_root)

            loudness = {}

            for item in config.loudness:
                for name, values in item.items():
                    loudness[name] = tuple(values)

            _create_metadata(
                subset=subset,
                metadata_path=metadata_path,
                librispeech_root=librispeech_root,
                wham_noise_root=wham_noise_root,
                num_sources=num_sources,
                num_mixtures=config.num_mixtures,
                seed=seed,
                source_loudness=loudness["source"],
                noise_loudness=loudness["noise"],
            )

        subset_name = subset.replace("-clean", "")
        audio_root = os.path.join(librimix_root, subset_name)

        if os.path.isdir(audio_root):
            continue

        _generate_subset(
            librispeech_root,
            wham_noise_root,
            audio_root,
            metadata_path,
            num_sources,
            sample_rate,
            mode,
            mixture_type,
        )


def _generate_subset(
    librispeech_root: str,
    wham_noise_root: str,
    audio_root: str,
    metadata_path: str,
    num_sources: int,
    sample_rate: int,
    mode: str,
    mixture_type: str,
) -> None:
    if mixture_type != "mix_clean":
        raise NotImplementedError(f"{mixture_type} is not supported as mixture_type.")

    mode_root = os.path.dirname(audio_root)
    os.makedirs(mode_root, exist_ok=True)
    subset_name = os.path.basename(audio_root)

    with tempfile.TemporaryDirectory(dir=mode_root) as temp_dir:
        temp_root = os.path.join(temp_dir, subset_name)
        source_roots = []

        for index in range(1, num_sources + 1):
            source_roots.append(f"s{index}")

        roots = source_roots + [mixture_type]

        for name in roots:
            os.makedirs(os.path.join(temp_root, name))

        with open(metadata_path, newline="") as metadata_file:
            rows = csv.DictReader(metadata_file)

            if IS_TQDM_AVAILABLE:
                pbar = tqdm(rows, desc=f"Generating audio ({subset_name})", unit="mixture")
            else:
                pbar = rows

            for row in pbar:
                mix_id = row["mixture_ID"]
                sources = []

                for index in range(1, num_sources + 1):
                    path = os.path.join(librispeech_root, row[f"source_{index}_path"])
                    source, _sample_rate = torchaudio.load(path)
                    source = source[0]  # based on official implementation

                    if _sample_rate != 16000 or source.size(0) < 1:
                        raise ValueError(f"Expected 16 kHz audio: {path}")

                    gain = float(row[f"source_{index}_gain"])
                    sources.append(gain * source)

                if sample_rate != 16000:
                    resampled_sources = []

                    for source in sources:
                        resampled_source = aF.resample(source, 16000, sample_rate)
                        resampled_sources.append(resampled_source)

                    sources = resampled_sources

                timesteps = sources[0].size(-1)

                for source in sources[1:]:
                    if mode == "min":
                        timesteps = min(timesteps, source.size(-1))
                    else:
                        timesteps = max(timesteps, source.size(-1))

                if mode == "min":
                    trimmed_sources = []

                    for source in sources:
                        trimmed_sources.append(source[:timesteps])

                    sources = trimmed_sources
                else:
                    padded_sources = []

                    for source in sources:
                        padded_source = F.pad(source, (0, timesteps - source.size(-1)))
                        padded_sources.append(padded_source)

                    sources = padded_sources

                filename = f"{mix_id}.wav"

                for index, source in enumerate(sources, start=1):
                    source = source.unsqueeze(dim=0)
                    _filename = os.path.join(f"s{index}", filename)
                    path = os.path.join(temp_root, _filename)
                    torchaudio.save(path, source, sample_rate)

                mixture = torch.stack(sources).sum(dim=0, keepdim=True)
                path = os.path.join(temp_root, "mix_clean", filename)
                torchaudio.save(path, mixture, sample_rate)

        shutil.move(temp_root, audio_root)


def _gather_utterances(librispeech_root: str, subset: str) -> dict[str, list[dict[str, str]]]:
    """Group LibriSpeech audio paths by speaker directory."""
    subset_root = os.path.join(librispeech_root, subset)

    if not os.path.isdir(subset_root):
        raise FileNotFoundError(f"LibriSpeech subset directory was not found: {subset_root}")

    speakers = {}

    for speaker_id in sorted(os.listdir(subset_root)):
        speaker_root = os.path.join(subset_root, speaker_id)

        if not os.path.isdir(speaker_root):
            continue

        utterances = []

        for chapter_id in sorted(os.listdir(speaker_root)):
            chapter_root = os.path.join(speaker_root, chapter_id)

            if not os.path.isdir(chapter_root):
                continue

            for filename in sorted(os.listdir(chapter_root)):
                if not filename.endswith(".flac"):
                    continue

                path = os.path.join(chapter_root, filename)

                if os.path.isfile(path):
                    relative_path = os.path.relpath(path, librispeech_root)
                    utterances.append({"path": relative_path})

        if utterances:
            speakers[speaker_id] = utterances

    if not speakers:
        raise ValueError(f"No LibriSpeech audio files were found in {subset_root}.")

    return speakers


def _augment_training_noises(wham_noise_root: str) -> None:
    """Augment 0.8x and 1.2x speed variants of training noises."""
    training_root = os.path.join(wham_noise_root, "tr")

    if not os.path.isdir(training_root):
        raise FileNotFoundError(f"WHAM! training noise directory was not found: {training_root}")

    filenames = []

    for filename in sorted(os.listdir(training_root)):
        if not filename.endswith(".wav") or filename.endswith(("sp08.wav", "sp12.wav")):
            continue

        if os.path.isfile(os.path.join(training_root, filename)):
            filenames.append(filename)

    if not filenames:
        raise ValueError(f"No original WHAM! training noise files were found in {training_root}.")

    if IS_TQDM_AVAILABLE:
        filenames = tqdm(filenames, desc="Augmenting WHAM! training noise", unit="file")

    for filename in filenames:
        stem, _ = os.path.splitext(filename)
        source_path = os.path.join(training_root, filename)
        variants = []

        for speed, suffix in [(0.8, "sp08"), (1.2, "sp12")]:
            target_path = os.path.join(training_root, f"{stem}{suffix}.wav")

            if not os.path.isfile(target_path):
                variants.append((speed, target_path))

        if not variants:
            continue

        waveform, sample_rate = torchaudio.load(source_path)

        if sample_rate != 16000 or waveform.size(0) < 1 or waveform.size(-1) < 1:
            raise ValueError(f"Expected nonempty 16 kHz noise: {source_path}")

        waveform = waveform[0]

        for speed, target_path in variants:
            augmented, _ = aF.speed(waveform, sample_rate, factor=speed)
            temp_path = f"{target_path}.{uuid.uuid4().hex[:8]}.wav"

            try:
                torchaudio.save(temp_path, augmented.unsqueeze(dim=0), sample_rate)
                os.replace(temp_path, target_path)
            finally:
                if os.path.exists(temp_path):
                    os.remove(temp_path)


def _gather_noises(wham_noise_root: str, subset: str) -> list[str]:
    """Find local WHAM! noise files for a LibriSpeech subset."""
    wham_split_by_librispeech_split = {"train": "tr", "dev": "cv", "test": "tt"}
    split, *_ = subset.split("-", maxsplit=1)
    noise_subset = wham_split_by_librispeech_split[split]
    subset_root = os.path.join(wham_noise_root, noise_subset)

    if not os.path.isdir(subset_root):
        raise FileNotFoundError(f"WHAM! noise subset directory was not found: {subset_root}")

    noises = []

    for filename in sorted(os.listdir(subset_root)):
        if not filename.endswith(".wav"):
            continue

        path = os.path.join(subset_root, filename)

        if os.path.isfile(path):
            relative_path = os.path.relpath(path, wham_noise_root)
            noises.append(relative_path)

    if not noises:
        raise ValueError(f"No WHAM! noise audio files were found in {subset_root}.")

    return noises


def _gain_for_target_loudness(
    waveform: torch.Tensor, sample_rate: int, target: float, path: str
) -> float:
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(dim=0)

    loudness = aF.loudness(waveform, sample_rate)
    loudness = loudness.item()

    if not math.isfinite(loudness):
        raise ValueError(f"Cannot normalize silent or invalid audio: {path}")

    gain = 10 ** ((target - loudness) / 20)
    peak = waveform.abs().max()
    peak = peak.item()

    if peak * gain >= 1:
        gain = 0.9 / peak

    return gain


def _create_metadata(
    subset: str,
    metadata_path: str,
    librispeech_root: str,
    wham_noise_root: str,
    num_sources: int,
    num_mixtures: int | None,
    seed: int,
    source_loudness: tuple[float, float],
    noise_loudness: tuple[float, float],
) -> None:
    """Select speech and noise and store their gains for reproducible mixtures."""
    for name, loudness_range in (
        ("source_loudness", source_loudness),
        ("noise_loudness", noise_loudness),
    ):
        if len(loudness_range) != 2 or not all(map(math.isfinite, loudness_range)):
            raise ValueError(f"{name} must contain two finite values.")

        if loudness_range[0] >= loudness_range[1]:
            raise ValueError(f"{name} minimum must be less than maximum.")

    is_training = subset.startswith("train-")

    speakers = _gather_utterances(librispeech_root, subset)
    noises = _gather_noises(wham_noise_root, subset)

    if len(speakers) < num_sources:
        raise ValueError(f"Need {num_sources} speakers, found {len(speakers)}.")

    if num_mixtures is None:
        # https://github.com/ShakedDovrat/LibriMix/blob/ab093637a7d9f47f67381a2a07491106f71e798d/scripts/create_librimix_metadata.py#L239-L241
        if is_training:
            num_mixtures = 20000
        elif num_sources >= 10:
            num_mixtures = 1000
        else:
            num_mixtures = 3000

    if num_mixtures < 1:
        raise ValueError("num_mixtures must be positive.")

    generator = torch.Generator()
    generator.manual_seed(seed)
    speaker_ids = sorted(speakers)
    fields = ["mixture_ID"]

    for index in range(1, num_sources + 1):
        fields += [f"source_{index}_path", f"source_{index}_gain"]

    fields += ["noise_path", "noise_gain"]

    rows = []
    seen = set()
    attempts = 0
    max_attempts = 100 * num_mixtures

    if IS_TQDM_AVAILABLE:
        pbar = tqdm(total=num_mixtures, desc=f"Creating metadata ({subset})", unit="mixture")
    else:
        pbar = None

    while len(rows) < num_mixtures and attempts < max_attempts:
        attempts += 1
        speaker_indices = torch.randperm(len(speaker_ids), generator=generator)
        speaker_indices = speaker_indices.tolist()
        speaker_indices = speaker_indices[:num_sources]
        selected = []

        for speaker_index in speaker_indices:
            speaker_id = speaker_ids[speaker_index]
            candidates = speakers[speaker_id]
            utterance_index = torch.randint(len(candidates), (), generator=generator)
            utterance_index = utterance_index.item()
            selected.append(candidates[utterance_index])

        selected_paths = []

        for item in selected:
            selected_paths.append(item["path"])

        key = tuple(sorted(selected_paths))

        if key in seen:
            continue

        source_ids = []

        for path in key:
            source_id, *_ = os.path.splitext(os.path.basename(path))
            source_ids.append(source_id)

        original_id = "_".join(source_ids)

        if len(original_id) > 240:
            mix_id = hashlib.md5(original_id.encode())
            mix_id = mix_id.hexdigest()
        else:
            mix_id = original_id

        noise_index = torch.randint(len(noises), (), generator=generator)
        noise_index = noise_index.item()
        noise_item = noises[noise_index]
        mixture = None
        gains = []

        for item in selected:
            path = os.path.join(librispeech_root, item["path"])
            waveform, sample_rate = torchaudio.load(path)

            if sample_rate != 16000 or waveform.size(-1) < 6400:
                raise ValueError(f"Expected at least 0.4 seconds of 16 kHz audio: {path}")

            waveform = waveform[0]
            min_lufs, max_lufs = source_loudness
            target = min_lufs + (max_lufs - min_lufs) * torch.rand((), generator=generator)
            target = target.item()
            gain = _gain_for_target_loudness(waveform, sample_rate, target, path)
            gains.append(gain)
            source = gain * waveform

            if mixture is None:
                mixture = source
            else:
                if mixture.size(-1) < source.size(-1):
                    mixture = F.pad(mixture, (0, source.size(-1) - mixture.size(-1)))
                elif source.size(-1) < mixture.size(-1):
                    source = F.pad(source, (0, mixture.size(-1) - source.size(-1)))

                mixture = mixture + source

        longest_length = mixture.size(-1)
        noise_path = os.path.join(wham_noise_root, noise_item)
        noise, noise_rate = torchaudio.load(noise_path)

        if noise_rate != 16000 or noise.size(-1) < 6400:
            raise ValueError(f"Expected at least 0.4 seconds of 16 kHz noise: {noise_path}")

        if not is_training and noise.size(-1) < longest_length:
            continue

        noise = noise[0, :longest_length]

        if noise.size(-1) < longest_length:
            noise = F.pad(noise, (0, longest_length - noise.size(-1)))

        seen.add(key)
        min_lufs, max_lufs = noise_loudness
        target = min_lufs + (max_lufs - min_lufs) * torch.rand((), generator=generator)
        target = target.item()
        noise_gain = _gain_for_target_loudness(noise, noise_rate, target, noise_path)
        mixture += noise_gain * noise
        peak = mixture.abs().max()
        peak = peak.item()

        if peak > 0.9:
            common_gain = 0.9 / peak
        else:
            common_gain = 1.0

        row = {"mixture_ID": mix_id}

        for index, (item, gain) in enumerate(zip(selected, gains[:num_sources]), start=1):
            row[f"source_{index}_path"] = item["path"]
            row[f"source_{index}_gain"] = str(gain * common_gain)

        row["noise_path"] = noise_item
        row["noise_gain"] = str(noise_gain * common_gain)

        rows.append(row)

        if IS_TQDM_AVAILABLE:
            pbar.update(1)

    if IS_TQDM_AVAILABLE:
        pbar.close()

    if len(rows) != num_mixtures:
        raise ValueError(f"Could select only {len(rows)} of {num_mixtures} unique mixtures.")

    os.makedirs(os.path.dirname(metadata_path), exist_ok=True)

    with tempfile.NamedTemporaryFile(
        "w", newline="", dir=os.path.dirname(metadata_path), delete=False
    ) as file:
        temp_path = file.name

        try:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        except BaseException:
            os.remove(temp_path)
            raise

    os.replace(temp_path, metadata_path)

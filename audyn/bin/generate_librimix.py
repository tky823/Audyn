import csv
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
        librimix_root="${data_root}/Libri${num_sources}Mix"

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

    metadata_url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/librimix_metadata.zip"

    if root is None:
        raise ValueError("Set root directory.")

    if num_sources not in [2, 3]:
        raise ValueError("num_sources must be 2 or 3.")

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
    supported_types = {"mix_clean", "mix_both", "mix_single"}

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
    librimix_root = config.librimix_root or os.path.join(root, "LibriMix")
    metadata_root = config.metadata_root

    if metadata_root is None:
        if num_sources in [2, 3]:
            metadata_root = os.path.join(audyn_cache_dir, "data", "librimix")

            logger = get_logger("generate_librimix")
            logger.info(f"Generate Libri{num_sources}Mix from {metadata_root}.")

            archive_path = os.path.join(metadata_root, "librimix_metadata.zip")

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
                if not os.path.isfile(os.path.join(metadata_root, name)):
                    missing.append(name)

            with zipfile.ZipFile(archive_path) as archive:
                if not set(missing).issubset(archive.namelist()):
                    raise ValueError("LibriMix metadata archive is missing required CSV files.")

                for name in missing:
                    archive.extract(name, metadata_root)
        else:
            metadata_root = os.path.join(librimix_root, "metadata")

    for subset in subsets:
        metadata_path = os.path.join(
            metadata_root, f"libri{num_sources}mix", f"libri{num_sources}mix_{subset}.csv"
        )

        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(metadata_path)

        subset_name = subset.replace("-clean", "")
        _sample_rate = sample_rate // 1000
        audio_root = os.path.join(librimix_root, f"wav{_sample_rate}k", mode, subset_name)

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
    # TODO: support WHAM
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
            for row in csv.DictReader(metadata_file):
                mix_id = row["mixture_ID"]
                sources = []

                for index in range(1, num_sources + 1):
                    path = os.path.join(librispeech_root, row[f"source_{index}_path"])
                    source, sample_rate = torchaudio.load(path)
                    source = source[0]  # based on official implementation

                    if sample_rate != 16000 or source.size(0) < 1:
                        raise ValueError(f"Expected 16 kHz audio: {path}")

                    gain = float(row[f"source_{index}_gain"])
                    sources.append(gain * source)

                if sample_rate != 16000:
                    resampled_sources = []

                    for source in sources:
                        resampled_sources.append(aF.resample(source, 16000, sample_rate))

                    sources = resampled_sources

                timesteps = sources[0].size(-1)

                for source in sources[1:]:
                    if mode == "min":
                        timesteps = min(timesteps, source.size(-1))
                    else:
                        timesteps = max(timesteps, source.size(-1))

                _sources = []

                for source in sources:
                    source = F.pad(source, (0, timesteps - source.size(-1)))
                    _sources.append(source)

                sources = _sources

                filename = f"{mix_id}.wav"
                paths = []

                for index, source in enumerate(sources[:num_sources], start=1):
                    source = source.unsqueeze(dim=0)
                    _filename = os.path.join(f"s{index}", filename)
                    path = os.path.join(temp_root, _filename)
                    torchaudio.save(path, source, sample_rate)
                    path = os.path.join(audio_root, _filename)
                    paths.append(os.path.abspath(path))

                if name == "mix_both":
                    pass
                else:
                    sources = sources[:num_sources]

                mixture = torch.stack(sources)
                mixture = mixture.sum(dim=0, keepdim=True)
                path = os.path.join(temp_root, name, filename)
                torchaudio.save(path, mixture, sample_rate)

        shutil.move(temp_root, audio_root)

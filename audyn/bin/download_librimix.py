import os
import uuid
import zipfile

from omegaconf import DictConfig, OmegaConf

from ..utils import audyn_cache_dir
from ..utils._github import download_file_from_github_release
from ..utils._hydra import main as audyn_main
from ..utils.data.download import DEFAULT_CHUNK_SIZE
from .download_librispeech import download_librispeech
from .download_wham_noise import download_wham_noise


@audyn_main(config_name="download-librimix")
def main(config: DictConfig) -> None:
    """Download the source audio and metadata needed to generate LibriMix.

    .. code-block:: shell

        data_root="./data"
        librispeech_root="${data_root}/LibriSpeech"
        wham_noise_root="${data_root}/wham_noise"
        download_metadata=true
        chunk_size=8192  # chunk size in byte to download

        audyn-download-librimix \
        root="${data_root}" \
        librispeech_root="${librispeech_root}" \
        wham_noise_root="${wham_noise_root}" \
        download_metadata=${download_metadata} \
        chunk_size=${chunk_size}

    This command does not generate LibriMix audio.

    """
    download_librimix(config)


def download_librimix(config: DictConfig) -> None:
    root = config.root
    librispeech_root = config.librispeech_root
    wham_noise_root = config.wham_noise_root
    metadata_root = config.metadata_root
    download_metadata = config.download_metadata
    unpack = config.unpack
    chunk_size = config.chunk_size

    metadata_url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/librimix_metadata.zip"

    if root is None:
        raise ValueError("Set root directory.")

    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if metadata_root is None:
        metadata_root = os.path.join(audyn_cache_dir, "data", "librimix")

    subsets = ["train-clean-100", "train-clean-360", "dev-clean", "test-clean"]
    metadata_names = []

    for num_sources in [2, 3]:
        for subset in subsets:
            metadata_names.append(f"libri{num_sources}mix/libri{num_sources}mix_{subset}.csv")

    missing = []

    for name in metadata_names:
        if not os.path.isfile(os.path.join(metadata_root, name)):
            missing.append(name)

    archive_path = os.path.join(metadata_root, "librimix_metadata.zip")

    librispeech_config = OmegaConf.create(
        {
            "root": root,
            "librispeech_root": librispeech_root,
            "subsets": subsets,
            "unpack": unpack,
            "chunk_size": chunk_size,
        }
    )
    wham_noise_config = OmegaConf.create(
        {
            "root": root,
            "wham_noise_root": wham_noise_root,
            "unpack": unpack,
            "chunk_size": chunk_size,
        }
    )
    download_librispeech(librispeech_config)
    download_wham_noise(wham_noise_config)

    if not download_metadata or not missing:
        return

    if not os.path.exists(archive_path):
        temp_path = f"{archive_path}.{uuid.uuid4().hex[:8]}"

        try:
            download_file_from_github_release(metadata_url, temp_path, chunk_size=chunk_size)
            os.replace(temp_path, archive_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    with zipfile.ZipFile(archive_path) as archive:
        if not set(missing).issubset(archive.namelist()):
            raise ValueError("LibriMix metadata archive is missing required CSV files.")

        for name in missing:
            archive.extract(name, metadata_root)

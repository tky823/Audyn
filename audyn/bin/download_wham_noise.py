import os
import shutil
import tempfile
import uuid
import zipfile

from omegaconf import DictConfig

from ..utils._hydra import main as audyn_main
from ..utils.data.download import DEFAULT_CHUNK_SIZE, download_file


@audyn_main(config_name="download-wham-noise")
def main(config: DictConfig) -> None:
    """Download WHAM! noise dataset.

    .. code-block:: shell

        data_root="./data"  # root directory to save .zip file.
        wham_noise_root="${data_root}/wham_noise"
        unpack=true  # unpack .zip or not
        chunk_size=8192  # chunk size in byte to download

        audyn-download-wham-noise \
        root="${data_root}" \
        wham_noise_root="${wham_noise_root}" \
        unpack=${unpack} \
        chunk_size=${chunk_size}

    """
    download_wham_noise(config)


def download_wham_noise(config: DictConfig) -> None:
    root = config.root
    wham_noise_root = config.wham_noise_root
    unpack = config.unpack
    chunk_size = config.chunk_size

    url = "https://my-bucket-a8b4b49c25c811ee9a7e8bba05fa24c7.s3.amazonaws.com/wham_noise.zip"
    filename = "wham_noise.zip"
    default_name = "wham_noise"

    if root is None:
        raise ValueError("Set root directory.")

    if unpack is None:
        unpack = True

    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if wham_noise_root is None:
        wham_noise_root = os.path.join(root, default_name)

    if unpack and os.path.isdir(wham_noise_root):
        return

    os.makedirs(root, exist_ok=True)
    archive_path = os.path.join(root, filename)

    if not os.path.exists(archive_path):
        _download_wham(url, archive_path, chunk_size=chunk_size)

    if unpack:
        _unpack_zip(archive_path, wham_noise_root)


def _download_wham(url: str, path: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
    temp_path = f"{path}.{uuid.uuid4().hex[:8]}"

    try:
        download_file(url, temp_path, chunk_size=chunk_size)
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _unpack_zip(path: str, wham_noise_root: str) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        with zipfile.ZipFile(path) as archive:
            archive.extractall(temp_dir)

        extracted = os.path.join(temp_dir, "wham_noise")

        if not os.path.isdir(extracted):
            raise ValueError("WHAM archive does not contain wham_noise directory.")

        os.makedirs(os.path.dirname(os.path.abspath(wham_noise_root)), exist_ok=True)
        shutil.move(extracted, wham_noise_root)

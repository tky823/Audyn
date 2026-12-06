import os
import shutil
import sys
import tarfile
import tempfile
import uuid

from omegaconf import DictConfig

from ..utils._hydra import main as audyn_main
from ..utils.data.download import DEFAULT_CHUNK_SIZE, download_file


@audyn_main(config_name="download-librispeech")
def main(config: DictConfig) -> None:
    """Download LibriSpeech dataset.

    .. code-block:: shell

        data_root="./data"  # root directory to save .tar.gz files.
        librispeech_root="${data_root}/LibriSpeech"
        unpack=true  # unpack .tar.gz or not
        chunk_size=8192  # chunk size in byte to download

        audyn-download-librispeech \
        root="${data_root}" \
        librispeech_root="${librispeech_root}" \
        unpack=${unpack} \
        chunk_size=${chunk_size}

    Supported subsets are dev-clean, dev-other, test-clean, test-other,
    train-clean-100, train-clean-360, and train-other-500.

    """
    download_librispeech(config)


def download_librispeech(config: DictConfig) -> None:
    root = config.root
    librispeech_root = config.librispeech_root
    subsets = config.subsets
    unpack = config.unpack
    chunk_size = config.chunk_size

    url = "https://www.openslr.org/resources/12/"
    supported_subsets = [
        "train-clean-100",
        "train-clean-360",
        "train-other-500",
        "dev-clean",
        "dev-other",
        "test-clean",
        "test-other",
    ]

    if root is None:
        raise ValueError("Set root directory.")

    if not subsets or isinstance(subsets, str):
        raise ValueError("Set subsets to a nonempty list of LibriSpeech subset names.")

    invalid_subsets = set(subsets) - set(supported_subsets)

    if invalid_subsets:
        raise ValueError(f"Unsupported LibriSpeech subsets: {sorted(invalid_subsets)}")

    if unpack is None:
        unpack = True

    if chunk_size is None:
        chunk_size = DEFAULT_CHUNK_SIZE

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    if librispeech_root is None:
        librispeech_root = os.path.join(root, "LibriSpeech")

    os.makedirs(root, exist_ok=True)

    for subset in subsets:
        subset_root = os.path.join(librispeech_root, subset)

        if unpack and os.path.isdir(subset_root) and os.listdir(subset_root):
            continue

        filename = f"{subset}.tar.gz"
        _url = url + filename
        path = os.path.join(root, filename)

        if not os.path.exists(path):
            _download_librispeech(_url, path, chunk_size=chunk_size)

        if unpack:
            _unpack_targz(path, librispeech_root=librispeech_root, subset=subset)


def _download_librispeech(url: str, path: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> None:
    temp_path = path + str(uuid.uuid4())[:8]

    try:
        download_file(url, temp_path, chunk_size=chunk_size)
        shutil.move(temp_path, path)
    except (Exception, KeyboardInterrupt) as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise e


def _unpack_targz(path: str, librispeech_root: str, subset: str) -> None:
    os.makedirs(librispeech_root, exist_ok=True)
    destination = os.path.join(librispeech_root, subset)

    with tempfile.TemporaryDirectory(dir=librispeech_root) as temp_dir:
        with tarfile.open(path, "r:gz") as archive:
            prefix = f"LibriSpeech/{subset}/"
            metadata_files = (
                "LICENSE.TXT",
                "README.TXT",
                "CHAPTERS.TXT",
                "SPEAKERS.TXT",
                "BOOKS.TXT",
            )
            members = archive.getmembers()

            for member in members:
                name = member.name.removeprefix("./")
                allowed_root = name in ("LibriSpeech", f"LibriSpeech/{subset}") or name in (
                    f"LibriSpeech/{filename}" for filename in metadata_files
                )

                if not allowed_root and not name.startswith(prefix):
                    raise ValueError(f"Unexpected path in LibriSpeech archive: {member.name}")

                if ".." in name.split("/") or not (member.isdir() or member.isfile()):
                    raise ValueError(f"Unsafe member in LibriSpeech archive: {member.name}")

            if sys.version_info >= (3, 12):
                archive.extractall(temp_dir, members=members, filter="data")
            else:
                archive.extractall(temp_dir, members=members)

        extracted = os.path.join(temp_dir, "LibriSpeech", subset)

        if not os.path.isdir(extracted) or not os.listdir(extracted):
            raise ValueError(f"LibriSpeech archive does not contain {subset}.")

        if os.path.exists(destination):
            if os.path.isdir(destination) and not os.listdir(destination):
                os.rmdir(destination)
            else:
                raise FileExistsError(f"Destination already exists: {destination}")

        shutil.move(extracted, destination)

        for filename in metadata_files:
            source = os.path.join(temp_dir, "LibriSpeech", filename)
            target = os.path.join(librispeech_root, filename)

            if os.path.isfile(source) and not os.path.exists(target):
                shutil.move(source, target)

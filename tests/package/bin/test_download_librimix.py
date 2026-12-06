import os
import zipfile

import pytest
from omegaconf import DictConfig, OmegaConf

from audyn.bin import download_librimix as module
from audyn.utils.data.download import DEFAULT_CHUNK_SIZE

SUBSETS = [
    "train-clean-100",
    "train-clean-360",
    "dev-clean",
    "test-clean",
]
METADATA_NAMES = [
    f"libri{num_sources}mix/libri{num_sources}mix_{subset}.csv"
    for num_sources in (2, 3)
    for subset in SUBSETS
]


def make_config(tmp_path, **overrides) -> DictConfig:
    temp_dir = os.fspath(tmp_path)
    values = {
        "root": os.path.join(temp_dir, "data"),
        "librispeech_root": None,
        "wham_noise_root": None,
        "metadata_root": os.path.join(temp_dir, "metadata"),
        "download_metadata": True,
        "unpack": True,
        "chunk_size": None,
    }
    values.update(overrides)

    return OmegaConf.create(values)


def unexpected_download(*args, **kwargs):
    pytest.fail("Unexpected download")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [({"root": None}, "Set root directory"), ({"chunk_size": 0}, "chunk_size must be positive")],
)
def test_invalid_config_fails_before_download(tmp_path, monkeypatch, overrides, message):
    monkeypatch.setattr(module, "download_librispeech", unexpected_download)

    with pytest.raises(ValueError, match=message):
        module.download_librimix(make_config(tmp_path, **overrides))


def test_delegates_downloads_without_metadata(tmp_path, monkeypatch):
    temp_dir = os.fspath(tmp_path)
    librispeech_configs = []
    wham_noise_configs = []
    monkeypatch.setattr(module, "download_librispeech", librispeech_configs.append)
    monkeypatch.setattr(module, "download_wham_noise", wham_noise_configs.append)
    monkeypatch.setattr(module, "download_file_from_github_release", unexpected_download)

    module.download_librimix(make_config(tmp_path, download_metadata=False))

    assert [OmegaConf.to_container(config) for config in librispeech_configs] == [
        {
            "root": os.path.join(temp_dir, "data"),
            "librispeech_root": None,
            "subsets": SUBSETS,
            "unpack": True,
            "chunk_size": DEFAULT_CHUNK_SIZE,
        }
    ]
    assert [OmegaConf.to_container(config) for config in wham_noise_configs] == [
        {
            "root": os.path.join(temp_dir, "data"),
            "wham_noise_root": None,
            "unpack": True,
            "chunk_size": DEFAULT_CHUNK_SIZE,
        }
    ]


def test_extracts_only_missing_metadata_from_existing_archive(tmp_path, monkeypatch):
    metadata_root = os.path.join(os.fspath(tmp_path), "metadata")
    os.makedirs(metadata_root)
    existing_path = os.path.join(metadata_root, METADATA_NAMES[0])
    os.makedirs(os.path.dirname(existing_path))

    with open(existing_path, "w") as file:
        file.write("existing")

    with zipfile.ZipFile(os.path.join(metadata_root, "librimix_metadata.zip"), "w") as archive:
        for name in METADATA_NAMES:
            archive.writestr(name, "archive")

    monkeypatch.setattr(module, "download_librispeech", lambda config: None)
    monkeypatch.setattr(module, "download_wham_noise", lambda config: None)
    monkeypatch.setattr(module, "download_file_from_github_release", unexpected_download)

    module.download_librimix(make_config(tmp_path))

    with open(existing_path) as file:
        assert file.read() == "existing"

    for name in METADATA_NAMES[1:]:
        with open(os.path.join(metadata_root, name)) as file:
            assert file.read() == "archive"


def test_failed_metadata_download_removes_temporary_file(tmp_path, monkeypatch):
    metadata_root = os.path.join(os.fspath(tmp_path), "metadata")
    monkeypatch.setattr(module, "download_librispeech", lambda config: None)
    monkeypatch.setattr(module, "download_wham_noise", lambda config: None)

    def fail_after_writing(_url, path, *, chunk_size) -> None:
        assert chunk_size == DEFAULT_CHUNK_SIZE

        destination = os.path.join(metadata_root, "librimix_metadata.zip")

        assert path.startswith(f"{destination}.")

        os.makedirs(metadata_root)

        with open(path, "wb") as file:
            file.write(b"partial")

        raise RuntimeError("download failed")

    monkeypatch.setattr(module, "download_file_from_github_release", fail_after_writing)

    with pytest.raises(RuntimeError, match="download failed"):
        module.download_librimix(make_config(tmp_path))

    assert os.listdir(metadata_root) == []

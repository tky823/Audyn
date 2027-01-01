import os
import tempfile
from urllib.request import Request, urlopen

import torch
import torchaudio
from audyn_testing import allclose
from audyn_testing.utils import audyn_testing_cache_dir

from audyn.transforms.madmom import (
    MadmomMelSpectrogram,
    MadmomShortTimeFourierTransform,
    MadmomSpectrogram,
)
from audyn.utils._github import download_file_from_github_release


def test_madmom_stft() -> None:
    audio_url = "https://pytorch-tutorial-assets.s3.amazonaws.com/VOiCES_devkit/source-16k/train/sp0307/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"  # noqa: E501
    chunk_size = 8192

    # regression test
    with tempfile.TemporaryDirectory() as temp_dir:
        filename = os.path.basename(audio_url)
        audio_path = os.path.join(temp_dir, filename)

        request = Request(audio_url)

        with urlopen(request) as response, open(audio_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)

                if not chunk:
                    break

                f.write(chunk)

        waveform, sample_rate = torchaudio.load(audio_path)
        waveform = waveform.mean(dim=0)

    url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/test_madmom_transforms.pth"
    path = os.path.join(audyn_testing_cache_dir, "test_madmom_transforms.pth")
    download_file_from_github_release(url, path)

    data = torch.load(path, weights_only=True)

    expected_output = data["stft_exclude_nyquist"]["output"]

    transform = MadmomShortTimeFourierTransform()
    output = transform(waveform)

    allclose(output, expected_output, atol=1e-4)

    expected_output = data["stft_include_nyquist"]["output"]

    transform = MadmomShortTimeFourierTransform(include_nyquist=True)
    output = transform(waveform)

    allclose(output, expected_output, atol=1e-5)


def test_madmom_spectrogram() -> None:
    audio_url = "https://pytorch-tutorial-assets.s3.amazonaws.com/VOiCES_devkit/source-16k/train/sp0307/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"  # noqa: E501
    chunk_size = 8192

    # regression test
    with tempfile.TemporaryDirectory() as temp_dir:
        filename = os.path.basename(audio_url)
        audio_path = os.path.join(temp_dir, filename)

        request = Request(audio_url)

        with urlopen(request) as response, open(audio_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)

                if not chunk:
                    break

                f.write(chunk)

        waveform, sample_rate = torchaudio.load(audio_path)
        waveform = waveform.mean(dim=0)

    url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/test_madmom_transforms.pth"
    path = os.path.join(audyn_testing_cache_dir, "test_madmom_transforms.pth")
    download_file_from_github_release(url, path)

    data = torch.load(path, weights_only=True)

    expected_output = data["spectrogram"]["output"]

    transform = MadmomSpectrogram()
    output = transform(waveform)

    allclose(output, expected_output, atol=1e-5)


def test_madmom_melspectrogram() -> None:
    audio_url = "https://pytorch-tutorial-assets.s3.amazonaws.com/VOiCES_devkit/source-16k/train/sp0307/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav"  # noqa: E501
    chunk_size = 8192

    # regression test
    with tempfile.TemporaryDirectory() as temp_dir:
        filename = os.path.basename(audio_url)
        audio_path = os.path.join(temp_dir, filename)

        request = Request(audio_url)

        with urlopen(request) as response, open(audio_path, "wb") as f:
            while True:
                chunk = response.read(chunk_size)

                if not chunk:
                    break

                f.write(chunk)

        waveform, sample_rate = torchaudio.load(audio_path)
        waveform = waveform.mean(dim=0)

    url = "https://github.com/tky823/Audyn/releases/download/v0.4.0/test_madmom_transforms.pth"
    path = os.path.join(audyn_testing_cache_dir, "test_madmom_transforms.pth")
    download_file_from_github_release(url, path)

    data = torch.load(path, weights_only=True)

    expected_output = data["melspectrogram"]["output"]

    transform = MadmomMelSpectrogram(sample_rate)
    output = transform(waveform)

    allclose(output, expected_output, atol=1e-5)

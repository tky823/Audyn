import os

import torch
from audyn_testing import allclose
from audyn_testing.utils import audyn_testing_cache_dir

from audyn.models.muq import MuQ, MuQMaskedTokenModel, MuQRVQ
from audyn.utils._github import download_file_from_github_release


def test_muq() -> None:
    # regression test
    url = "https://github.com/tky823/Audyn/releases/download/v0.3.0/test_official_muq.pth"  # noqa: E501
    path = os.path.join(audyn_testing_cache_dir, "test_official_muq.pth")
    download_file_from_github_release(url, path)

    data = torch.load(path, weights_only=True)

    # MSD
    spectrogram = data["msd"]["spectrogram"]
    expected_logits = data["msd"]["logits"]

    model = MuQ.build_from_pretrained("muq_msd")
    model.eval()

    with torch.no_grad():
        logits = model(spectrogram)

    allclose(logits, expected_logits, atol=1e-4)


def test_muq_masked_token_model() -> None:
    # regression test
    url = "https://github.com/tky823/Audyn/releases/download/v0.3.0/test_official_muq.pth"  # noqa: E501
    path = os.path.join(audyn_testing_cache_dir, "test_official_muq.pth")
    download_file_from_github_release(url, path)

    data = torch.load(path, weights_only=True)

    # MSD
    spectrogram = data["msd"]["spectrogram"]
    expected_logits = data["msd"]["logits"]

    model = MuQMaskedTokenModel.build_from_pretrained("muq_msd")
    projector: MuQRVQ = model.projector
    model.masker.mask_rate = 0
    model.eval()

    batch_size, _, n_frames = spectrogram.size()

    with torch.no_grad():
        logits, indices, masking_mask = model(spectrogram)

    assert masking_mask.size() == (
        batch_size,
        projector.num_stages,
        n_frames // projector.downsample_rate,
    )
    assert torch.equal(data["msd"]["indices"], indices)

    allclose(logits, expected_logits, atol=1e-4)

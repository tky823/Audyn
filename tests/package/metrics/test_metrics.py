import os
import sys
import tempfile
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from audyn_testing.utils import select_random_port
from audyn_testing.utils.ddp import retry_on_file_not_found, set_ddp_environment

from audyn.metrics import MeanMetric

# Use forkserver on Unix-like systems (faster), spawn on Windows (only option)
_MP_START_METHOD = "forkserver" if sys.platform != "win32" else "spawn"


def test_mean_metric() -> None:
    torch.manual_seed(0)

    num_samples = 10
    samples = torch.randn((num_samples,))
    expected_mean = torch.mean(samples)

    # torch.Tensor
    metric = MeanMetric()

    for sample in samples:
        metric.update(sample)

    mean = metric.compute()

    assert torch.allclose(mean, expected_mean)

    # list
    metric = MeanMetric()

    for sample in samples.tolist():
        metric.update(sample)

    mean = metric.compute()

    assert torch.allclose(mean, expected_mean)


@retry_on_file_not_found(3)
@pytest.mark.ddp
def test_mean_metric_ddp() -> None:
    port = select_random_port()
    seed = 0
    world_size = 2

    batch_size = 8

    torch.manual_seed(seed)
    processes = []

    with tempfile.TemporaryDirectory() as temp_dir:
        ctx = mp.get_context(_MP_START_METHOD)

        for rank in range(world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            process = ctx.Process(
                target=run_mean_metric,
                args=(rank, world_size, port),
                kwargs={
                    "batch_size": batch_size,
                    "seed": seed,
                    "path": path,
                },
            )
            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        rank = 0
        path = os.path.join(temp_dir, f"{rank}.pth")
        reference_state_dict = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )
        reference_loss = reference_state_dict["loss"]
        reference_metric = reference_state_dict["metric"]

        gathered_loss = [reference_loss]

        for rank in range(1, world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            state_dict = torch.load(
                path,
                map_location="cpu",
                weights_only=True,
            )
            loss = state_dict["loss"]
            metric = state_dict["metric"]

            assert torch.allclose(reference_metric, metric)

            gathered_loss.append(loss)

        gathered_loss = torch.cat(gathered_loss, dim=0)
        gathered_metric = torch.mean(gathered_loss)

        assert torch.allclose(reference_metric, gathered_metric)


def run_mean_metric(
    rank: int,
    world_size: int,
    port: int,
    batch_size: int,
    seed: int = 0,
    path: str = None,
) -> None:
    set_ddp_environment(rank, world_size, port)

    dist.init_process_group(
        backend="gloo",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=10),
    )
    torch.manual_seed(seed)

    g = torch.Generator()
    g.manual_seed(rank)

    metric = MeanMetric()

    loss = torch.randn((batch_size,), generator=g)

    for _loss in loss:
        metric.update(_loss)

    state_dict = {
        "loss": loss,
        "metric": metric.compute(),
    }
    torch.save(state_dict, path)

    dist.destroy_process_group()

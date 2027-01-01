import os
import sys
import tempfile
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from audyn_testing import allclose
from audyn_testing.utils import select_random_port
from audyn_testing.utils.ddp import retry_on_file_not_found, set_ddp_environment
from omegaconf import OmegaConf

from audyn.functional.clustering import (
    initialize_centroids,
    kmeans_clustering,
    online_kmeans_clustering,
)

IS_WINDOWS = sys.platform == "win32"

# Use forkserver on Unix-like systems (faster), spawn on Windows (only option)
_MP_START_METHOD = "forkserver" if sys.platform != "win32" else "spawn"


def test_kmeans_clustering() -> None:
    torch.manual_seed(0)

    batch_size_per_cluster, embedding_dim = 10, 2
    num_clusters = 3
    n_iter = 5

    # w/ initialized centroids
    input1 = 0.5 * torch.randn((batch_size_per_cluster, embedding_dim)) - 1
    input2 = torch.randn((batch_size_per_cluster, embedding_dim))
    input3 = torch.randn((batch_size_per_cluster, embedding_dim)) + 2
    input = torch.cat([input1, input2, input3], dim=0)
    indices = torch.randperm(input.size(0))[:num_clusters]
    indices = indices.tolist()
    centroids = input[indices]

    indices, centroids = kmeans_clustering(
        input,
        centroids=centroids,
        n_iter=n_iter,
    )

    # w/o initialized centroids
    input1 = 0.5 * torch.randn((batch_size_per_cluster, embedding_dim)) - 1
    input2 = torch.randn((batch_size_per_cluster, embedding_dim))
    input3 = torch.randn((batch_size_per_cluster, embedding_dim)) + 2
    input = torch.cat([input1, input2, input3], dim=0)

    indices, centroids = kmeans_clustering(
        input,
        num_clusters=num_clusters,
        n_iter=n_iter,
    )


@pytest.mark.ddp
def test_kmeans_clustering_ddp() -> None:
    port = select_random_port()
    seed = 0
    world_size = 2

    torch.manual_seed(seed)

    batch_size, embedding_dim = 10, 4
    n_iter = 10

    with tempfile.TemporaryDirectory() as temp_dir:
        ctx = mp.get_context(_MP_START_METHOD)
        processes = []

        for rank in range(world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            process = ctx.Process(
                target=run_kmeans_clustering,
                args=(rank, world_size, port),
                kwargs={
                    "seed": seed,
                    "path": path,
                    "batch_size": batch_size,
                    "embedding_dim": embedding_dim,
                },
            )
            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        input = []

        for rank in range(world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            data_rank = torch.load(
                path,
                weights_only=True,
            )
            input.append(data_rank["input"])

        input = torch.cat(input, dim=0)

        indices, centroids = kmeans_clustering(
            input,
            num_clusters=world_size,
            n_iter=n_iter,
            seed=seed,
        )
        indices = indices.view(world_size, batch_size)

        for rank, indices_rank in enumerate(indices):
            path = os.path.join(temp_dir, f"{rank}.pth")
            data_rank = torch.load(
                path,
                weights_only=True,
            )

            assert data_rank["indices"].size() == (batch_size,)
            assert torch.equal(data_rank["indices"], indices_rank)

            assert data_rank["centroids"].size() == (world_size, embedding_dim)
            allclose(data_rank["centroids"], centroids)


@retry_on_file_not_found(3)
@pytest.mark.ddp
def test_minibatch_kmeans_clustering_ddp() -> None:
    port = select_random_port()
    seed = 0
    world_size = 2

    torch.manual_seed(seed)

    batch_size, embedding_dim = 3, 4
    n_iter = 5

    with tempfile.TemporaryDirectory() as temp_dir:
        ctx = mp.get_context(_MP_START_METHOD)
        processes = []

        for rank in range(world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            process = ctx.Process(
                target=run_minibatch_kmeans_clustering,
                args=(rank, world_size, port),
                kwargs={
                    "seed": seed,
                    "path": path,
                    "batch_size": batch_size,
                    "embedding_dim": embedding_dim,
                    "n_iter": n_iter,
                },
            )
            process.start()
            processes.append(process)

        for process in processes:
            process.join()

        input = []

        for rank in range(world_size):
            path = os.path.join(temp_dir, f"{rank}.pth")
            data_rank = torch.load(
                path,
                weights_only=True,
            )
            input.append(data_rank["input"])

        input = torch.stack(input, dim=0)
        centroids = initialize_centroids(
            input.view(world_size * n_iter * batch_size, embedding_dim),
            num_clusters=world_size,
            seed=seed,
        )
        num_accumulated_assignments = None
        input = input.transpose(1, 0).contiguous()
        input = input.view(n_iter, world_size * batch_size, embedding_dim)

        for batch in input:
            indices, centroids, num_accumulated_assignments = online_kmeans_clustering(
                batch,
                centroids=centroids,
                num_accumulated_assignments=num_accumulated_assignments,
            )

        indices = indices.view(world_size, batch_size)

        for rank, indices_rank in enumerate(indices):
            path = os.path.join(temp_dir, f"{rank}.pth")
            data_rank = torch.load(
                path,
                weights_only=True,
            )

            assert data_rank["indices"].size() == (batch_size,)
            assert torch.equal(data_rank["indices"], indices_rank)

            assert data_rank["centroids"].size() == (world_size, embedding_dim)
            allclose(data_rank["centroids"], centroids)


def run_kmeans_clustering(
    rank: int,
    world_size: int,
    port: int,
    seed: int = 0,
    path: str = None,
    batch_size: int = None,
    embedding_dim: int = None,
) -> None:
    set_ddp_environment(rank, world_size, port)

    if IS_WINDOWS:
        init_method = f"tcp://localhost:{port}"
    else:
        init_method = None

    config = {
        "seed": seed,
        "distributed": {
            "enable": True,
            "backend": "gloo",
            "init_method": init_method,
        },
        "cudnn": {
            "benchmark": None,
            "deterministic": None,
        },
        "amp": {
            "enable": False,
            "accelerator": "cpu",
        },
    }

    config = OmegaConf.create(config)

    dist.init_process_group(
        backend=config.distributed.backend,
        init_method=config.distributed.init_method,
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
        timeout=timedelta(seconds=10),
    )
    torch.manual_seed(config.seed)

    num_clusters = world_size
    n_iter = 10

    g = torch.Generator()
    g.manual_seed(rank)

    input = torch.randn(
        (batch_size, embedding_dim),
        generator=g,
    )
    input = input + rank

    indices, centroids = kmeans_clustering(
        input,
        num_clusters=num_clusters,
        n_iter=n_iter,
        seed=seed,
    )
    data = {
        "input": input,
        "indices": indices,
        "centroids": centroids,
    }

    torch.save(data, path)

    dist.destroy_process_group()


def run_minibatch_kmeans_clustering(
    rank: int,
    world_size: int,
    port: int,
    seed: int = 0,
    path: str = None,
    batch_size: int = None,
    embedding_dim: int = None,
    n_iter: int = None,
) -> None:
    set_ddp_environment(rank, world_size, port)

    if IS_WINDOWS:
        init_method = f"tcp://localhost:{port}"
    else:
        init_method = None

    config = {
        "seed": seed,
        "distributed": {
            "enable": True,
            "backend": "gloo",
            "init_method": init_method,
        },
        "cudnn": {
            "benchmark": None,
            "deterministic": None,
        },
        "amp": {
            "enable": False,
            "accelerator": "cpu",
        },
    }

    config = OmegaConf.create(config)

    dist.init_process_group(
        backend=config.distributed.backend,
        init_method=config.distributed.init_method,
        rank=int(os.environ["RANK"]),
        world_size=int(os.environ["WORLD_SIZE"]),
        timeout=timedelta(seconds=10),
    )
    torch.manual_seed(config.seed)

    num_clusters = world_size

    g = torch.Generator()
    g.manual_seed(rank)

    input = torch.randn(
        (n_iter, batch_size, embedding_dim),
        generator=g,
    )
    input = input + rank
    centroids = initialize_centroids(
        input.view(n_iter * batch_size, embedding_dim),
        num_clusters=num_clusters,
        seed=config.seed,
    )
    num_accumulated_assignments = None

    for batch in input:
        indices, centroids, num_accumulated_assignments = online_kmeans_clustering(
            batch,
            centroids=centroids,
            num_accumulated_assignments=num_accumulated_assignments,
        )

    data = {
        "input": input,
        "indices": indices,
        "centroids": centroids,
        "num_accumulated_assignments": num_accumulated_assignments,
    }

    torch.save(data, path)

    dist.destroy_process_group()

import os
from typing import IO, BinaryIO

import numpy as np
import numpy.typing as npt
import torch


class DataLoader:
    dataset: npt.NDArray
    dataset_length: int
    batch_size: int
    context_lenght: int
    device: str

    def __init__(self, dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> None:
        self.dataset = dataset
        self.dataset_length = len(dataset)
        self.batch_size = batch_size
        self.context_lenght = context_length
        self.device = device

    def next_batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        # randomly generate starting idx
        idx = np.random.randint(0, self.dataset_length - self.context_lenght, size=self.batch_size)
        samples = np.stack([self.dataset[i : i + self.context_lenght + 1] for i in idx])

        inputs = torch.tensor(samples[:, :-1], device=self.device, dtype=torch.long)
        labels = torch.tensor(samples[:, 1:], device=self.device, dtype=torch.long)

        return inputs, labels


def SaveCheckpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | BinaryIO | IO[bytes],
):
    model_state = model.state_dict()
    opt_state = optimizer.state_dict()

    ckpt = {"model_state": model_state, "opt_state": opt_state, "iter": iteration}
    torch.save(ckpt, out)


def LoadCheckpoint(
    src: str | os.PathLike | BinaryIO | IO[bytes], model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> int:
    ckpt = torch.load(src)
    model_state = ckpt["model_state"]
    opt_state = ckpt["opt_state"]
    iteration: int = ckpt["iter"]

    model.load_state_dict(model_state)
    optimizer.load_state_dict(opt_state)

    return iteration

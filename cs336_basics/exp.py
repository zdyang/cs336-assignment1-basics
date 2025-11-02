import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
import torch
from loguru import logger
from torch import Tensor

from .io_utils import DataLoader, LoadCheckpoint, SaveCheckpoint
from .model import TransformerLm
from .nn_utils import AdmaW, CrossEntropy


@dataclass
class ExpConfig:
    train_dataset_path: Path | None = None
    train_dataset_dtype: npt.DTypeLike = np.uint16
    valid_dataset_path: Path | None = None
    valid_dataset_dtype: npt.DTypeLike = np.uint16
    ckpt_path: Path | None = None
    vocab_size: int = 10000
    batch_size: int = 32
    context_length: int = 256
    d_model: int = 512
    d_ff: int = 1344
    rope_theta: int = 10000
    num_layers: int = 4
    num_heads: int = 16
    expected_trained_tokens: int = 0
    device: str = "cuda:0"
    learning_rate: float = 1.0
    adamw_beta1: float = 1.0
    adamw_beta2: float = 1.0
    adamw_lambda: float = 1.0
    log_interval: int = 10
    ckpt_interval: int = 100


class Exp:
    config: ExpConfig
    train_dataset: npt.NDArray
    train_dataloader: DataLoader
    valid_dataset: npt.NDArray
    valid_dataloader: DataLoader
    iteration: int
    expected_iteration: int
    model: TransformerLm

    def __init__(self, config: ExpConfig) -> None:
        self.config = config
        logger.info("building model...")
        self.model = TransformerLm(
            vocab_size=config.vocab_size,
            context_length=config.context_length,
            d_model=config.d_model,
            d_ff=config.d_ff,
            num_layers=config.num_layers,
            num_heads=config.num_heads,
            rope_theta=config.rope_theta,
            device=config.device,
        )
        logger.info("building optimizer...")
        self.optimizer = AdmaW(
            self.model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.adamw_lambda,
            betas=(config.adamw_beta1, config.adamw_beta2),
        )
        logger.info("building dataset...")
        if config.train_dataset_path is not None:
            self.train_dataset = np.memmap(config.train_dataset_path, dtype=config.train_dataset_dtype, mode="r")
            self.train_dataloader = DataLoader(
                self.train_dataset, config.batch_size, config.context_length, device=config.device
            )

        if config.valid_dataset_path is not None:
            self.valid_dataset = np.memmap(config.valid_dataset_path, dtype=config.valid_dataset_dtype, mode="r")
            self.valid_dataloader = DataLoader(
                self.valid_dataset, config.batch_size, config.context_length, device=config.device
            )
        self.iteration = 0
        tokens_per_batch = config.batch_size * config.context_length
        self.expected_iteration = config.expected_trained_tokens // tokens_per_batch
        logger.info(f"expect to run {self.expected_iteration} iterations")
        logger.info("try load ckpt...")
        self._try_load_ckpt()

    def train(self) -> None:
        self.model.train()
        tic = time.time()
        while True:
            if self.iteration == self.expected_iteration:
                self._save_ckpt()
                logger.info("train process finished")
                return

            inputs, targets = self.train_dataloader.next_batch()
            self.optimizer.zero_grad()
            y = self.model(inputs)
            loss = CrossEntropy(y, targets=targets)
            loss.backward()
            self.optimizer.step()

            self.iteration += 1
            if self.iteration % self.config.log_interval == 0:
                toc = time.time()
                self.model.eval()
                self._eval_and_log(loss, (toc - tic) / self.config.log_interval)
                self.model.train()
                tic = time.time()

            if self.iteration % self.config.ckpt_interval == 0:
                self._save_ckpt()

    def _eval_and_log(self, train_loss: Tensor, time_per_iter: float):
        with torch.no_grad():
            val_inputs, val_targets = self.valid_dataloader.next_batch()
            y = self.model(val_inputs)
            loss = CrossEntropy(y, targets=val_targets)
            time_left = time_per_iter * (self.expected_iteration - self.iteration)
            logger.info(
                f"Iter {self.iteration}/{self.expected_iteration}:"
                f"train loss {train_loss:.4f},"
                f"valid loss {loss:.4f},"
                f"speed {time_per_iter:.2f} s/iter,"
                f"ETA {time_left:.2f} s"
            )

    def _try_load_ckpt(self):
        if self.config.ckpt_path is None:
            logger.info("ckpt path is not set, skip")
            return

        link_file: Path = Path(self.config.ckpt_path, "latest.ckpt")
        if not link_file.exists():
            logger.info("lastest ckpt not exists, skip")
            return

        self.iteration = LoadCheckpoint(link_file, self.model, self.optimizer)
        logger.info(f"ckpt loaded, iteration set to {self.iteration}")

    def _save_ckpt(self):
        if self.config.ckpt_path is None:
            logger.info("ckpt path is not set, skip")
            return

        name = f"iter{self.iteration}.ckpt"
        ckpt_file: Path = Path.joinpath(self.config.ckpt_path, name)
        link_file: Path = Path(self.config.ckpt_path, "latest.ckpt")

        SaveCheckpoint(model=self.model, optimizer=self.optimizer, iteration=self.iteration, out=ckpt_file)

        if ckpt_file.exists():
            if link_file.exists() and link_file.is_symlink():
                link_file.unlink()

            link_file.symlink_to(ckpt_file)
            logger.info(f"ckpt saved! lastest ckpt --> {name}")
        else:
            logger.error(f"save ckpt {name} failed")

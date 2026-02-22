from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import torch
from lightning import LightningDataModule
from torch.utils.data import DataLoader, Dataset

from src.data.components.summit_dataset import SummitDataset, parse_fasta


class SummitDataModule(LightningDataModule):
    def __init__(
        self,
        data_dir: str = "data/",
        centered_fasta: str = "boundcentered.fasta",
        randomoffset_fasta: str = "boundrandomoffset.fasta",
        train_ratio: float = 0.9,
        seed: int = 42,
        batch_size: int = 256,
        num_workers: int = 4,
        pin_memory: bool = True,
        train_shift_max: int = 85,
        val_shift_max: int = 85,
        train_rc_prob: float = 0.5,
        val_rc_prob: float = 0.5,
        train_jitter_prob: float = 0.02,
        val_jitter_prob: float = 0.0,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None
        self.data_predict: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    @property
    def num_classes(self) -> int:
        return 141

    def prepare_data(self) -> None:
        centered = Path(self.hparams.data_dir) / self.hparams.centered_fasta
        shifted = Path(self.hparams.data_dir) / self.hparams.randomoffset_fasta
        if not centered.exists():
            raise FileNotFoundError(f"Missing FASTA: {centered}")
        if not shifted.exists():
            raise FileNotFoundError(f"Missing FASTA: {shifted}")

    def setup(self, stage: Optional[str] = None) -> None:
        if self.trainer is not None:
            if self.hparams.batch_size % self.trainer.world_size != 0:
                raise RuntimeError(
                    f"Batch size ({self.hparams.batch_size}) is not divisible by devices ({self.trainer.world_size})."
                )
            self.batch_size_per_device = self.hparams.batch_size // self.trainer.world_size

        centered_path = Path(self.hparams.data_dir) / self.hparams.centered_fasta
        shifted_path = Path(self.hparams.data_dir) / self.hparams.randomoffset_fasta

        if self.data_train is None and self.data_val is None and self.data_test is None:
            centered_records = parse_fasta(centered_path)
            n = len(centered_records)
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(self.hparams.seed)).tolist()
            n_train = int(n * self.hparams.train_ratio)
            train_indices = perm[:n_train]
            val_indices = perm[n_train:]

            self.data_train = SummitDataset(
                records=centered_records,
                indices=train_indices,
                mode="train",
                shift_max=self.hparams.train_shift_max,
                rc_prob=self.hparams.train_rc_prob,
                jitter_prob=self.hparams.train_jitter_prob,
                seed=self.hparams.seed,
                clamp_to_eval_window=True,
            )
            self.data_val = SummitDataset(
                records=centered_records,
                indices=val_indices,
                mode="val",
                shift_max=self.hparams.val_shift_max,
                rc_prob=self.hparams.val_rc_prob,
                jitter_prob=self.hparams.val_jitter_prob,
                seed=self.hparams.seed + 100_000,
                clamp_to_eval_window=True,
            )
            self.data_test = self.data_val

        if self.data_predict is None:
            shifted_records = parse_fasta(shifted_path)
            self.data_predict = SummitDataset(
                records=shifted_records,
                indices=list(range(len(shifted_records))),
                mode="predict",
                shift_max=0,
                rc_prob=0.0,
                jitter_prob=0.0,
                seed=self.hparams.seed,
                clamp_to_eval_window=True,
            )

    def train_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
        )

    def val_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def test_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def predict_dataloader(self) -> DataLoader[Any]:
        return DataLoader(
            dataset=self.data_predict,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
        )

    def state_dict(self) -> Dict[Any, Any]:
        return {}

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        _ = state_dict


if __name__ == "__main__":
    _ = SummitDataModule()

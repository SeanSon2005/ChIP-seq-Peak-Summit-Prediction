from __future__ import annotations

import argparse
import csv
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import lightning as L
from lightning import Trainer

from src.data.summit_datamodule import SummitDataModule
from src.models.summit_module import SummitLitModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate summit predictions.csv from a checkpoint")
    parser.add_argument("--ckpt_path", type=str, required=True, help="Path to trained Lightning checkpoint")
    parser.add_argument("--data_dir", type=str, default="data", help="Directory containing FASTA files")
    parser.add_argument("--centered_fasta", type=str, default="boundcentered.fasta")
    parser.add_argument("--randomoffset_fasta", type=str, default="boundrandomoffset.fasta")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_csv", type=str, default="predictions.csv")
    parser.add_argument("--output_zip", type=str, default="predictions.zip")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip_zip", action="store_true", help="Do not create zip archive")
    return parser.parse_args()


def _flatten_predictions(pred_batches: List[Dict[str, List[int]]]) -> List[Tuple[str, int]]:
    rows: List[Tuple[str, int]] = []
    for batch in pred_batches:
        seq_ids = batch["seq_ids"]
        positions = batch["positions"]
        rows.extend((sid, int(max(31, min(171, pos)))) for sid, pos in zip(seq_ids, positions))
    return rows


def main() -> None:
    args = parse_args()
    L.seed_everything(args.seed, workers=True)

    dm = SummitDataModule(
        data_dir=args.data_dir,
        centered_fasta=args.centered_fasta,
        randomoffset_fasta=args.randomoffset_fasta,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        train_shift_max=85,
        val_shift_max=85,
        train_rc_prob=0.5,
        val_rc_prob=0.5,
        train_jitter_prob=0.0,
        val_jitter_prob=0.0,
    )

    model = SummitLitModule.load_from_checkpoint(args.ckpt_path)
    trainer = Trainer(logger=False, enable_checkpointing=False, accelerator="auto", devices=1)

    pred_batches = trainer.predict(model=model, datamodule=dm)
    rows = _flatten_predictions(pred_batches)

    output_csv = Path(args.output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        for seq_id, pos in rows:
            writer.writerow([seq_id, pos])

    if not args.skip_zip:
        output_zip = Path(args.output_zip)
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(output_csv, arcname="predictions.csv")


if __name__ == "__main__":
    main()

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple, Union

import torch
from torch.utils.data import Dataset

_BASE_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3}
_RC_IDX = torch.tensor([3, 2, 1, 0], dtype=torch.long)


@dataclass
class FastaRecord:
    seq_id: str
    seq: str


def parse_fasta(path: Union[str, Path]) -> List[FastaRecord]:
    records: List[FastaRecord] = []
    seq_id = None
    seq_parts: List[str] = []

    with Path(path).open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    records.append(FastaRecord(seq_id=seq_id, seq="".join(seq_parts).upper()))
                seq_id = line[1:]
                seq_parts = []
            else:
                seq_parts.append(line)

    if seq_id is not None:
        records.append(FastaRecord(seq_id=seq_id, seq="".join(seq_parts).upper()))

    return records


def _seq_to_index_tensor(seq: str) -> torch.Tensor:
    idx = [_BASE_TO_IDX[b] for b in seq]
    return torch.tensor(idx, dtype=torch.long)


def _index_to_one_hot(idx: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.one_hot(idx, num_classes=4).to(torch.float32).transpose(0, 1)


def _reverse_complement_indices(idx: torch.Tensor) -> torch.Tensor:
    return _RC_IDX[idx.flip(0)]


class SummitDataset(Dataset):
    """Dataset for summit localization from 201bp sequences."""

    def __init__(
        self,
        records: Sequence[FastaRecord],
        indices: Sequence[int],
        mode: str,
        shift_max: int = 85,
        rc_prob: float = 0.5,
        jitter_prob: float = 0.0,
        seed: int = 42,
        clamp_to_eval_window: bool = True,
    ) -> None:
        super().__init__()
        if mode not in {"train", "val", "predict"}:
            raise ValueError(f"Unsupported mode: {mode}")

        self.mode = mode
        self.records = [records[i] for i in indices]
        self.shift_max = shift_max
        self.rc_prob = rc_prob
        self.jitter_prob = jitter_prob
        self.seed = seed
        self.clamp_to_eval_window = clamp_to_eval_window

        self.seq_len = 201
        self.label_min_pos = 31
        self.label_max_pos = 171
        self.center_pos = 101

        for r in self.records:
            if len(r.seq) != self.seq_len:
                raise ValueError(f"Expected sequence length 201, got {len(r.seq)} for {r.seq_id}")
            if any(b not in _BASE_TO_IDX for b in r.seq):
                raise ValueError(f"Invalid base found in {r.seq_id}; expected only A/C/G/T")

        counts = torch.zeros(4, dtype=torch.float64)
        for r in self.records:
            counts += torch.bincount(_seq_to_index_tensor(r.seq), minlength=4).to(torch.float64)
        probs = counts / counts.sum()
        self.background_probs = probs.to(torch.float32)

    def __len__(self) -> int:
        return len(self.records)

    def _rng(self, idx: int) -> torch.Generator:
        g = torch.Generator()
        g.manual_seed(self.seed + idx)
        return g

    def _apply_shift(self, seq_idx: torch.Tensor, summit_pos: int, g: torch.Generator) -> Tuple[torch.Tensor, int]:
        if self.shift_max <= 0:
            return seq_idx, summit_pos

        shift = int(torch.randint(-self.shift_max, self.shift_max + 1, (1,), generator=g).item())
        shifted = seq_idx.clone()
        fill_len = abs(shift)
        if fill_len > 0:
            fill = torch.multinomial(self.background_probs, num_samples=fill_len, replacement=True, generator=g)
        else:
            fill = torch.empty(0, dtype=torch.long)

        if shift > 0:
            shifted[shift:] = seq_idx[:-shift]
            shifted[:shift] = fill
        elif shift < 0:
            s = -shift
            shifted[:-s] = seq_idx[s:]
            shifted[-s:] = fill

        new_summit = summit_pos - shift
        return shifted, new_summit

    def _apply_reverse_complement(self, seq_idx: torch.Tensor, summit_pos: int, g: torch.Generator) -> Tuple[torch.Tensor, int]:
        if torch.rand(1, generator=g).item() >= self.rc_prob:
            return seq_idx, summit_pos

        rc = _reverse_complement_indices(seq_idx)
        return rc, (self.seq_len + 1) - summit_pos

    def _apply_jitter(self, seq_idx: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        if self.jitter_prob <= 0.0:
            return seq_idx
        if torch.rand(1, generator=g).item() >= self.jitter_prob:
            return seq_idx

        out = seq_idx.clone()
        pos = int(torch.randint(0, self.seq_len, (1,), generator=g).item())
        current = int(out[pos].item())
        choices = [0, 1, 2, 3]
        choices.remove(current)
        new_base = choices[int(torch.randint(0, 3, (1,), generator=g).item())]
        out[pos] = new_base
        return out

    def _label_to_class(self, summit_pos: int) -> int:
        if self.clamp_to_eval_window:
            summit_pos = max(self.label_min_pos, min(self.label_max_pos, summit_pos))
        return summit_pos - self.label_min_pos

    def __getitem__(self, idx: int):
        r = self.records[idx]
        seq_idx = _seq_to_index_tensor(r.seq)

        if self.mode == "predict":
            return _index_to_one_hot(seq_idx), r.seq_id

        g = self._rng(idx)
        summit_pos = self.center_pos

        seq_idx, summit_pos = self._apply_shift(seq_idx, summit_pos, g)
        seq_idx, summit_pos = self._apply_reverse_complement(seq_idx, summit_pos, g)
        seq_idx = self._apply_jitter(seq_idx, g)

        y = self._label_to_class(summit_pos)
        x = _index_to_one_hot(seq_idx)
        return x, torch.tensor(y, dtype=torch.long)

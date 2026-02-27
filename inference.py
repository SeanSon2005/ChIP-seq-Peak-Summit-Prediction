from __future__ import annotations

from typing import List, Tuple

import torch


COMP_IDX = torch.tensor([3, 2, 1, 0], dtype=torch.long)


def _score_windows(windows: torch.Tensor, log_pwm: torch.Tensor) -> torch.Tensor:
    motif_len = log_pwm.shape[0]
    pos_idx = torch.arange(motif_len, device=windows.device).view(1, 1, motif_len)
    return log_pwm[pos_idx, windows].sum(dim=-1)


def scan_best_hits_torch(
    encoded_seqs: torch.Tensor,
    log_pwm: torch.Tensor,
    both_strands: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if encoded_seqs.ndim != 2:
        raise ValueError("encoded_seqs must be shape [N, seq_len].")
    if log_pwm.ndim != 2 or log_pwm.shape[1] != 4:
        raise ValueError("log_pwm must be shape [L, 4].")

    motif_len = log_pwm.shape[0]
    seq_len = encoded_seqs.shape[1]
    if motif_len > seq_len:
        raise ValueError("motif length must be <= sequence length.")

    windows_fwd = encoded_seqs.unfold(dimension=1, size=motif_len, step=1)
    scores_fwd = _score_windows(windows_fwd, log_pwm)
    best_fwd_score, best_fwd_start = torch.max(scores_fwd, dim=1)

    if not both_strands:
        best_strand = torch.ones_like(best_fwd_start, dtype=torch.long, device=encoded_seqs.device)
        return best_fwd_start, best_strand, best_fwd_score

    comp = COMP_IDX.to(device=encoded_seqs.device)
    windows_rev = comp[windows_fwd.flip(dims=(-1,))]
    scores_rev = _score_windows(windows_rev, log_pwm)
    best_rev_score, best_rev_start = torch.max(scores_rev, dim=1)

    fwd_better = best_fwd_score > best_rev_score
    rev_better = best_rev_score > best_fwd_score
    tie = ~(fwd_better | rev_better)
    fwd_tie_winner = best_fwd_start <= best_rev_start
    choose_fwd = fwd_better | (tie & fwd_tie_winner)

    best_start = torch.where(choose_fwd, best_fwd_start, best_rev_start)
    best_score = torch.where(choose_fwd, best_fwd_score, best_rev_score)
    best_strand = torch.where(
        choose_fwd,
        torch.ones_like(best_start, dtype=torch.long, device=encoded_seqs.device),
        -torch.ones_like(best_start, dtype=torch.long, device=encoded_seqs.device),
    )
    return best_start, best_strand, best_score


def predict_summits_1based(
    best_starts_0b: torch.Tensor,
    motif_len: int,
    clamp_min: int = 31,
    clamp_max: int = 171,
) -> torch.Tensor:
    center_offset = motif_len // 2
    summits = best_starts_0b.to(torch.long) + center_offset + 1
    return summits.clamp(min=clamp_min, max=clamp_max)


def write_predictions(ids: List[str], summits_1b: torch.Tensor, out_path: str) -> None:
    summit_values = summits_1b.to("cpu").tolist()
    if len(ids) != len(summit_values):
        raise ValueError("ids and summits must have the same length.")

    with open(out_path, "w", encoding="utf-8") as handle:
        for seq_id, summit in zip(ids, summit_values):
            handle.write(f"{seq_id},{int(summit)}\n")

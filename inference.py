from typing import List, Tuple
import torch
COMP_IDX = torch.tensor([3, 2, 1, 0], dtype=torch.long)

def _score_windows(windows: torch.Tensor, log_pwm: torch.Tensor) -> torch.Tensor:
    motif_len = log_pwm.shape[0]
    pos_idx = torch.arange(motif_len, device=windows.device).view(1, 1, motif_len)
    return log_pwm[pos_idx, windows].sum(dim=-1)


def _score_bg_windows_first_order(
    windows: torch.Tensor,
    log_pi: torch.Tensor,
    log_trans: torch.Tensor,
) -> torch.Tensor:
    if windows.ndim != 3:
        raise ValueError("windows must be shape [N, W, L].")
    if log_pi.shape != (4,):
        raise ValueError("log_pi must be shape [4].")
    if log_trans.shape != (4, 4):
        raise ValueError("log_trans must be shape [4, 4].")

    scores = log_pi[windows[:, :, 0]]
    motif_len = windows.shape[2]
    if motif_len > 1:
        prev = windows[:, :, :-1]
        nxt = windows[:, :, 1:]
        scores = scores + log_trans[prev, nxt].sum(dim=-1)
    return scores


def build_first_order_markov_bg_torch(
    encoded_seqs: torch.Tensor,
    pseudo_count: float = 0.5,
) -> dict:
    if encoded_seqs.ndim != 2:
        raise ValueError("encoded_seqs must be shape [N, seq_len].")
    if encoded_seqs.shape[1] < 1:
        raise ValueError("encoded_seqs must have non-empty sequences.")
    if pseudo_count <= 0:
        raise ValueError("pseudo_count must be > 0.")

    device = encoded_seqs.device
    starts = encoded_seqs[:, 0].reshape(-1)
    start_counts = torch.bincount(starts, minlength=4).to(dtype=torch.float32, device=device)
    start_counts = start_counts + float(pseudo_count)
    pi = start_counts / start_counts.sum()

    if encoded_seqs.shape[1] == 1:
        trans_counts = torch.full((4, 4), float(pseudo_count), dtype=torch.float32, device=device)
    else:
        prev = encoded_seqs[:, :-1].reshape(-1)
        nxt = encoded_seqs[:, 1:].reshape(-1)
        flat_idx = prev * 4 + nxt
        trans_counts = torch.bincount(flat_idx, minlength=16).to(dtype=torch.float32, device=device).reshape(4, 4)
        trans_counts = trans_counts + float(pseudo_count)

    trans = trans_counts / trans_counts.sum(dim=1, keepdim=True)

    return {
        "pi": pi,
        "trans": trans,
        "log_pi": torch.log(pi),
        "log_trans": torch.log(trans),
    }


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


def scan_best_logodds_hits_torch(
    encoded_seqs: torch.Tensor,
    log_pwm: torch.Tensor,
    bg_model: dict,
    both_strands: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if encoded_seqs.ndim != 2:
        raise ValueError("encoded_seqs must be shape [N, seq_len].")
    if log_pwm.ndim != 2 or log_pwm.shape[1] != 4:
        raise ValueError("log_pwm must be shape [L, 4].")
    if "log_pi" not in bg_model or "log_trans" not in bg_model:
        raise ValueError("bg_model must contain log_pi and log_trans.")

    motif_len = log_pwm.shape[0]
    seq_len = encoded_seqs.shape[1]
    if motif_len > seq_len:
        raise ValueError("motif length must be <= sequence length.")

    log_pi = bg_model["log_pi"].to(encoded_seqs.device)
    log_trans = bg_model["log_trans"].to(encoded_seqs.device)

    windows_fwd = encoded_seqs.unfold(dimension=1, size=motif_len, step=1)
    scores_fwd = _score_windows(windows_fwd, log_pwm) - _score_bg_windows_first_order(windows_fwd, log_pi, log_trans)
    best_fwd_score, best_fwd_start = torch.max(scores_fwd, dim=1)

    if not both_strands:
        best_strand = torch.ones_like(best_fwd_start, dtype=torch.long, device=encoded_seqs.device)
        return best_fwd_start, best_strand, best_fwd_score

    comp = COMP_IDX.to(device=encoded_seqs.device)
    windows_rev = comp[windows_fwd.flip(dims=(-1,))]
    scores_rev = _score_windows(windows_rev, log_pwm) - _score_bg_windows_first_order(windows_rev, log_pi, log_trans)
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


def _parse_seq_index(seq_id: str) -> int:
    if not seq_id.startswith("seq"):
        raise ValueError(f"Expected seq ID prefix 'seq', got: {seq_id}")
    suffix = seq_id[3:]
    if not suffix.isdigit():
        raise ValueError(f"Expected numeric seq suffix, got: {seq_id}")
    return int(suffix)


def rank_top_ids(ids: List[str], scores: torch.Tensor, top_k: int = 6000) -> List[str]:
    if scores.ndim != 1:
        raise ValueError("scores must be a 1D tensor.")
    if len(ids) != scores.shape[0]:
        raise ValueError("ids and scores must have the same length.")
    if top_k < 1:
        raise ValueError("top_k must be >= 1.")

    score_values = scores.to("cpu").tolist()
    ranked = sorted(
        ((seq_id, float(score), _parse_seq_index(seq_id)) for seq_id, score in zip(ids, score_values)),
        key=lambda x: (-x[1], x[2]),
    )
    k = min(top_k, len(ranked))
    return [seq_id for seq_id, _, _ in ranked[:k]]


def write_top_ids(ids: List[str], out_path: str) -> None:
    with open(out_path, "w", encoding="utf-8") as handle:
        for seq_id in ids:
            handle.write(f"{seq_id}\n")

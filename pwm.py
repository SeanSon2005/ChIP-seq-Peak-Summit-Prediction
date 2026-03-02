from dataclasses import dataclass
from typing import List, Tuple
import torch
import torch.nn.functional as F


BASE_ORDER = "ACGT"
BASE_TO_IDX = {base: i for i, base in enumerate(BASE_ORDER)}
COMP_IDX = torch.tensor([3, 2, 1, 0], dtype=torch.long)


@dataclass
class PWMModel:
    pwm: torch.Tensor
    log_pwm: torch.Tensor
    motif_len: int
    best_score: float
    assignments_start: torch.Tensor
    assignments_strand: torch.Tensor


def read_fasta(path: str) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    seq_id: str | None = None
    seq_chunks: List[str] = []

    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if seq_id is not None:
                    records.append((seq_id, "".join(seq_chunks)))
                seq_id = line[1:]
                seq_chunks = []
            else:
                seq_chunks.append(line.upper())

    if seq_id is not None:
        records.append((seq_id, "".join(seq_chunks)))

    return records


def reverse_complement(seq: str) -> str:
    table = str.maketrans("ACGT", "TGCA")
    return seq.translate(table)[::-1]


def encode_records(records: List[Tuple[str, str]], device: torch.device) -> Tuple[List[str], torch.Tensor]:
    if not records:
        raise ValueError("No FASTA records found.")

    ids: List[str] = []
    encoded_rows: List[List[int]] = []
    seq_len: int | None = None

    for seq_id, seq in records:
        if seq_len is None:
            seq_len = len(seq)
        elif len(seq) != seq_len:
            raise ValueError("All sequences must have equal length.")

        try:
            encoded = [BASE_TO_IDX[base] for base in seq]
        except KeyError as exc:
            raise ValueError(f"Invalid nucleotide in sequence {seq_id}: {exc}") from exc

        ids.append(seq_id)
        encoded_rows.append(encoded)

    encoded_tensor = torch.tensor(encoded_rows, dtype=torch.long, device=device)
    return ids, encoded_tensor


def _choose_device(device: torch.device | None) -> torch.device:
    if device is not None:
        return device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _get_generator(device: torch.device, seed: int) -> torch.Generator:
    if device.type == "cuda":
        gen = torch.Generator(device=device)
    else:
        gen = torch.Generator()
    gen.manual_seed(seed)
    return gen


def _is_cuda_fallback_error(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    keys = ("cuda", "cudnn", "deterministic", "not implemented for", "device-side assert")
    return any(k in msg for k in keys)


def _score_windows(windows: torch.Tensor, log_pwm: torch.Tensor) -> torch.Tensor:
    motif_len = log_pwm.shape[0]
    pos_idx = torch.arange(motif_len, device=windows.device).view(1, 1, motif_len)
    return log_pwm[pos_idx, windows].sum(dim=-1)


def _scan_best_hits_from_windows(
    windows_fwd: torch.Tensor,
    log_pwm: torch.Tensor,
    both_strands: bool,
    candidate_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scores_fwd = _score_windows(windows_fwd, log_pwm)
    effective_mask: torch.Tensor | None = None
    if candidate_mask is not None:
        if candidate_mask.shape != scores_fwd.shape:
            raise ValueError("candidate_mask must have shape [N, W].")
        effective_mask = candidate_mask.to(dtype=torch.bool, device=scores_fwd.device)
        any_allowed = effective_mask.any(dim=1, keepdim=True)
        effective_mask = torch.where(any_allowed, effective_mask, torch.ones_like(effective_mask))
        scores_fwd = scores_fwd.masked_fill(~effective_mask, float("-inf"))
    best_fwd_score, best_fwd_start = torch.max(scores_fwd, dim=1)

    if not both_strands:
        best_strand = torch.ones_like(best_fwd_start, dtype=torch.long, device=windows_fwd.device)
        return best_fwd_start, best_strand, best_fwd_score

    comp = COMP_IDX.to(device=windows_fwd.device)
    windows_rev = comp[windows_fwd.flip(dims=(-1,))]
    scores_rev = _score_windows(windows_rev, log_pwm)
    if effective_mask is not None:
        scores_rev = scores_rev.masked_fill(~effective_mask, float("-inf"))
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
        torch.ones_like(best_start, dtype=torch.long, device=windows_fwd.device),
        -torch.ones_like(best_start, dtype=torch.long, device=windows_fwd.device),
    )
    return best_start, best_strand, best_score


def _estimate_pwm_from_assignments(
    windows_fwd: torch.Tensor,
    starts: torch.Tensor,
    strands: torch.Tensor,
    pseudo_count: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    n_seqs, _, motif_len = windows_fwd.shape
    seq_idx = torch.arange(n_seqs, device=windows_fwd.device)
    selected = windows_fwd[seq_idx, starts]

    comp = COMP_IDX.to(device=windows_fwd.device)
    selected_rev = comp[selected.flip(dims=(-1,))]
    rev_mask = strands.eq(-1).unsqueeze(1)
    selected_oriented = torch.where(rev_mask, selected_rev, selected)

    counts = F.one_hot(selected_oriented, num_classes=4).sum(dim=0, dtype=torch.float32)
    counts = counts + float(pseudo_count)
    pwm = counts / counts.sum(dim=1, keepdim=True)
    log_pwm = torch.log(pwm)
    return pwm, log_pwm


def _update_candidate_mask_from_assignments(
    candidate_mask: torch.Tensor,
    starts: torch.Tensor,
    motif_len: int,
    mask_width: int,
    seq_len: int,
) -> torch.Tensor:
    if candidate_mask.ndim != 2:
        raise ValueError("candidate_mask must have shape [N, W].")
    if starts.ndim != 1:
        raise ValueError("starts must have shape [N].")
    if mask_width < 1:
        raise ValueError("mask_width must be >= 1.")
    if motif_len < 1:
        raise ValueError("motif_len must be >= 1.")

    n_seqs, window_count = candidate_mask.shape
    if starts.shape[0] != n_seqs:
        raise ValueError("starts length must match candidate_mask rows.")
    if window_count != seq_len - motif_len + 1:
        raise ValueError("candidate_mask width does not match seq_len and motif_len.")

    starts_long = starts.to(dtype=torch.long, device=candidate_mask.device)
    new_mask = candidate_mask.clone()

    left = mask_width // 2
    right = (mask_width - 1) // 2
    min_starts = (starts_long - left).clamp(min=0, max=window_count - 1)
    max_starts = (starts_long + right).clamp(min=0, max=window_count - 1)

    for row in range(n_seqs):
        lo = int(min_starts[row].item())
        hi = int(max_starts[row].item())
        new_mask[row, lo : hi + 1] = False

    return new_mask


def _train_pwm_on_device(
    encoded_seqs: torch.Tensor,
    motif_len: int,
    pseudo_count: float,
    max_iters: int,
    n_restarts: int,
    both_strands: bool,
    convergence_threshold: float,
    seed: int,
    candidate_mask: torch.Tensor | None = None,
) -> PWMModel:
    if encoded_seqs.ndim != 2:
        raise ValueError("encoded_seqs must be shape [N, seq_len].")
    if motif_len <= 0:
        raise ValueError("motif_len must be > 0.")

    n_seqs, seq_len = encoded_seqs.shape
    if motif_len > seq_len:
        raise ValueError("motif_len must be <= sequence length.")

    window_count = seq_len - motif_len + 1
    windows_fwd = encoded_seqs.unfold(dimension=1, size=motif_len, step=1)
    if candidate_mask is not None:
        if candidate_mask.shape != (n_seqs, window_count):
            raise ValueError("candidate_mask must be shape [N, W].")
        candidate_mask = candidate_mask.to(dtype=torch.bool, device=encoded_seqs.device)

    best_model: PWMModel | None = None

    for restart_idx in range(n_restarts):
        gen = _get_generator(encoded_seqs.device, seed + restart_idx)
        starts = torch.randint(0, window_count, (n_seqs,), generator=gen, device=encoded_seqs.device)
        if both_strands:
            strand_bits = torch.randint(0, 2, (n_seqs,), generator=gen, device=encoded_seqs.device)
            strands = torch.where(
                strand_bits.eq(0),
                torch.ones(n_seqs, dtype=torch.long, device=encoded_seqs.device),
                -torch.ones(n_seqs, dtype=torch.long, device=encoded_seqs.device),
            )
        else:
            strands = torch.ones(n_seqs, dtype=torch.long, device=encoded_seqs.device)

        prev_score: float | None = None

        for _ in range(max_iters):
            _, log_pwm = _estimate_pwm_from_assignments(windows_fwd, starts, strands, pseudo_count)
            next_starts, next_strands, next_scores = _scan_best_hits_from_windows(
                windows_fwd,
                log_pwm,
                both_strands,
                candidate_mask=candidate_mask,
            )
            next_score = float(next_scores.sum().item())

            assignments_unchanged = torch.equal(next_starts, starts) and torch.equal(next_strands, strands)
            delta_small = prev_score is not None and abs(next_score - prev_score) < convergence_threshold

            starts = next_starts
            strands = next_strands
            prev_score = next_score

            if assignments_unchanged or delta_small:
                break

        pwm, log_pwm = _estimate_pwm_from_assignments(windows_fwd, starts, strands, pseudo_count)
        _, _, final_scores = _scan_best_hits_from_windows(
            windows_fwd,
            log_pwm,
            both_strands,
            candidate_mask=candidate_mask,
        )
        final_score = float(final_scores.sum().item())

        model = PWMModel(
            pwm=pwm,
            log_pwm=log_pwm,
            motif_len=motif_len,
            best_score=final_score,
            assignments_start=starts,
            assignments_strand=strands,
        )

        if best_model is None or model.best_score > best_model.best_score:
            best_model = model

    assert best_model is not None
    return best_model


def train_pwm_torch(
    encoded_seqs: torch.Tensor,
    motif_len: int,
    pseudo_count: float,
    max_iters: int,
    n_restarts: int,
    both_strands: bool,
    convergence_threshold: float,
    seed: int = 0,
    device: torch.device | None = None,
    candidate_mask: torch.Tensor | None = None,
) -> dict:
    run_device = _choose_device(device)
    _set_determinism(seed)
    encoded = encoded_seqs.to(run_device)
    candidate_mask_run = None if candidate_mask is None else candidate_mask.to(dtype=torch.bool, device=run_device)

    try:
        model = _train_pwm_on_device(
            encoded_seqs=encoded,
            motif_len=motif_len,
            pseudo_count=pseudo_count,
            max_iters=max_iters,
            n_restarts=n_restarts,
            both_strands=both_strands,
            convergence_threshold=convergence_threshold,
            seed=seed,
            candidate_mask=candidate_mask_run,
        )
    except RuntimeError as exc:
        if run_device.type == "cuda" and _is_cuda_fallback_error(exc):
            model = _train_pwm_on_device(
                encoded_seqs=encoded_seqs.to("cpu"),
                motif_len=motif_len,
                pseudo_count=pseudo_count,
                max_iters=max_iters,
                n_restarts=n_restarts,
                both_strands=both_strands,
                convergence_threshold=convergence_threshold,
                seed=seed,
                candidate_mask=None if candidate_mask is None else candidate_mask.to(dtype=torch.bool, device="cpu"),
            )
        else:
            raise

    return {
        "pwm": model.pwm,
        "log_pwm": model.log_pwm,
        "motif_len": model.motif_len,
        "best_score": model.best_score,
        "assignments_start": model.assignments_start,
        "assignments_strand": model.assignments_strand,
    }


def train_multiple_pwms_torch(
    encoded_seqs: torch.Tensor,
    motif_len: int,
    pseudo_count: float,
    max_iters: int,
    n_restarts: int,
    both_strands: bool,
    convergence_threshold: float,
    n_pwms: int,
    mask_width: int,
    seed: int = 0,
    device: torch.device | None = None,
) -> dict:
    if n_pwms < 1:
        raise ValueError("n_pwms must be >= 1.")
    if mask_width < 1:
        raise ValueError("mask_width must be >= 1.")
    if encoded_seqs.ndim != 2:
        raise ValueError("encoded_seqs must be shape [N, seq_len].")

    run_device = _choose_device(device)
    encoded = encoded_seqs.to(run_device)
    n_seqs, seq_len = encoded.shape
    if motif_len > seq_len:
        raise ValueError("motif_len must be <= sequence length.")
    window_count = seq_len - motif_len + 1

    candidate_mask = torch.ones((n_seqs, window_count), dtype=torch.bool, device=run_device)
    models: List[dict] = []

    for motif_idx in range(n_pwms):
        motif_seed = seed + motif_idx * 1000
        model = train_pwm_torch(
            encoded_seqs=encoded,
            motif_len=motif_len,
            pseudo_count=pseudo_count,
            max_iters=max_iters,
            n_restarts=n_restarts,
            both_strands=both_strands,
            convergence_threshold=convergence_threshold,
            seed=motif_seed,
            device=run_device,
            candidate_mask=candidate_mask,
        )
        model_device = model["log_pwm"].device
        if candidate_mask.device != model_device:
            candidate_mask = candidate_mask.to(model_device)
        candidate_mask = _update_candidate_mask_from_assignments(
            candidate_mask=candidate_mask,
            starts=model["assignments_start"].to(candidate_mask.device),
            motif_len=motif_len,
            mask_width=mask_width,
            seq_len=seq_len,
        )
        models.append(model)

    return {
        "models": models,
        "candidate_mask_final": candidate_mask,
    }

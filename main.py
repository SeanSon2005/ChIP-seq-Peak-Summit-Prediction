import sys
from pathlib import Path
import torch
import yaml


from inference import (
    build_first_order_markov_bg_torch,
    rank_top_ids,
    scan_best_logodds_hits_torch,
    write_top_ids,
)
from pwm import encode_records, read_fasta, train_pwm_torch


BOUND_FASTA = "data_2/bound.fasta"
NOTBOUND_FASTA = "data_2/notbound.fasta"
TEST_FASTA = "data_2/test.fasta"
CONFIG_PATH = "config.yaml"
OUTPUT_PATH = "predictions.txt"


def _set_determinism(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _load_config(path: str) -> dict:
    if yaml is not None:
        with open(path, "r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        pwm_cfg = raw.get("pwm", {})
    else:
        pwm_cfg = _parse_simple_yaml_pwm(path)

    cfg = {
        "motif_len": int(pwm_cfg.get("motif_len", 12)),
        "pseudo_count": float(pwm_cfg.get("pseudo_count", 0.5)),
        "max_iters": int(pwm_cfg.get("max_iters", 30)),
        "n_restarts": int(pwm_cfg.get("n_restarts", 10)),
        "both_strands": _to_bool(pwm_cfg.get("both_strands", True)),
        "convergence_threshold": float(pwm_cfg.get("convergence_threshold", 1e-5)),
        "background_pseudo_count": float(pwm_cfg.get("background_pseudo_count", 0.5)),
        "top_k": int(pwm_cfg.get("top_k", 6000)),
        "seed": int(pwm_cfg.get("seed", 0)),
    }
    if cfg["motif_len"] < 1:
        raise ValueError("motif_len must be >= 1.")
    if cfg["pseudo_count"] <= 0:
        raise ValueError("pseudo_count must be > 0.")
    if cfg["max_iters"] < 1:
        raise ValueError("max_iters must be >= 1.")
    if cfg["n_restarts"] < 1:
        raise ValueError("n_restarts must be >= 1.")
    if cfg["background_pseudo_count"] <= 0:
        raise ValueError("background_pseudo_count must be > 0.")
    if cfg["top_k"] < 1:
        raise ValueError("top_k must be >= 1.")
    return cfg


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "y"}:
            return True
        if lowered in {"false", "0", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse boolean value: {value!r}")


def _parse_simple_yaml_pwm(path: str) -> dict:
    cfg: dict[str, object] = {}
    in_pwm = False
    with open(path, "r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if not line.startswith(" ") and stripped.endswith(":"):
                in_pwm = stripped[:-1] == "pwm"
                continue
            if not in_pwm:
                continue
            if ":" not in stripped:
                continue
            key, value = [p.strip() for p in stripped.split(":", 1)]
            cfg[key] = _parse_scalar(value)
    return cfg


def _parse_scalar(value: str) -> object:
    lower = value.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    try:
        if any(c in value for c in (".", "e", "E")):
            return float(value)
        return int(value)
    except ValueError:
        return value


def _pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_cuda_fallback_error(exc: RuntimeError) -> bool:
    msg = str(exc).lower()
    keys = ("cuda", "cudnn", "deterministic", "not implemented for", "device-side assert")
    return any(k in msg for k in keys)


def _assert_expected_lengths(records: list[tuple[str, str]], expected_len: int = 201) -> None:
    bad = [seq_id for seq_id, seq in records if len(seq) != expected_len]
    if bad:
        raise ValueError(f"Expected all sequences length {expected_len}, found mismatch for {bad[0]}")


def _assert_id_prefix(records: list[tuple[str, str]], expected_prefix: str) -> None:
    bad = [seq_id for seq_id, _ in records if not seq_id.startswith(expected_prefix)]
    if bad:
        raise ValueError(f"Expected IDs to start with '{expected_prefix}', found {bad[0]}")


def _assert_bg_sanity(bg_model: dict) -> None:
    pi = bg_model["pi"]
    trans = bg_model["trans"]
    if not torch.isclose(pi.sum(), torch.tensor(1.0, device=pi.device, dtype=pi.dtype), atol=1e-6):
        raise ValueError("Background start probabilities do not sum to 1.")
    row_sums = trans.sum(dim=1)
    ones = torch.ones_like(row_sums)
    if not torch.allclose(row_sums, ones, atol=1e-6):
        raise ValueError("Background transition rows do not sum to 1.")
    if not torch.isfinite(bg_model["log_pi"]).all():
        raise ValueError("Background log_pi contains non-finite values.")
    if not torch.isfinite(bg_model["log_trans"]).all():
        raise ValueError("Background log_trans contains non-finite values.")


def _assert_ranked_ids(ranked_ids: list[str], expected_count: int) -> None:
    if len(ranked_ids) != expected_count:
        raise ValueError(f"Expected {expected_count} predictions, got {len(ranked_ids)}.")
    unique_count = len(set(ranked_ids))
    if unique_count != len(ranked_ids):
        raise ValueError("Output predictions contain duplicate sequence IDs.")


def main() -> None:
    try:
        _ = torch.__version__
    except Exception as exc:
        raise RuntimeError("PyTorch is required. Install torch in .venv before running.") from exc

    cfg = _load_config(CONFIG_PATH)
    seed = cfg["seed"]
    _set_determinism(seed)

    run_device = _pick_device()

    bound_records = read_fasta(BOUND_FASTA)
    notbound_records = read_fasta(NOTBOUND_FASTA)
    test_records = read_fasta(TEST_FASTA)
    _assert_expected_lengths(bound_records, expected_len=201)
    _assert_expected_lengths(notbound_records, expected_len=201)
    _assert_expected_lengths(test_records, expected_len=201)
    _assert_id_prefix(bound_records, "bound")
    _assert_id_prefix(notbound_records, "notbound")
    _assert_id_prefix(test_records, "seq")

    _, bound_encoded = encode_records(bound_records, run_device)
    _, notbound_encoded = encode_records(notbound_records, run_device)
    test_ids, test_encoded = encode_records(test_records, run_device)

    model = train_pwm_torch(
        encoded_seqs=bound_encoded,
        motif_len=cfg["motif_len"],
        pseudo_count=cfg["pseudo_count"],
        max_iters=cfg["max_iters"],
        n_restarts=cfg["n_restarts"],
        both_strands=cfg["both_strands"],
        convergence_threshold=cfg["convergence_threshold"],
        seed=seed,
        device=run_device,
    )

    inference_device = model["log_pwm"].device
    test_encoded = test_encoded.to(inference_device)
    notbound_encoded = notbound_encoded.to(inference_device)
    bg_model = build_first_order_markov_bg_torch(
        encoded_seqs=notbound_encoded,
        pseudo_count=cfg["background_pseudo_count"],
    )
    _assert_bg_sanity(bg_model)

    try:
        _, _, best_scores = scan_best_logodds_hits_torch(
            encoded_seqs=test_encoded,
            log_pwm=model["log_pwm"],
            bg_model=bg_model,
            both_strands=cfg["both_strands"],
        )
    except RuntimeError as exc:
        if inference_device.type != "cuda" or not _is_cuda_fallback_error(exc):
            raise
        log_pwm_cpu = model["log_pwm"].to("cpu")
        bg_model_cpu = build_first_order_markov_bg_torch(
            encoded_seqs=notbound_encoded.to("cpu"),
            pseudo_count=cfg["background_pseudo_count"],
        )
        _assert_bg_sanity(bg_model_cpu)
        _, _, best_scores = scan_best_logodds_hits_torch(
            encoded_seqs=test_encoded.to("cpu"),
            log_pwm=log_pwm_cpu,
            bg_model=bg_model_cpu,
            both_strands=cfg["both_strands"],
        )

    top_ids = rank_top_ids(
        ids=test_ids,
        scores=best_scores,
        top_k=cfg["top_k"],
    )
    _assert_ranked_ids(top_ids, expected_count=min(cfg["top_k"], len(test_ids)))
    write_top_ids(top_ids, OUTPUT_PATH)

    output = Path(OUTPUT_PATH)
    if not output.exists():
        raise RuntimeError(f"Expected output file was not created: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

from __future__ import annotations

import sys
from pathlib import Path

import torch
try:
    import yaml
except ModuleNotFoundError:
    yaml = None

from inference import predict_summits_1based, scan_best_hits_torch, write_predictions
from pwm import encode_records, read_fasta, train_pwm_torch


TRAIN_FASTA = "data/boundcentered.fasta"
TEST_FASTA = "data/boundrandomoffset.fasta"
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
    return {
        "motif_len": int(pwm_cfg.get("motif_len", 12)),
        "pseudo_count": float(pwm_cfg.get("pseudo_count", 0.5)),
        "max_iters": int(pwm_cfg.get("max_iters", 30)),
        "n_restarts": int(pwm_cfg.get("n_restarts", 10)),
        "both_strands": bool(pwm_cfg.get("both_strands", True)),
        "convergence_threshold": float(pwm_cfg.get("convergence_threshold", 1e-5)),
        "seed": int(pwm_cfg.get("seed", 0)),
    }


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


def main() -> None:
    try:
        _ = torch.__version__
    except Exception as exc:
        raise RuntimeError("PyTorch is required. Install torch in .venv before running.") from exc

    cfg = _load_config(CONFIG_PATH)
    seed = cfg["seed"]
    _set_determinism(seed)

    run_device = _pick_device()

    train_records = read_fasta(TRAIN_FASTA)
    test_records = read_fasta(TEST_FASTA)
    _assert_expected_lengths(train_records, expected_len=201)
    _assert_expected_lengths(test_records, expected_len=201)

    _, train_encoded = encode_records(train_records, run_device)
    test_ids, test_encoded = encode_records(test_records, run_device)

    model = train_pwm_torch(
        encoded_seqs=train_encoded,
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
    try:
        best_starts, _, _ = scan_best_hits_torch(
            encoded_seqs=test_encoded,
            log_pwm=model["log_pwm"],
            both_strands=cfg["both_strands"],
        )
    except RuntimeError as exc:
        if inference_device.type != "cuda" or not _is_cuda_fallback_error(exc):
            raise
        best_starts, _, _ = scan_best_hits_torch(
            encoded_seqs=test_encoded.to("cpu"),
            log_pwm=model["log_pwm"].to("cpu"),
            both_strands=cfg["both_strands"],
        )

    summits_1b = predict_summits_1based(
        best_starts_0b=best_starts,
        motif_len=cfg["motif_len"],
        clamp_min=31,
        clamp_max=171,
    )
    write_predictions(test_ids, summits_1b, OUTPUT_PATH)

    output = Path(OUTPUT_PATH)
    if not output.exists():
        raise RuntimeError(f"Expected output file was not created: {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise

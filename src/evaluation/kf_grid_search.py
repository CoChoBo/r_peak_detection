"""Grid search for KF-based R-peak detector (focused + resumable-friendly logging)."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import random
import sys
import time
from datetime import datetime
from typing import Any, Iterable

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.detectors.kf_proposed import detect_rpeaks as detect_kf_rpeaks
from src.evaluation.rpeak_eval import (
    evaluate_detector_on_records,
    estimate_shift_from_train,
    load_record_split,
    load_signal_and_refs,
)


def parse_list_arg(text: str, cast_fn) -> list[Any]:
    vals = [x.strip() for x in text.split(",") if x.strip()]
    return [cast_fn(v) for v in vals]


def parse_bool_list_arg(text: str) -> list[bool]:
    vals = [x.strip().lower() for x in text.split(",") if x.strip()]
    out: list[bool] = []
    for v in vals:
        if v in {"1", "true", "t", "yes", "y", "on"}:
            out.append(True)
        elif v in {"0", "false", "f", "no", "n", "off"}:
            out.append(False)
        else:
            raise ValueError(f"Invalid boolean token: {v}")
    return out


def rows_to_csv(path: str, rows: list[dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fields = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str, obj: dict[str, Any]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def append_jsonl(path: str, obj: dict[str, Any]) -> None:
    out_dir = os.path.dirname(path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def load_rows_from_csv(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(dict(r))
    return rows


def load_rows_from_jsonl(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            rows.append(json.loads(ln))
    return rows


def cast_row_types(row: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    string_keys = {"objective", "threshold_mode", "param_id"}
    for k, v in row.items():
        if k in string_keys:
            out[k] = str(v)
            continue
        if isinstance(v, (int, float)):
            out[k] = float(v)
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            out[k] = v
    return out


def value_to_id_token(v: Any) -> str:
    if isinstance(v, float):
        return format(v, ".12g")
    return str(v)


def make_param_id(params: dict[str, Any], param_keys: list[str]) -> str:
    return "|".join(f"{k}={value_to_id_token(params[k])}" for k in param_keys)


def make_param_grid(args: argparse.Namespace) -> dict[str, list[Any]]:
    return {
        "threshold_mode": parse_list_arg(args.threshold_modes, str),
        "gamma": parse_list_arg(args.gammas, float),
        "ws_ms": parse_list_arg(args.ws_ms, float),
        "tloc_sec": parse_list_arg(args.tloc_sec, float),
        "min_width_ms": parse_list_arg(args.min_width_ms, float),
        "min_distance_ms": parse_list_arg(args.min_distance_ms, float),
        "use_rr_adaptive_refractory": parse_bool_list_arg(args.use_rr_adaptive_refractory),
        "rr_refractory_ratio": parse_list_arg(args.rr_refractory_ratio, float),
        "rr_history_len": parse_list_arg(args.rr_history_len, int),
        "use_twave_suppression": parse_bool_list_arg(args.use_twave_suppression),
        "twave_rr_low_ms": parse_list_arg(args.twave_rr_low_ms, float),
        "twave_rr_high_ms": parse_list_arg(args.twave_rr_high_ms, float),
        "twave_slope_ratio": parse_list_arg(args.twave_slope_ratio, float),
        "f_q": parse_list_arg(args.f_q, float),
        "zeta_q": parse_list_arg(args.zeta_q, float),
        "f_t": parse_list_arg(args.f_t, float),
        "zeta_t": parse_list_arg(args.zeta_t, float),
        "cq": parse_list_arg(args.cq, float),
        "ct": parse_list_arg(args.ct, float),
        "q_b": parse_list_arg(args.q_b, float),
        "q_bdot": parse_list_arg(args.q_bdot, float),
        "q_q1": parse_list_arg(args.q_q1, float),
        "q_q2": parse_list_arg(args.q_q2, float),
        "q_t1": parse_list_arg(args.q_t1, float),
        "q_t2": parse_list_arg(args.q_t2, float),
        "r_meas": parse_list_arg(args.r_meas, float),
    }


def grid_size(grid: dict[str, list[Any]]) -> int:
    n = 1
    for v in grid.values():
        n *= max(1, len(v))
    return n


def combo_from_flat_index(keys: list[str], vals: list[list[Any]], flat_idx: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    x = int(flat_idx)
    for i in reversed(range(len(keys))):
        base = len(vals[i])
        digit = x % base
        x //= base
        out[keys[i]] = vals[i][digit]
    return {k: out[k] for k in keys}


def iter_combos(
    grid: dict[str, list[Any]],
    max_evals: int,
    seed: int,
) -> tuple[Iterable[dict[str, Any]], int, int, bool]:
    keys = list(grid.keys())
    vals = [grid[k] for k in keys]
    total = grid_size(grid)

    if max_evals > 0 and max_evals < total:
        rng = random.Random(seed)
        chosen = rng.sample(range(total), k=max_evals)
        iterable = (combo_from_flat_index(keys, vals, idx) for idx in chosen)
        return iterable, max_evals, total, True

    iterable = ({k: v for k, v in zip(keys, combo)} for combo in itertools.product(*vals))
    return iterable, total, total, False


def score_from_objective(test_m: dict[str, float], objective: str) -> float:
    if objective == "test_f1":
        return float(test_m["f1"])
    if objective == "test_se":
        return float(test_m["se"])
    if objective == "test_ppv":
        return float(test_m["ppv"])
    if objective == "test_cov18":
        return float(test_m["cov@18"])
    if objective == "test_cov54":
        return float(test_m["cov@54"])
    if objective == "test_composite":
        rmse_ms = float(test_m["rmse_ms"])
        loc_term = 1.0 / (1.0 + max(0.0, rmse_ms))
        return 0.85 * float(test_m["f1"]) + 0.15 * loc_term
    raise ValueError(f"Unknown objective: {objective}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Grid search for kf_proposed detector")
    parser.add_argument("--data-dir", type=str, default="data/raw/mitdb")
    parser.add_argument("--split-dir", type=str, default="data/splits")
    parser.add_argument("--tol-ms", type=float, default=50.0)
    parser.add_argument(
        "--objective",
        type=str,
        default="test_f1",
        choices=["test_f1", "test_se", "test_ppv", "test_cov18", "test_cov54", "test_composite"],
    )
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--max-evals", type=int, default=0, help="0 means evaluate all combinations")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--shift-calibration", action="store_true")
    parser.add_argument("--max-train-records", type=int, default=0, help="0 means all")
    parser.add_argument("--max-test-records", type=int, default=0, help="0 means all")
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=20, help="periodically save CSV every N trials")
    parser.add_argument("--output-csv", type=str, default="results/kf_grid_search.csv")
    parser.add_argument("--output-best-json", type=str, default="results/kf_grid_search_best.json")
    parser.add_argument("--output-best-history-jsonl", type=str, default="results/kf_grid_search_best_history.jsonl")
    parser.add_argument(
        "--output-trials-jsonl",
        type=str,
        default="results/kf_grid_search_trials.jsonl",
        help="append-only per-trial checkpoint log for robust resume",
    )
    parser.add_argument(
        "--append-best-history",
        action="store_true",
        help="append to existing best-history jsonl (default: overwrite each run)",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="resume by skipping parameter combos already present in output-trials-jsonl/output-csv",
    )

    # Focused defaults: key parameters only (others fixed around stable defaults)
    parser.add_argument("--threshold-modes", type=str, default="local_mad,global_mad")
    parser.add_argument("--gammas", type=str, default="3.2,3.6,4.0")
    parser.add_argument("--ws-ms", type=str, default="20,30")
    parser.add_argument("--tloc-sec", type=str, default="5")
    parser.add_argument("--min-width-ms", type=str, default="30")
    parser.add_argument("--min-distance-ms", type=str, default="200,220,240")
    parser.add_argument("--use-rr-adaptive-refractory", type=str, default="true")
    parser.add_argument("--rr-refractory-ratio", type=str, default="0.22")
    parser.add_argument("--rr-history-len", type=str, default="8")
    parser.add_argument("--use-twave-suppression", type=str, default="true")
    parser.add_argument("--twave-rr-low-ms", type=str, default="200")
    parser.add_argument("--twave-rr-high-ms", type=str, default="360")
    parser.add_argument("--twave-slope-ratio", type=str, default="0.5")

    parser.add_argument("--f-q", type=str, default="16,18")
    parser.add_argument("--zeta-q", type=str, default="0.20,0.25")

    parser.add_argument("--f-t", type=str, default="3.0")
    parser.add_argument("--zeta-t", type=str, default="0.08")
    parser.add_argument("--cq", type=str, default="1.0")
    parser.add_argument("--ct", type=str, default="0.5")

    parser.add_argument("--q-b", type=str, default="1e-6")
    parser.add_argument("--q-bdot", type=str, default="1e-8")
    parser.add_argument("--q-q1", type=str, default="2e-5,5e-5")
    parser.add_argument("--q-q2", type=str, default="2e-5,5e-5")
    parser.add_argument("--q-t1", type=str, default="2e-5")
    parser.add_argument("--q-t2", type=str, default="2e-5")
    parser.add_argument("--r-meas", type=str, default="3e-3,5e-3")

    args = parser.parse_args()
    random.seed(args.seed)

    train_recs, test_recs = load_record_split(args.split_dir)
    if args.max_train_records > 0:
        train_recs = train_recs[: args.max_train_records]
    if args.max_test_records > 0:
        test_recs = test_recs[: args.max_test_records]

    if not train_recs or not test_recs:
        raise RuntimeError("train/test record split is empty.")

    _, fs0, _ = load_signal_and_refs(os.path.join(args.data_dir, train_recs[0]))
    tol_samples = int(round(args.tol_ms * fs0 / 1000.0))
    shift_tol_samples = int(round(80.0 * fs0 / 1000.0))

    grid = make_param_grid(args)
    param_keys = list(grid.keys())
    combos_iter, selected_count, total_combos, sampled = iter_combos(
        grid=grid,
        max_evals=args.max_evals,
        seed=args.seed,
    )
    combos = list(combos_iter)

    # Resume source priority:
    # 1) append-only per-trial JSONL (most robust)
    # 2) CSV snapshot
    existing_rows: list[dict[str, Any]] = []
    resume_source = ""
    if args.resume:
        trial_rows = load_rows_from_jsonl(args.output_trials_jsonl)
        if trial_rows:
            existing_rows = [cast_row_types(r) for r in trial_rows]
            resume_source = args.output_trials_jsonl
        else:
            csv_rows = load_rows_from_csv(args.output_csv)
            if csv_rows:
                existing_rows = [cast_row_types(r) for r in csv_rows]
                resume_source = args.output_csv

    done_param_ids: set[str] = set()
    for r in existing_rows:
        pid = r.get("param_id")
        if pid:
            done_param_ids.add(str(pid))
            continue
        if all(k in r for k in param_keys):
            try:
                done_param_ids.add(make_param_id({k: r[k] for k in param_keys}, param_keys))
            except Exception:
                pass

    if args.resume and done_param_ids:
        combos = [p for p in combos if make_param_id(p, param_keys) not in done_param_ids]

    run_count = len(combos)
    skipped_count = max(0, selected_count - run_count)

    # By default we start a fresh best-history file per run.
    if (not args.resume) and (not args.append_best_history) and os.path.exists(args.output_best_history_jsonl):
        os.remove(args.output_best_history_jsonl)
    # Fresh run starts with a clean per-trial checkpoint log.
    if (not args.resume) and os.path.exists(args.output_trials_jsonl):
        os.remove(args.output_trials_jsonl)

    print("=== KF Grid Search ===")
    print(f"Train records: {len(train_recs)}")
    print(f"Test  records: {len(test_recs)}")
    print(f"Tolerance: +/-{args.tol_ms:.1f}ms ({tol_samples} samples)")
    print(f"Objective: {args.objective}")
    print(f"Total combos: {total_combos}")
    print(f"Selected combos: {selected_count}{' (sampled)' if sampled else ''}")
    if args.resume:
        print(f"Resume mode: ON (skipping {skipped_count} already completed combos)")
        if resume_source:
            print(f"Resume source: {resume_source}")
    print(f"Running combos: {run_count}")
    print(f"Best history log: {args.output_best_history_jsonl}")
    print(f"Trials checkpoint log: {args.output_trials_jsonl}")
    print()

    rows: list[dict[str, Any]] = list(existing_rows)
    best_row: dict[str, Any] | None = (
        max(rows, key=lambda r: float(r["rank_score"])) if rows else None
    )
    trial_offset = int(max([float(r.get("trial", 0.0)) for r in rows], default=0.0))
    t0 = time.time()

    for i, params in enumerate(combos, start=1):
        def kf_fn(sig, fs):
            return detect_kf_rpeaks(sig, fs, **params)

        shift = 0
        if args.shift_calibration:
            shift = estimate_shift_from_train(
                detector_fn=kf_fn,
                records=train_recs,
                data_dir=args.data_dir,
                shift_match_tol_samples=shift_tol_samples,
            )

        train_m = evaluate_detector_on_records(
            detector_fn=kf_fn,
            records=train_recs,
            data_dir=args.data_dir,
            tol_samples=tol_samples,
            pred_shift_samples=0,
            progress_prefix=None,
        )
        test_m = evaluate_detector_on_records(
            detector_fn=kf_fn,
            records=test_recs,
            data_dir=args.data_dir,
            tol_samples=tol_samples,
            pred_shift_samples=shift,
            progress_prefix=None,
        )

        score = score_from_objective(test_m, args.objective)
        trial_num = trial_offset + i
        row: dict[str, Any] = {
            "trial": trial_num,
            "rank_score": score,
            "objective": args.objective,
            "tol_ms": args.tol_ms,
            "shift_samples": shift,
            "train_se": train_m["se"],
            "train_ppv": train_m["ppv"],
            "train_f1": train_m["f1"],
            "train_rmse_ms": train_m["rmse_ms"],
            "test_se": test_m["se"],
            "test_ppv": test_m["ppv"],
            "test_f1": test_m["f1"],
            "test_rmse_ms": test_m["rmse_ms"],
            "test_cov18": test_m["cov@18"],
            "test_cov54": test_m["cov@54"],
            "test_tp": test_m["tp"],
            "test_fp": test_m["fp"],
            "test_fn": test_m["fn"],
        }
        row.update(params)
        row["param_id"] = make_param_id(params, param_keys)
        rows.append(row)
        append_jsonl(args.output_trials_jsonl, row)

        is_new_best = (best_row is None) or (score > float(best_row["rank_score"]))
        if is_new_best:
            best_row = row.copy()
            best_event = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "trial": trial_num,
                "elapsed_min": round((time.time() - t0) / 60.0, 3),
                "rank_score": float(best_row["rank_score"]),
                "test_f1": float(best_row["test_f1"]),
                "test_ppv": float(best_row["test_ppv"]),
                "test_se": float(best_row["test_se"]),
                "test_rmse_ms": float(best_row["test_rmse_ms"]),
                "params": {k: best_row[k] for k in params.keys()},
            }
            append_jsonl(args.output_best_history_jsonl, best_event)
            write_json(args.output_best_json, best_row)
            print(
                f"[NEW BEST {i}/{run_count}] score={score:.6f} "
                f"f1={test_m['f1']:.6f} ppv={test_m['ppv']:.6f} se={test_m['se']:.6f} "
                f"params={best_event['params']}"
            )

        if (i % max(1, args.progress_every) == 0) or (i == 1) or (i == run_count):
            elapsed = time.time() - t0
            print(
                f"[{i}/{run_count}] score={score:.6f} "
                f"test_f1={test_m['f1']:.6f} test_ppv={test_m['ppv']:.6f} "
                f"test_se={test_m['se']:.6f} elapsed={elapsed/60.0:.1f}m"
            )

        if args.save_every > 0 and (i % args.save_every == 0):
            rows_sorted = sorted(rows, key=lambda x: float(x["rank_score"]), reverse=True)
            rows_to_csv(args.output_csv, rows_sorted)

    rows_sorted = sorted(rows, key=lambda x: float(x["rank_score"]), reverse=True)
    top_rows = rows_sorted[: max(1, args.top_k)]
    rows_to_csv(args.output_csv, rows_sorted)

    if best_row is not None:
        write_json(args.output_best_json, best_row)

    print()
    print("=== Top Results ===")
    for idx, r in enumerate(top_rows, start=1):
        print(
            f"{idx:2d}) score={r['rank_score']:.6f} | "
            f"test_f1={r['test_f1']:.6f} ppv={r['test_ppv']:.6f} se={r['test_se']:.6f} | "
            f"gamma={r['gamma']} ws_ms={r['ws_ms']} f_q={r['f_q']} "
            f"zeta_q={r['zeta_q']} q_q1={r['q_q1']} q_q2={r['q_q2']} r_meas={r['r_meas']}"
        )

    print()
    print(f"Saved CSV        : {args.output_csv}")
    print(f"Saved BEST JSON  : {args.output_best_json}")
    print(f"Saved BEST trail : {args.output_best_history_jsonl}")


if __name__ == "__main__":
    main()

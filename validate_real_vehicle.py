"""命令行真实车辆验证：人工光栅ID → 拼接 → GPS → 卡口车牌。"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

from src.ground_truth_validation import (
    evaluate_real_vehicle,
    interpolate_chain,
    load_gps_reference,
    load_real_vehicle_truth,
    validate_checkpoint_correspondence,
    validate_gps_alignment,
)
from src.shared_calibration import run_shared_calibration
from src.trajectory_stitching import (
    StitchingConfig,
    compute_behavior_similarity,
    compute_breakpoint_continuity,
    compute_style_similarity,
    find_global_stitch_paths,
)
from stitch_db_pipeline import load_trajectories_from_db, run_stitching


ROOT = Path(__file__).resolve().parent


def _physical_score(source, target, candidate) -> float:
    return compute_breakpoint_continuity(source.tail, target.head, candidate)


def _behavior_style_score(source, target, candidate) -> float:
    return 0.70 * compute_behavior_similarity(source.style, target.style) + 0.30 * compute_style_similarity(source.style, target.style)


def _edge_metrics(diagnostics: dict, truth_edges: list[tuple[str, str]]) -> dict:
    lookup = {(row["source"], row["target"]): row for row in diagnostics.get("edge_rows", [])}
    rows = [lookup.get(edge) for edge in truth_edges]
    accepted = [row for row in diagnostics.get("edge_rows", []) if row.get("accepted")]
    true_set = set(truth_edges)
    true_accepted = sum((row["source"], row["target"]) in true_set for row in accepted)
    precision = true_accepted / len(accepted) if accepted else 0.0
    recall = true_accepted / len(true_edges) if true_edges else 1.0
    reciprocal_ranks = [1.0 / row["source_rank"] for row in rows if row and row.get("source_rank")]
    return {
        "candidate_recall": sum(row is not None for row in rows) / len(rows) if rows else 1.0,
        "top1_rate": sum(bool(row and row.get("source_rank") == 1) for row in rows) / len(rows) if rows else 1.0,
        "top3_rate": sum(bool(row and row.get("source_rank", 999) <= 3) for row in rows) / len(rows) if rows else 1.0,
        "top5_rate": sum(bool(row and row.get("source_rank", 999) <= 5) for row in rows) / len(rows) if rows else 1.0,
        "mrr": sum(reciprocal_ranks) / len(rows) if rows else 1.0,
        "accepted_true_edges": sum(bool(row and row.get("accepted")) for row in rows),
        "edge_precision": precision, "edge_recall": recall,
        "edge_f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "false_merge_rate": (len(accepted) - true_accepted) / len(accepted) if accepted else 0.0,
        "graph_edges": diagnostics.get("summary", {}).get("graph_edges", 0),
        "physical_candidates": diagnostics.get("summary", {}).get("physical_candidates", 0),
    }


def run_ablations(trajectories, scorer, threshold: float, truth, base_config: StitchingConfig) -> pd.DataFrame:
    experiments = [
        ("A_current_strict_plus_similarity", replace(base_config, candidate_policy="strict", min_similarity_margin=0.0, require_mutual_best=False, max_successors_per_node=0), scorer.score),
        ("B_relaxed_plus_current_similarity", replace(base_config, candidate_policy="relaxed", min_similarity_margin=0.0, require_mutual_best=False, max_successors_per_node=0), scorer.score),
        ("C_spatiotemporal_only", replace(base_config, candidate_policy="strict", min_similarity_margin=0.0, require_mutual_best=False, max_successors_per_node=0), _physical_score),
        ("D_relaxed_behavior_style", replace(base_config, candidate_policy="relaxed", min_similarity_margin=0.05, require_mutual_best=True, max_successors_per_node=1), _behavior_style_score),
        ("E_relaxed_similarity_reject_plate", replace(base_config, candidate_policy="relaxed", min_similarity_margin=0.05, require_mutual_best=True, max_successors_per_node=1, reject_confirmed_plate_conflicts=True), scorer.score),
    ]
    rows = []
    for name, config, edge_score in experiments:
        paths, diagnostics = find_global_stitch_paths(
            trajectories, threshold, config, edge_score=edge_score,
            include_singletons=True, return_diagnostics=True,
        )
        metrics = evaluate_real_vehicle(paths, truth, diagnostics)
        rows.append({
            "experiment": name, **_edge_metrics(diagnostics, truth.true_edges),
            "track_recall": metrics["track_recall"], "chain_purity": metrics["chain_purity"],
            "order_correct": metrics["order_correct"], "exact_chain_match": metrics["exact_chain_match"],
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", required=True, help="光栅SQLite数据库")
    parser.add_argument("--truth", required=True, help="人工确认且有序的JSON/CSV光栅ID真值")
    parser.add_argument("--gps", help="GPS/E1 CSV或JSONL，可省略")
    parser.add_argument("--calibration", default=str(ROOT / "artifacts" / "fragments_slice.pkl"))
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "real_vehicle_validation"))
    parser.add_argument("--max-gap-seconds", type=float, default=600.0)
    parser.add_argument("--skip-ablations", action="store_true")
    args = parser.parse_args()

    truth = load_real_vehicle_truth(args.truth)
    if truth.direction is None:
        raise ValueError("真实验证必须在真值中提供 direction，避免猜测方向")
    trajectories = load_trajectories_from_db(args.db, direction=truth.direction, min_points=10)
    missing_input = [track_id for track_id in truth.ordered_track_ids if track_id not in trajectories]
    if missing_input:
        raise ValueError(f"数据库缺少人工真值轨迹: {missing_input}")
    calibration = run_shared_calibration(args.calibration)
    config = StitchingConfig(
        max_gap_seconds=args.max_gap_seconds, candidate_policy="relaxed",
        max_time_overlap_seconds=0.5,
        max_gap_distance_m=5_000.0, allowed_lane_delta=2,
        min_similarity_margin=0.05, require_mutual_best=True,
        max_successors_per_node=1, reject_confirmed_plate_conflicts=True,
    )
    result = run_stitching(trajectories, config=config, calibration=calibration)
    metrics = evaluate_real_vehicle(result["chains"], truth, result["diagnostics"])
    complete, interpolation_issues = interpolate_chain(
        metrics["best_path"], trajectories, max_speed_kmh=config.relaxed_hard_max_speed_kmh,
    )
    gps = load_gps_reference(args.gps, truth.plate_number) if args.gps else pd.DataFrame()
    gps_metrics = validate_gps_alignment(complete, gps)
    checkpoint_table = validate_checkpoint_correspondence(
        complete, trajectories, metrics["best_path"], expected_plate=truth.plate_number,
    )

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    complete.to_csv(output / "complete_interpolated_trajectory.csv", index=False, encoding="utf-8-sig")
    checkpoint_table.to_csv(output / "checkpoint_plate_correspondence.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics["edge_report"]).to_csv(output / "true_edge_ranking.csv", index=False, encoding="utf-8-sig")
    report = {
        **{key: value for key, value in metrics.items() if key != "edge_report"},
        "gps_alignment": gps_metrics, "interpolation_issues": interpolation_issues,
        "checkpoint_status_counts": checkpoint_table["match_status"].value_counts().to_dict() if not checkpoint_table.empty else {},
        "threshold": result["threshold"], "config": config.__dict__,
    }
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if not args.skip_ablations:
        run_ablations(trajectories, calibration["scorer"], float(calibration["threshold"]), truth, config).to_csv(
            output / "ablation_results.csv", index=False, encoding="utf-8-sig",
        )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

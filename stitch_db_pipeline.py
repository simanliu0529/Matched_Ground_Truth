"""从 SQLite DB 读取光栅轨迹，切碎自监督训练 + 拼接 → 前端只显示原始 track_id 链。"""

from __future__ import annotations

import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.edge_scorer import (
    EdgeProbabilityScorer, fit_confirmed_edge_anchor_scorer,
    fit_edge_probability_scorer,
    make_edge_features, make_edge_similarity_details,
)
from src.trajectory_stitching import (
    FragmentProfile,
    StitchingConfig,
    compute_breakpoint_continuity,
    compute_behavior_similarity,
    compute_style_similarity,
    compute_lane_consistency,
    extract_fragment_profile,
    find_global_stitch_paths,
)


def load_trajectories_from_db(
    db_path: str | Path,
    *,
    direction: int = 2,
    min_points: int = 20,
    max_tracks: int | None = None,
    progress_callback=None,
) -> dict[str, pd.DataFrame]:
    db_path = Path(db_path)
    resolved = db_path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"数据库不存在：{resolved}")
    con = sqlite3.connect(f"file:{resolved.as_posix()}?mode=ro", uri=True)
    con.execute("PRAGMA temp_store=MEMORY")
    con.execute("PRAGMA cache_size=-200000")  # 200MB
    track_ids = [str(r[0]) for r in con.execute(
        "SELECT track_id FROM tracks WHERE direction=? AND point_count>=? ORDER BY point_count DESC",
        (direction, min_points),
    ).fetchall()]
    if max_tracks is not None:
        track_ids = track_ids[:max_tracks]

    trajectories: dict[str, pd.DataFrame] = {}
    # 一次 IN 查询读取全部目标轨迹。旧实现每500条分批；当 fiber_points 缺少
    # (direction, track_id) 索引时，每批都会重新全表扫描，1286条轨迹即扫描3遍。
    # 当前 SQLite 的变量上限足以容纳本库轨迹数，单次扫描明显更稳定。
    batch_size = max(len(track_ids), 1)
    total_batches = max((len(track_ids) + batch_size - 1) // batch_size, 1)
    for batch_index, offset in enumerate(range(0, len(track_ids), batch_size), start=1):
        batch = track_ids[offset:offset + batch_size]
        if progress_callback:
            progress_callback(
                f"单次扫描 fiber_points 读取 {len(batch)} 条目标轨迹（大库此步可能需要几十秒）"
            )
        placeholders = ",".join("?" for _ in batch)
        sql = (
            "SELECT track_id, time_ms, mileage, speed, lane, direction "
            f"FROM fiber_points WHERE direction=? AND track_id IN ({placeholders}) "
            "ORDER BY track_id, time_ms"
        )
        rows = con.execute(sql, (direction, *batch)).fetchall()
        grouped: dict[str, list[tuple]] = defaultdict(list)
        for row in rows:
            grouped[str(row[0])].append(row)
        for tid in batch:
            pts = grouped.get(tid, [])
            if not pts:
                continue
            trajectories[tid] = pd.DataFrame({
                "TIME": [int(p[1]) for p in pts],
                "Speed": [float(p[3]) for p in pts],
                "Tpointno": [float(p[2]) for p in pts],
                "Wayno": [int(p[4]) for p in pts],
                "Direct": [int(p[5]) for p in pts],
            })
        if progress_callback:
            progress_callback(f"批量读取轨迹 {batch_index}/{total_batches}（已加载 {len(trajectories)} 条）")

    # 与 label_gui.py 一致：已确认标注使用真实卡口抓拍时间和里程。
    try:
        label_rows = con.execute(
            "SELECT l.track_id, g.gantry_key, g.upload_time_ms, g.gantry_mileage, "
            "g.plate_number, l.note "
            "FROM labels l JOIN gantry_events g ON g.gantry_uid=l.gantry_uid "
            "WHERE l.direction=? AND l.status='confirmed' ORDER BY g.upload_time_ms",
            (direction,),
        ).fetchall()
        labels_by_track: dict[str, list[dict]] = defaultdict(list)
        for tid, key, time_ms, mileage, plate, note in label_rows:
            note_text = str(note or "")
            is_automatic = "auto" in note_text.lower() or "intersection" in note_text.lower()
            labels_by_track[str(tid)].append({
                "label": str(key), "time_ms": int(time_ms), "mileage": float(mileage),
                "plate": str(plate),
                "source": "automatic_label" if is_automatic else "confirmed",
                "validation_level": "automatic" if is_automatic else "human_confirmed",
                "note": note_text,
            })
        for tid, frame in trajectories.items():
            frame.attrs["checkpoint_events"] = labels_by_track.get(tid, [])
    except sqlite3.OperationalError:
        # 兼容没有真值标注表的旧库。
        pass
    con.close()
    return trajectories


def cut_all_into_fragments(
    trajectories: dict[str, pd.DataFrame],
    *,
    n_pieces: int = 3,
    gap_s: float = 15.0,
    min_segment_pts: int = 5,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    """将全部轨迹切为顺序碎片。返回 (fragments, owner)。"""
    fragments: dict[str, pd.DataFrame] = {}
    owner: dict[str, str] = {}
    for tid, df in trajectories.items():
        times = df["TIME"].values
        t_start, t_end = int(times[0]), int(times[-1])
        dur_ms = t_end - t_start
        seg_ms = dur_ms / n_pieces
        if seg_ms < 2000:
            continue
        cut_boundaries = [int(t_start + seg_ms * i) for i in range(1, n_pieces)]
        prev = t_start
        for i, boundary in enumerate(cut_boundaries, start=1):
            left = df[(df["TIME"] >= prev) & (df["TIME"] < boundary)].copy()
            if len(left) < min_segment_pts:
                continue
            fragments[f"{tid}__P{i}"] = left
            owner[f"{tid}__P{i}"] = tid
            prev = boundary + int(gap_s * 1000)
        right = df[df["TIME"] >= prev].copy()
        if len(right) >= min_segment_pts:
            fragments[f"{tid}__P{n_pieces}"] = right
            owner[f"{tid}__P{n_pieces}"] = tid
    return fragments, owner


def collapse_to_owner_chains(
    fragment_chains: list[list[str]],
    owner: dict[str, str],
    trajectories: dict[str, pd.DataFrame] | None = None,
) -> list[list[str]]:
    """将碎片链折叠为原始 track_id 链，相邻相同 owner 合并，跨链合并去重。

    若传入 trajectories，合并后按各 track 起始时间排序以保证链内时间序。
    """
    raw: list[list[str]] = []
    for chain in fragment_chains:
        seen: list[str] = []
        for fid in chain:
            o = owner.get(fid, fid)
            if not seen or seen[-1] != o:
                seen.append(o)
        if len(seen) >= 2:
            raw.append(seen)
    raw.sort(key=len, reverse=True)
    merged: list[list[str]] = []
    for chain in raw:
        existing = [c for c in merged if set(chain) & set(c)]
        if existing:
            for ex in existing:
                merged.remove(ex)
            combined = list(dict.fromkeys(sum(existing, []) + chain))
            merged.append(combined)
        else:
            merged.append(chain)
    if trajectories is not None:
        merged = [sorted(c, key=lambda t: int(trajectories[t]["TIME"].iloc[0]))
                  for c in merged]
    merged.sort(key=len, reverse=True)
    return merged


def _time_overlap(ts1: int, te1: int, ts2: int, te2: int) -> int:
    return max(0, min(te1, te2) - max(ts1, ts2))


def filter_overlapping_chains(
    chains: list[list[str]],
    trajectories: dict[str, pd.DataFrame],
    max_overlap_ratio: float = 0.25,
) -> list[list[str]]:
    """移除链中与已选轨迹时间重叠过多的轨迹，贪心选最长。"""
    time_ranges: dict[str, tuple[int, int]] = {}
    for tid, df in trajectories.items():
        time_ranges[tid] = (int(df["TIME"].iloc[0]), int(df["TIME"].iloc[-1]))
    result = []
    for chain in chains:
        tids = sorted(chain, key=lambda t: -(time_ranges[t][1] - time_ranges[t][0]))
        selected: list[str] = []
        sel_ranges: list[tuple[int, int]] = []
        for tid in tids:
            ts, te = time_ranges[tid]
            dur = te - ts
            if dur <= 0:
                continue
            too_much = False
            for ss, se in sel_ranges:
                overlap = _time_overlap(ts, te, ss, se)
                if overlap <= 0:
                    continue
                # 用较短轨迹的时长衡量重叠比例（短轨迹完全被包含时 = 100%）
                shorter = min(dur, se - ss)
                if shorter > 0 and overlap / shorter > max_overlap_ratio:
                    too_much = True
                    break
            if not too_much:
                selected.append(tid)
                sel_ranges.append((ts, te))
        if len(selected) >= 2:
            result.append(selected)
    return result


def run_stitching(
    trajectories: dict[str, pd.DataFrame],
    config: StitchingConfig | None = None,
    *,
    n_train_tracks: int = 200,
    n_pieces: int = 3,
    gap_s: float = 15.0,
    max_overlap_ratio: float = 0.10,
    random_seed: int = 42,
    progress_callback=None,
    calibration: dict[str, Any] | None = None,
    confirmed_edges: list[tuple[str, str]] | None = None,
    anchor_weight: float = 0.40,
    apply_confirmed_anchor: bool = True,
) -> dict[str, Any]:
    """真实轨迹切割训练 → 对数据库原始轨迹做全局拼接。

    流程:
      1. 从最长轨迹取 n_train_tracks 条切碎 → 自监督训练
      2. 直接对全部原始 track_id 建候选边并执行 DAG 全局优化
      3. 未发生断裂的轨迹以单条链保留
    """
    if config is None:
        config = StitchingConfig(
            max_gap_seconds=600.0, max_gap_distance_m=5000.0,
            allowed_lane_delta=2, candidate_policy="relaxed",
            max_time_overlap_seconds=0.5,
            min_similarity_margin=0.02, require_mutual_best=True,
            max_successors_per_node=1,
        )

    if calibration is not None:
        scorer = calibration["scorer"]
        threshold = float(calibration["threshold"])
        report = calibration["report"]
        if progress_callback:
            progress_callback("使用与验证前端完全相同的共享评分器和验证集阈值")
    else:
        if progress_callback:
            progress_callback(f"切分 {n_train_tracks} 条最长轨迹用于训练...")
        train_pool = dict(sorted(trajectories.items(), key=lambda x: len(x[1]), reverse=True)[:n_train_tracks])
        train_frags, train_owner = cut_all_into_fragments(
            train_pool, n_pieces=n_pieces, gap_s=gap_s,
        )
        if len(train_frags) < 4:
            return {"chains": [], "owner_chains": [], "fragments": trajectories,
                    "owner": {tid: tid for tid in trajectories},
                    "scorer": None, "threshold": 0.0, "all_scores": pd.DataFrame(),
                    "config": config, "error": "训练碎片不足"}
        if progress_callback:
            progress_callback(f"训练评分器 ({len(train_frags)} 碎片)...")
        scorer, threshold, report = fit_edge_probability_scorer(
            train_frags, train_owner, config=config, random_seed=random_seed,
        )
    base_threshold = float(threshold)
    anchor_report = {"enabled": False, "missing_edges": []}
    if confirmed_edges and apply_confirmed_anchor:
        if progress_callback:
            progress_callback("使用真实跑车确认边训练特征锚点（不按ID强制连边）...")
        scorer, anchor_report = fit_confirmed_edge_anchor_scorer(
            scorer, trajectories, confirmed_edges, config,
            anchor_weight=anchor_weight,
        )
        anchored_threshold = anchor_report.get("recommended_threshold")
        if anchored_threshold is not None:
            # 用真实车“确认边—确认链末端负边”的可分区间校准统一工作阈值；
            # 该阈值应用于全库，不对任何轨迹 ID 单独放行或禁行。
            threshold = max(float(threshold), float(anchored_threshold))
    if progress_callback:
        train_owner_count = report.attrs.get("training_owner_count", 0)
        validation_owner_count = report.attrs.get("validation_owner_count", 0)
        progress_callback(
            f"模型: 训练轨迹={train_owner_count}, 独立验证轨迹={validation_owner_count}, "
            f"confidence={scorer.confidence:.3f}, blend={scorer.blend_weight:.3f}, "
            f"验证集阈值={threshold:.4f}"
        )

    if progress_callback:
        progress_callback("对数据库原始轨迹执行多约束全局拼接（候选边将批量评分）...")
    global_stitch_started = time.perf_counter()
    infer_config = config
    if scorer.blend_weight > 0:
        paths, diagnostics = find_global_stitch_paths(
            trajectories, threshold, infer_config,
            edge_score=scorer.score,
            edge_score_batch=getattr(scorer, "score_batch", None),
            include_singletons=True, return_diagnostics=True,
        )
    else:
        from src.trajectory_stitching import compute_edge_score
        paths, diagnostics = find_global_stitch_paths(
            trajectories, threshold, infer_config,
            edge_score=lambda s, t, c: compute_edge_score(s, t, c),
            include_singletons=True, return_diagnostics=True,
        )
    if progress_callback:
        elapsed = time.perf_counter() - global_stitch_started
        summary = diagnostics.get("summary", {})
        progress_callback(
            "全局拼接完成："
            f"{summary.get('valid_trajectories', 0)}条轨迹，"
            f"{summary.get('similarity_scored', 0)}条候选边完成评分，"
            f"耗时{elapsed:.1f}s"
        )

    owner_chains = sorted(paths, key=lambda chain: (-len(chain), chain[0]))
    selected_edge_to_chain = {
        (str(chain[index]), str(chain[index + 1])): [str(node) for node in chain]
        for chain in owner_chains
        for index in range(len(chain) - 1)
    }
    confirmed_pairs = [
        (str(source), str(target)) for source, target in confirmed_edges or []
    ]
    confirmed_successor = {source: target for source, target in confirmed_pairs}
    confirmed_targets = {target for _, target in confirmed_pairs}
    confirmed_starts = [
        source for source, _ in confirmed_pairs if source not in confirmed_targets
    ]
    expected_chain_by_edge: dict[tuple[str, str], list[str]] = {}
    for start in confirmed_starts:
        expected_chain = [start]
        while expected_chain[-1] in confirmed_successor:
            expected_chain.append(confirmed_successor[expected_chain[-1]])
        for index in range(len(expected_chain) - 1):
            expected_chain_by_edge[
                (expected_chain[index], expected_chain[index + 1])
            ] = expected_chain
    edge_lookup = {
        (str(row["source"]), str(row["target"])): row
        for row in diagnostics.get("edge_rows", [])
    }
    regression_checks = []
    for source_id, target_id in confirmed_edges or []:
        row = edge_lookup.get((str(source_id), str(target_id)))
        selected_chain = selected_edge_to_chain.get((str(source_id), str(target_id)))
        expected_chain = expected_chain_by_edge.get(
            (str(source_id), str(target_id)), [str(source_id), str(target_id)],
        )
        regression_checks.append({
            "source": str(source_id), "target": str(target_id),
            "candidate_recalled": row is not None,
            "accepted": bool(row and row.get("accepted")),
            # accepted 表示边进入候选图；selected 才表示它最终进入互不重叠的输出链。
            "selected": selected_chain is not None,
            "selected_chain": selected_chain,
            "expected_chain": expected_chain,
            "exact_chain_match": selected_chain == expected_chain,
            "similarity": float(row["similarity"]) if row else None,
            "source_rank": int(row["source_rank"]) if row and row.get("source_rank") is not None else None,
            "top_margin": float(row["top_margin"]) if row and row.get("top_margin") is not None else None,
            "reject_reason": str(row.get("reject_reason")) if row else "not_recalled",
        })

    # 计算每条链的逐对连续性指标
    chain_metrics: list[list[dict[str, Any]]] = []
    for chain in owner_chains:
        pairs: list[dict[str, Any]] = []
        for i in range(len(chain) - 1):
            a, b = chain[i], chain[i + 1]
            da, db = trajectories[a], trajectories[b]
            pa = extract_fragment_profile(da, config)
            pb = extract_fragment_profile(db, config)
            t_gap = (db["TIME"].iloc[0] - da["TIME"].iloc[-1]) / 1000.0
            m_gap = abs(db["Tpointno"].iloc[0] - da["Tpointno"].iloc[-1])
            cand = type("C", (), {
                "gap_seconds": t_gap, "gap_distance_m": m_gap,
                "gap_speed_kmh": m_gap / max(t_gap, 0.05) * 3.6,
            })()
            k = compute_breakpoint_continuity(pa.tail, pb.head, cand)
            beh = compute_behavior_similarity(pa.style, pb.style)
            sty = compute_style_similarity(pa.style, pb.style)
            lane = compute_lane_consistency(pa.tail, pb.head)
            pairs.append({
                "from": a, "to": b,
                "time_gap_s": round(t_gap, 1),
                "mileage_gap_m": round(m_gap, 0),
                "implied_speed_kmh": round(cand.gap_speed_kmh, 0),
                "kinematics": round(k, 3),
                "behavior": round(beh, 3),
                "style": round(sty, 3),
                "lane": round(lane, 3),
                "details": make_edge_similarity_details(
                    make_edge_features(pa, pb, cand)
                ),
            })
        chain_metrics.append(pairs)

    if progress_callback:
        stitched = [c for c in owner_chains if len(c) > 1]
        matched_tracks = {tid for c in stitched for tid in c}
        longest = max(owner_chains, key=len) if owner_chains else []
        progress_callback(f"完成: {len(owner_chains)} 链, {len(matched_tracks)}/{len(trajectories)} 轨迹已拼接, "
                          f"最长 {len(longest)} 段")

    rf_edge_audit = (
        scorer.audit_frame() if hasattr(scorer, "audit_frame") else pd.DataFrame()
    )

    return {
        "fragment_chains": [],
        "chains": owner_chains,
        "stitched_chains": [c for c in owner_chains if len(c) > 1],
        "fragments": trajectories,
        "owner": {tid: tid for tid in trajectories},
        "trajectories": trajectories,       # 原始完整轨迹（用于显示原始 track_id）
        "chain_metrics": chain_metrics,     # 逐对连续性指标
        "diagnostics": diagnostics,
        "scorer": scorer,
        "threshold": threshold,
        "base_calibration_threshold": base_threshold,
        "all_scores": report,
        "config": config,
        "calibration_metrics": calibration.get("metrics") if calibration else None,
        "calibration_settings": calibration.get("settings") if calibration else None,
        "anchor_report": anchor_report,
        "model_name": getattr(scorer, "model_name", type(scorer).__name__),
        "rf_edge_audit": rf_edge_audit,
        "regression_checks": regression_checks,
        "real_vehicle_regression_passed": bool(
            regression_checks
            and all(item["selected"] and item["exact_chain_match"] for item in regression_checks)
        ),
        "error": None,
    }

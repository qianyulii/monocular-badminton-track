"""Offline floor-contact review export built from the realtime pipeline."""
import argparse
import csv
from collections import deque
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ball_detector import BallDetector
from contact.features import net_polygon
from contact.online import OnlineContactDetector
from paths import CALIBRATION_JSON, OUTPUTS_DIR
from realtime.ball import BallKalman2D
from realtime.correction import (
    batch_correct, flight_detection_stats, supports_batch_correction)
from realtime.players import PlayerTracker
from realtime.render import draw_side, draw_topdown
from reconstruct_3d import project
from yolox_person import PersonDetector


PANEL_WIDTH = 600
NO_START_LOOKBACK_S = 3.0
RECENT_DETECTION_S = 5.0
REVIEW_FIELDS = [
    "index", "floor_frame", "floor_time_s", "start_frame", "start_kind",
    "clip_start_frame", "clip_end_frame", "fit_status", "num_observations",
    "total_flight_frames", "detected_ball_frames", "missing_ball_frames",
    "ball_detection_rate", "fit_quality", "reproj_rms_px", "confidence",
    "warnings", "clip_file", "verdict", "notes",
]


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def build_arg_parser():
    parser = argparse.ArgumentParser(
        description="Export one static-curve review clip per detected floor contact")
    parser.add_argument("video")
    parser.add_argument("--output-dir")
    parser.add_argument("--calibration", default=str(CALIBRATION_JSON))
    parser.add_argument("--padding-s", type=float, default=1.0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int)
    parser.add_argument("--max-events", type=int)
    parser.add_argument("--player-every", type=int, default=3)
    return parser


def default_output_dir(video):
    return OUTPUTS_DIR / "floor_review" / Path(video).stem


def _candidate_filename(index, floor_frame, start_kind):
    pair = f"{start_kind or 'none'}-floor"
    return f"floor_{index:04d}_f{floor_frame:06d}_{pair}.mp4"


def _fit_candidate(calib, P, H, fps, records, start_event, floor_event,
                   fallback_start_frame):
    stats_start = start_event or {"frame": int(fallback_start_frame)}
    detection_stats = flight_detection_stats(
        records, stats_start, floor_event)
    observation_count = detection_stats["detected_ball_frames"]
    base = {
        "fit_status": "unsupported_pair",
        "fit_error": None,
        "num_observations": observation_count,
        "fit_quality": None,
        "metrics": None,
        "dense_xyz_m": None,
        "dense_uv_px": None,
        "projection_matrix": None,
        **detection_stats,
    }
    if start_event is None:
        base["fit_status"] = "missing_start_contact"
        base["fit_error"] = "no previous contact; 3D correction not attempted"
        return base
    if not supports_batch_correction(start_event, floor_event):
        base["fit_error"] = (
            f"unsupported contact pair: {start_event['kind']} -> floor")
        return base

    try:
        result, metrics = batch_correct(
            calib, P, H, fps, records, start_event, floor_event)
        dense_xyz = np.asarray(metrics["dense_xyz"], float)
        dense_uv = project(result["P"], dense_xyz)
        public_metrics = {
            key: value for key, value in metrics.items()
            if key not in ("dense_times", "dense_xyz")
        }
        return {
            **base,
            "fit_status": "success",
            "fit_error": None,
            "num_observations": int(
                public_metrics.get("num_observations", observation_count)),
            "fit_quality": public_metrics.get("fit_quality", "standard"),
            "metrics": jsonable(public_metrics),
            "dense_xyz_m": dense_xyz.tolist(),
            "dense_uv_px": dense_uv.tolist(),
            "projection_matrix": np.asarray(result["P"], float).tolist(),
            "total_flight_frames": int(metrics["total_flight_frames"]),
            "detected_ball_frames": int(metrics["detected_ball_frames"]),
            "missing_ball_frames": int(metrics["missing_ball_frames"]),
            "ball_detection_rate": float(metrics["ball_detection_rate"]),
        }
    except Exception as exc:
        base["fit_status"] = "fit_error"
        base["fit_error"] = str(exc)
        return base


def _make_candidate(index, floor_event, start_event, records, calib, P, H,
                    fps, total_frames, padding_s, scan_start_frame):
    floor_frame = int(floor_event["frame"])
    if start_event is None:
        flight_start = max(
            scan_start_frame,
            floor_frame - int(round(NO_START_LOOKBACK_S * fps)))
    else:
        flight_start = int(start_event["frame"])
    padding_frames = int(round(max(0.0, padding_s) * fps))
    clip_start = max(0, flight_start - padding_frames)
    clip_end = min(total_frames - 1, floor_frame + padding_frames)
    fit = _fit_candidate(
        calib, P, H, fps, records, start_event, floor_event, flight_start)
    clip_name = _candidate_filename(
        index, floor_frame,
        None if start_event is None else start_event.get("kind"))
    return {
        "index": index,
        "floor_frame": floor_frame,
        "floor_time_s": floor_frame / fps,
        "start_frame": None if start_event is None
        else int(start_event["frame"]),
        "start_kind": None if start_event is None
        else start_event.get("kind"),
        "flight_start_frame": flight_start,
        "clip_start_frame": clip_start,
        "clip_end_frame": clip_end,
        "start_contact": jsonable(start_event),
        "floor_contact": jsonable(floor_event),
        "clip_file": str(Path("clips") / clip_name),
        "render_status": "pending",
        "render_error": None,
        **fit,
    }


def analyze_video(args, output_dir):
    calib = json.load(open(args.calibration, encoding="utf-8"))
    geometry = calib.get("court_geometry")
    H = np.asarray(calib["H"], float)
    Hinv = np.linalg.inv(H)
    P = np.asarray(calib["P"], float)

    ball_detector = BallDetector()
    person_detector = PersonDetector()
    ball_providers = ball_detector.sess.get_providers()
    person_providers = person_detector.sess.get_providers()
    cpu_only = all(
        "CUDA" not in provider and "Dml" not in provider
        for provider in ball_providers + person_providers)
    player_every = max(1, int(args.player_every))
    if cpu_only:
        player_every = max(player_every, 5)
    print("ball providers:", ball_providers)
    print("person providers:", person_providers)
    print("player detection interval:", player_every,
          "(CPU degradation)" if cpu_only else "")

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scan_start = max(0, min(total_frames - 1, int(args.start_frame)))
    scan_end = total_frames - 1 if args.end_frame is None else max(
        scan_start, min(total_frames - 1, int(args.end_frame)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, scan_start)

    ball_filter = BallKalman2D()
    players = PlayerTracker(Hinv)
    contacts = OnlineContactDetector(Hinv, net_polygon(P, geometry), geometry)
    previous_contact = None
    active_detections = []
    recent_detections = deque(
        maxlen=max(30, int(round(RECENT_DETECTION_S * fps))))
    candidates = []
    analysis_path = output_dir / "analysis.jsonl"
    frame_idx = scan_start
    processed = 0
    started_at = time.perf_counter()
    stop_at_frame = None

    with open(analysis_path, "w", encoding="utf-8") as log:
        while frame_idx <= scan_end:
            ok, frame = cap.read()
            if not ok:
                break
            frame_started = time.perf_counter()
            dt = 1.0 / fps
            ball_filter.predict(dt)
            detections = ball_detector.detect(frame)
            selected = ball_filter.choose(detections)
            filtered_uv = ball_filter.update(selected)
            predicted_only = selected is None and filtered_uv is not None

            players.predict(dt)
            if frame_idx % player_every == 0:
                player_boxes = person_detector.detect(frame)
                players.update(player_boxes, player_every * dt)
            player_snapshot = players.snapshot()

            compact_record = {
                "frame": frame_idx,
                "ball_detection": selected,
                "ball_filtered": None if filtered_uv is None
                else filtered_uv.astype(float).tolist(),
            }
            if selected is not None:
                recent_detections.append(compact_record)
                if previous_contact is not None:
                    active_detections.append(compact_record)

            event_uv = None
            if selected is not None:
                event_uv = np.array([selected["u"], selected["v"]], float)
            elif ball_filter.active and ball_filter.misses <= 2:
                event_uv = filtered_uv
            event, pending = contacts.add(
                frame_idx, event_uv, player_snapshot, ball_filter.last_nis,
                active_flight=previous_contact is not None and
                previous_contact.get("kind") != "unknown")

            frame_record = {
                "type": "frame",
                "frame": frame_idx,
                "t": frame_idx / fps,
                "ball_detection": selected,
                "ball_filtered_uv": filtered_uv,
                "ball_predicted_only": predicted_only,
                "ball_nis": ball_filter.last_nis,
                "players": player_snapshot,
                "contact_pending": pending,
                "processing_ms": (
                    time.perf_counter() - frame_started) * 1000.0,
            }
            log.write(json.dumps(jsonable(frame_record)) + "\n")

            if event is not None:
                log.write(json.dumps({
                    "type": "contact", **jsonable(event)
                }) + "\n")
                if previous_contact is None:
                    segment_records = [
                        record for record in recent_detections
                        if record["frame"] <= event["frame"]
                    ]
                else:
                    segment_records = [
                        record for record in active_detections
                        if previous_contact["frame"] <= record["frame"]
                        <= event["frame"]
                    ]

                may_add_floor = (
                    event["kind"] == "floor" and
                    (args.max_events is None or
                     len(candidates) < max(0, args.max_events)))
                if may_add_floor:
                    candidate = _make_candidate(
                        len(candidates) + 1, event, previous_contact,
                        segment_records, calib, P, H, fps, total_frames,
                        args.padding_s, scan_start)
                    candidates.append(candidate)
                    log.write(json.dumps({
                        "type": "floor_candidate",
                        **jsonable({
                            key: value for key, value in candidate.items()
                            if key not in (
                                "dense_xyz_m", "dense_uv_px",
                                "projection_matrix")
                        }),
                    }) + "\n")
                    if args.max_events is not None and \
                            len(candidates) >= max(0, args.max_events):
                        # Keep analyzing through post-padding so the exported
                        # clip retains normal detection/player annotations.
                        stop_at_frame = max(
                            frame_idx, candidate["clip_end_frame"])

                if previous_contact is None:
                    active_detections = [
                        record for record in recent_detections
                        if record["frame"] >= event["frame"]
                    ]
                else:
                    active_detections = [
                        record for record in active_detections
                        if record["frame"] >= event["frame"]
                    ]
                previous_contact = event

            processed += 1
            if processed % 1000 == 0:
                elapsed = time.perf_counter() - started_at
                rate = processed / max(elapsed, 1e-6)
                remaining = max(0, scan_end - frame_idx)
                print(
                    f"analysis f{frame_idx}/{scan_end}: "
                    f"{rate:.1f} fps, floors={len(candidates)}, "
                    f"ETA={remaining / max(rate, 1e-6) / 60:.1f} min")
            frame_idx += 1
            if stop_at_frame is not None and frame_idx > stop_at_frame:
                break

    cap.release()
    return {
        "source_video": str(Path(args.video).resolve()),
        "calibration": str(Path(args.calibration).resolve()),
        "fps": float(fps),
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "scan_frame_range": [scan_start, max(scan_start, frame_idx - 1)],
        "padding_s": float(args.padding_s),
        "player_every": player_every,
        "providers": {
            "ball": ball_providers,
            "person": person_providers,
        },
        "analysis_jsonl": "analysis.jsonl",
        "geometry": geometry,
        "candidates": candidates,
    }


def _merged_clip_ranges(candidates):
    ranges = sorted(
        (candidate["clip_start_frame"], candidate["clip_end_frame"])
        for candidate in candidates)
    merged = []
    for start, end in ranges:
        if not merged or start > merged[-1][1] + 1:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return merged


def load_clip_annotations(analysis_path, candidates):
    ranges = _merged_clip_ranges(candidates)
    if not ranges:
        return {}
    annotations = {}
    range_idx = 0
    with open(analysis_path, encoding="utf-8") as source:
        for line in source:
            record = json.loads(line)
            if record.get("type") != "frame":
                continue
            frame = int(record["frame"])
            while range_idx < len(ranges) and frame > ranges[range_idx][1]:
                range_idx += 1
            if range_idx >= len(ranges):
                break
            if ranges[range_idx][0] <= frame <= ranges[range_idx][1]:
                annotations[frame] = record
    return annotations


def _draw_static_image_curve(frame, dense_uv):
    if dense_uv is None:
        return
    points = np.asarray(dense_uv, float)
    valid = np.all(np.isfinite(points), axis=1)
    points = points[valid]
    if len(points) < 2:
        return
    points = np.clip(np.round(points), -100000, 100000).astype(np.int32)
    cv2.polylines(
        frame, [points.reshape(-1, 1, 2)], False, (255, 120, 60), 3,
        cv2.LINE_AA)


def _draw_fixed_contact(frame, event, color, label):
    if event is None or event.get("ball_uv") is None:
        return
    uv = tuple(np.round(event["ball_uv"]).astype(int))
    cv2.drawMarker(
        frame, uv, color, cv2.MARKER_TILTED_CROSS, 18, 2)
    cv2.putText(
        frame, label, (uv[0] + 10, uv[1] - 8),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def compose_review_frame(frame, annotation, candidate, geometry,
                         panel_width=PANEL_WIDTH):
    annotated = frame.copy()
    players = annotation.get("players") or []
    for player in players:
        x1, y1, x2, y2 = map(int, player["box"])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (80, 210, 255), 1)
        cv2.putText(
            annotated, f"P{player['id']}", (x1, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (80, 210, 255), 1)

    _draw_static_image_curve(annotated, candidate.get("dense_uv_px"))
    selected = annotation.get("ball_detection")
    if selected is not None:
        cv2.circle(
            annotated, (int(selected["u"]), int(selected["v"])),
            6, (0, 255, 255), 2)
    filtered = annotation.get("ball_filtered_uv")
    if filtered is not None:
        cv2.drawMarker(
            annotated, tuple(np.round(filtered).astype(int)),
            (255, 80, 50), cv2.MARKER_CROSS, 12, 2)

    _draw_fixed_contact(
        annotated, candidate.get("start_contact"), (0, 165, 255),
        f"START {candidate.get('start_kind') or 'NONE'} "
        f"f{candidate.get('start_frame')}")
    _draw_fixed_contact(
        annotated, candidate["floor_contact"], (0, 220, 0),
        f"FLOOR f{candidate['floor_frame']}")

    frame_idx = int(annotation.get("frame", -1))
    cv2.putText(
        annotated,
        f"floor review #{candidate['index']:04d}  global f{frame_idx}",
        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 0), 2)
    pair = f"{candidate.get('start_kind') or 'none'} -> floor"
    cv2.putText(
        annotated, pair, (10, 56),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

    if candidate["fit_status"] == "success":
        metrics = candidate["metrics"]
        fit_text = (
            f"3D=LOW  obs={candidate['num_observations']}  "
            f"RMS={metrics['reproj_rms_px']:.1f}px")
        cv2.putText(
            annotated, fit_text, (10, 84),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)
        if candidate.get("fit_quality") == "sparse":
            cv2.putText(
                annotated,
                f"SPARSE FIT: {candidate['num_observations']} detections",
                (10, 112), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 140, 255), 2)
    else:
        reason = candidate.get("fit_error") or candidate["fit_status"]
        cv2.putText(
            annotated, "NO 3D FIT", (10, 84),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
        cv2.putText(
            annotated, reason[:100], (10, 112),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1)

    total_frames = candidate.get("total_flight_frames", 0)
    detected_frames = candidate.get("detected_ball_frames", 0)
    missing_frames = candidate.get("missing_ball_frames", 0)
    detection_rate = candidate.get("ball_detection_rate", 0.0)
    cv2.putText(
        annotated,
        f"ball detected={detected_frames}/{total_frames}  "
        f"missing={missing_frames}  rate={detection_rate:.0%}",
        (10, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (0, 220, 255), 2)

    dense_xyz = candidate.get("dense_xyz_m") or []
    top_trail = [point[:2] for point in dense_xyz]
    top_panel = draw_topdown(
        players, None, top_trail, panel_width, 350, geometry,
        landing_xy=candidate["floor_contact"].get("anchor_xy"))
    side_panel = draw_side(
        dense_xyz, panel_width, 350, geometry)
    if candidate["fit_status"] != "success":
        for panel in (top_panel, side_panel):
            cv2.putText(
                panel, "NO 3D FIT", (panel_width // 2 - 75, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    else:
        metrics = candidate["metrics"]
        cv2.putText(
            top_panel,
            f"static full flight | obs={candidate['num_observations']}",
            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (255, 120, 60), 1)
        cv2.putText(
            side_panel,
            f"RMS={metrics['reproj_rms_px']:.1f}px | LOW",
            (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (0, 100, 255), 1)

    height, width = frame.shape[:2]
    canvas_h = max(height, 700)
    canvas = np.zeros((canvas_h, width + panel_width, 3), np.uint8)
    canvas[:height, :width] = annotated
    canvas[:350, width:] = top_panel
    canvas[350:700, width:] = side_panel
    return canvas


def render_clips(metadata, output_dir):
    candidates = metadata["candidates"]
    if not candidates:
        print("no floor contacts detected; no clips to render")
        return
    annotations = load_clip_annotations(
        output_dir / metadata["analysis_jsonl"], candidates)
    clips_dir = output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(metadata["source_video"])
    if not cap.isOpened():
        raise RuntimeError(f"cannot reopen {metadata['source_video']}")
    fps = metadata["fps"]
    width = metadata["width"]
    height = metadata["height"]
    sorted_candidates = sorted(
        candidates, key=lambda item: item["clip_start_frame"])
    first_frame = sorted_candidates[0]["clip_start_frame"]
    last_frame = max(item["clip_end_frame"] for item in sorted_candidates)
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
    frame_idx = first_frame
    next_candidate = 0
    active = []

    while frame_idx <= last_frame:
        ok, frame = cap.read()
        if not ok:
            break
        while next_candidate < len(sorted_candidates) and \
                sorted_candidates[next_candidate]["clip_start_frame"] \
                <= frame_idx:
            candidate = sorted_candidates[next_candidate]
            clip_path = output_dir / candidate["clip_file"]
            writer = cv2.VideoWriter(
                str(clip_path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                (width + PANEL_WIDTH, max(height, 700)))
            if writer.isOpened():
                active.append((candidate, writer))
            else:
                candidate["render_status"] = "error"
                candidate["render_error"] = f"cannot create {clip_path}"
            next_candidate += 1

        still_active = []
        annotation = annotations.get(frame_idx, {"frame": frame_idx})
        for candidate, writer in active:
            if frame_idx <= candidate["clip_end_frame"]:
                canvas = compose_review_frame(
                    frame, annotation, candidate, metadata.get("geometry"),
                    PANEL_WIDTH)
                writer.write(canvas)
            if frame_idx >= candidate["clip_end_frame"]:
                writer.release()
                candidate["render_status"] = "ok"
            else:
                still_active.append((candidate, writer))
        active = still_active
        frame_idx += 1

    for candidate, writer in active:
        writer.release()
        candidate["render_status"] = "error"
        candidate["render_error"] = "source video ended before clip end"
    cap.release()


def write_manifests(metadata, output_dir):
    candidates = metadata["candidates"]
    summary = {
        "floor_count": len(candidates),
        "fit_success_count": sum(
            item["fit_status"] == "success" for item in candidates),
        "fit_failure_count": sum(
            item["fit_status"] != "success" for item in candidates),
        "render_success_count": sum(
            item["render_status"] == "ok" for item in candidates),
    }
    manifest = {
        "schema_version": 1,
        **{key: value for key, value in metadata.items()
           if key != "candidates"},
        "summary": summary,
        "candidates": candidates,
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as target:
        json.dump(jsonable(manifest), target, indent=2, ensure_ascii=False)

    with open(
            output_dir / "review.csv", "w", newline="",
            encoding="utf-8-sig") as target:
        writer = csv.DictWriter(target, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for item in candidates:
            metrics = item.get("metrics") or {}
            warnings = metrics.get("warnings") or []
            writer.writerow({
                "index": item["index"],
                "floor_frame": item["floor_frame"],
                "floor_time_s": f"{item['floor_time_s']:.3f}",
                "start_frame": item.get("start_frame"),
                "start_kind": item.get("start_kind"),
                "clip_start_frame": item["clip_start_frame"],
                "clip_end_frame": item["clip_end_frame"],
                "fit_status": item["fit_status"],
                "num_observations": item["num_observations"],
                "total_flight_frames": item["total_flight_frames"],
                "detected_ball_frames": item["detected_ball_frames"],
                "missing_ball_frames": item["missing_ball_frames"],
                "ball_detection_rate": f"{item['ball_detection_rate']:.4f}",
                "fit_quality": item.get("fit_quality"),
                "reproj_rms_px": metrics.get("reproj_rms_px"),
                "confidence": metrics.get("confidence"),
                "warnings": " | ".join(warnings),
                "clip_file": item["clip_file"],
                "verdict": "",
                "notes": "",
            })
    return summary


def run(args):
    if args.padding_s < 0:
        raise SystemExit("--padding-s must be non-negative")
    if args.max_events is not None and args.max_events <= 0:
        raise SystemExit("--max-events must be positive")
    output_dir = Path(args.output_dir) if args.output_dir else \
        default_output_dir(args.video)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = analyze_video(args, output_dir)
    render_clips(metadata, output_dir)
    summary = write_manifests(metadata, output_dir)
    print(
        f"floor review -> {output_dir} | "
        f"floors={summary['floor_count']} "
        f"fits={summary['fit_success_count']} "
        f"rendered={summary['render_success_count']}")


def main():
    run(build_arg_parser().parse_args())

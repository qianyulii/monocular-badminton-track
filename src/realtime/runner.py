"""Streaming realtime badminton tracking runner."""
import argparse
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
from paths import ensure_parent
from realtime.ball import BallKalman2D
from realtime.correction import (batch_correct, segment_record,
                                 supports_batch_correction)
from realtime.ekf3d import BallEKF3D
from realtime.manual import ManualController
from realtime.manual.shuttle_tracking import ManualShuttleTracker
from realtime.players import PlayerTracker
from realtime.progress import FrameProgress
from realtime.render import compose_frame
from realtime.smoothing import FlightSmoother2D
from yolox_person import PersonDetector


BUFFER_FRAMES = 90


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
    parser = argparse.ArgumentParser()
    parser.add_argument("video")
    parser.add_argument("--display", action="store_true")
    parser.add_argument(
        "--output",
        help="annotated video path; required outside manual mode")
    parser.add_argument("--log",
                        help="JSONL path; otherwise derived from explicit output")
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--player-every", type=int, default=3)
    parser.add_argument("--display-width", type=int, default=1280,
                        help="preview window width; output video is unchanged")
    parser.add_argument("--display-height", type=int, default=720,
                        help="maximum preview height; output video is unchanged")
    parser.add_argument("--no-throttle", action="store_true",
                        help="process as fast as possible while preserving streaming")
    parser.add_argument("--no-progress", action="store_true",
                        help="disable the terminal progress bar")
    parser.add_argument(
        "--manual", action="store_true",
        help="enable interactive manual anchors and trajectory editing")
    parser.add_argument(
        "--manual-session",
        help="manual session JSON override")
    parser.add_argument(
        "--manual-output-dir",
        help="manual session/export directory; required in manual mode")
    return parser


def run(args):
    if args.manual and not args.display:
        raise SystemExit("--manual requires --display")
    if args.manual and not args.manual_output_dir:
        raise SystemExit("--manual requires --manual-output-dir")
    if not args.manual and not args.output:
        raise SystemExit("--output is required outside manual mode")
    calib = json.load(open(args.calibration))
    geometry = calib.get("court_geometry")
    H = np.array(calib["H"], float)
    Hinv = np.linalg.inv(H)
    P = np.array(calib["P"], float)
    player_every = max(1, args.player_every)
    if args.manual:
        ball_detector = None
        person_detector = None
        print(
            "manual preview: tracking disabled; TrackNetV3 runs only for "
            "CALCULATE")
    else:
        ball_detector = BallDetector()
        person_detector = PersonDetector()
        ball_providers = ball_detector.sess.get_providers()
        person_providers = person_detector.sess.get_providers()
        cpu_only = all("CUDA" not in provider and "Dml" not in provider
                       for provider in ball_providers + person_providers)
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
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    panel_width = 600
    manual_root = (
        Path(args.manual_output_dir) if args.manual else None)
    if args.log:
        log_path = ensure_parent(args.log)
    elif args.manual:
        log_path = ensure_parent(manual_root / "realtime.jsonl")
    else:
        log_path = ensure_parent(Path(args.output).with_suffix(".jsonl"))
    output_path = None
    writer = None
    if not args.manual:
        output_path = ensure_parent(args.output)
        writer = cv2.VideoWriter(
            str(output_path), cv2.VideoWriter_fourcc(*"mp4v"),
            fps, (width + panel_width, max(height, 700)))
        if not writer.isOpened():
            raise SystemExit(f"cannot create {args.output}")

    manual = None
    if args.manual:
        session_path = (
            Path(args.manual_session)
            if args.manual_session else manual_root / "session.json"
        )
        flight_tracker = ManualShuttleTracker(args.video, fps)
        manual = ManualController(
            args.video, args.calibration, fps, width, height, total_frames,
            P, geometry, session_path, manual_root, panel_width,
            flight_tracker=flight_tracker)
        print("manual session:", session_path)
        print("manual exports:", manual_root)
    print("tracking log:", log_path)

    ball_filter = None if args.manual else BallKalman2D()
    players = None if args.manual else PlayerTracker(Hinv)
    ekf3d = None if args.manual else BallEKF3D(P)
    contacts = None if args.manual else OnlineContactDetector(
        Hinv, net_polygon(P, geometry), geometry)
    frame_buffer = deque(maxlen=BUFFER_FRAMES)
    top_trail = deque(maxlen=60)
    side_trail = deque(maxlen=90)
    smooth_uv_trail = FlightSmoother2D(max_points=BUFFER_FRAMES)
    state = "MANUAL" if args.manual else "SEARCHING"
    active_start = None
    completed_fit = None
    last_event = None
    frame_idx = 0
    stream_start = time.perf_counter()
    recent_times = deque(maxlen=30)
    window_name = "realtime badminton tracking"
    ui = {
        "paused": False,
        "step_once": False,
        "seek_frame": None,
        "suppress_trackbar": False,
        "quit": False,
        "last_preview": None,
        "last_context": None,
    }
    progress = FrameProgress(
        total_frames,
        enabled=not args.display and not args.no_progress)

    def reset_tracking_state():
        nonlocal ball_filter, players, ekf3d, contacts
        nonlocal state, active_start, completed_fit, last_event
        frame_buffer.clear()
        top_trail.clear()
        side_trail.clear()
        smooth_uv_trail.clear()
        recent_times.clear()
        if manual is not None:
            state = "MANUAL"
            active_start = None
            completed_fit = None
            last_event = None
            return
        ball_filter = BallKalman2D()
        players = PlayerTracker(Hinv)
        ekf3d = BallEKF3D(P)
        contacts = OnlineContactDetector(
            Hinv, net_polygon(P, geometry), geometry)
        state = "MANUAL" if args.manual else "SEARCHING"
        active_start = None
        completed_fit = None
        last_event = None

    def request_seek(target):
        ui["seek_frame"] = max(0, min(total_frames - 1, int(target)))

    def handle_key(key, displayed_frame):
        if manual is not None:
            manual.handle_key(key)
        if key in (27, ord("q")):
            ui["quit"] = True
        elif key == ord(" "):
            ui["paused"] = not ui["paused"]
        elif key == ord("."):
            ui["paused"] = True
            ui["step_once"] = True
        elif key == ord(","):
            ui["paused"] = True
            request_seek(displayed_frame - 1)

    def initialize_ekf_from_contact(event, current_filtered_uv):
        ekf3d.reset()
        top_trail.clear()
        side_trail.clear()
        anchor = event.get("anchor_xy")
        if anchor is None:
            return
        if event["kind"] == "player":
            z0 = 2.5
        elif event["kind"] == "floor":
            z0 = 0.0
        elif event["kind"] == "net":
            z0 = float((geometry or {}).get("net_height_m", 1.55))
        else:
            return
        ekf3d.initialize(anchor, z0)
        # Replay observations already received after the delayed event.
        replay = [record for record in frame_buffer
                  if record["frame"] >= event["frame"]
                  and record["ball_filtered"] is not None]
        for record in replay:
            ekf3d.predict(dt)
            ekf3d.update(record["ball_filtered"])
        if current_filtered_uv is not None:
            ekf3d.predict(dt)
            ekf3d.update(current_filtered_uv)

    def reset_smooth_trail_from_contact(event):
        smooth_uv_trail.reset(event["frame"], event.get("ball_uv"))
        # Contact events are emitted with a small delay. Replay buffered
        # post-contact filtered points so the new flight trail starts at the
        # actual event frame rather than the confirmation frame.
        for record in frame_buffer:
            if record["frame"] > event["frame"] and \
                    record["ball_filtered"] is not None:
                smooth_uv_trail.add(record["frame"], record["ball_filtered"])

    def finish_segment(start_event, end_event):
        nonlocal completed_fit
        supported = supports_batch_correction(start_event, end_event)
        log.write(json.dumps(jsonable(
            segment_record(
                fps, list(frame_buffer), start_event, end_event,
                "batch_attempted" if supported else "unsupported_contact_pair")
        )) + "\n")
        if supported:
            try:
                completed_fit = batch_correct(
                    calib, P, H, fps, list(frame_buffer),
                    start_event, end_event)
                corrected_xyz = completed_fit[1]["dense_xyz"]
                top_trail.clear()
                side_trail.clear()
                stride = max(1, len(corrected_xyz) // 80)
                for corrected in corrected_xyz[::stride]:
                    top_trail.append(corrected[:2].copy())
                    side_trail.append(corrected.copy())
                summary = {
                    key: value
                    for key, value in completed_fit[1].items()
                    if key not in ("dense_times", "dense_xyz")
                }
                log.write(json.dumps({
                    "type": "flight_summary",
                    "frame_range": [start_event["frame"], end_event["frame"]],
                    **jsonable(summary),
                }) + "\n")
                return True
            except Exception as exc:
                log.write(json.dumps({
                    "type": "flight_summary_error",
                    "frame_range": [start_event["frame"], end_event["frame"]],
                    "start_kind": start_event.get("kind"),
                    "end_kind": end_event.get("kind"),
                    "error": str(exc),
                }) + "\n")
                return False
        return False

    if args.display:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        cv2.resizeWindow(window_name, args.display_width, args.display_height)

        if manual is None:
            def on_progress(position):
                if not ui["suppress_trackbar"]:
                    request_seek(position)

            cv2.createTrackbar(
                "frame", window_name, 0, total_frames - 1, on_progress)
        else:
            def on_mouse(event, x, y, flags, _parameter):
                if event == cv2.EVENT_LBUTTONDOWN:
                    ui["paused"] = True
                manual.handle_mouse(event, x, y, flags)

            cv2.setMouseCallback(window_name, on_mouse)
            print(
                "manual controls: mouse panel, 1/2/3 preview/start/end, "
                "drag projected XYZ handles, "
                "F calculate, S save, N new flight; click/drag pauses")
        seek_help = (
            "drag bottom timeline to seek"
            if manual is not None else "drag trackbar to seek")
        print("controls: SPACE pause/resume, . next frame, , previous frame, "
              f"{seek_help}, Q/ESC quit")

    with open(log_path, "w", encoding="utf-8") as log:
        while True:
            if args.display:
                while ui["paused"] and not ui["step_once"] and \
                        ui["seek_frame"] is None and not ui["quit"]:
                    if manual is not None:
                        requested_seek = manual.take_seek_request()
                        if requested_seek is not None:
                            request_seek(requested_seek)
                            break
                        if manual.redraw_requested and \
                                ui["last_context"] is not None:
                            canvas = manual.compose_frame(
                                **ui["last_context"])
                            scale = min(
                                args.display_width / canvas.shape[1],
                                args.display_height / canvas.shape[0], 1.0)
                            manual.set_display_scale(scale)
                            if scale < 1.0:
                                ui["last_preview"] = cv2.resize(
                                    canvas, None, fx=scale, fy=scale,
                                    interpolation=cv2.INTER_AREA)
                            else:
                                ui["last_preview"] = canvas
                    if ui["last_preview"] is not None:
                        cv2.imshow(window_name, ui["last_preview"])
                    handle_key(cv2.waitKey(30) & 0xFF, max(0, frame_idx - 1))
                if ui["quit"]:
                    break

            if ui["seek_frame"] is not None:
                target = ui["seek_frame"]
                ui["seek_frame"] = None
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                frame_idx = target
                reset_tracking_state()
                stream_start = time.perf_counter() - frame_idx / fps
                log.write(json.dumps({
                    "type": "seek", "frame": frame_idx,
                    "t": frame_idx / fps,
                }) + "\n")

            ok, frame = cap.read()
            if not ok:
                break
            frame_start = time.perf_counter()
            dt = 1.0 / fps

            if manual is not None:
                selected = None
                filtered_uv = None
                predicted_only = False
                player_snapshot = []
                event = None
                pending = False
                xyz = None
                manual.record_frame(frame_idx, selected, filtered_uv)
            else:
                ball_filter.predict(dt)
                detections = ball_detector.detect(frame)
                selected = ball_filter.choose(detections)
                filtered_uv = ball_filter.update(selected)
                predicted_only = (
                    selected is None and filtered_uv is not None)

                players.predict(dt)
                if frame_idx % player_every == 0:
                    player_boxes = person_detector.detect(frame)
                    players.update(player_boxes, player_every * dt)
                player_snapshot = players.snapshot()

                event_uv = None
                if selected is not None:
                    event_uv = np.array(
                        [selected["u"], selected["v"]], float)
                elif ball_filter.active and ball_filter.misses <= 2:
                    event_uv = filtered_uv
                event, pending = contacts.add(
                    frame_idx, event_uv, player_snapshot,
                    ball_filter.last_nis,
                    active_flight=active_start is not None and
                    active_start.get("kind") != "unknown")
                if pending and state in ("SEARCHING", "FLIGHT"):
                    state = "CONTACT_PENDING"

                if ekf3d.active:
                    ekf3d.predict(dt)
                    ekf3d.update(filtered_uv)

                if event is not None:
                    last_event = event
                    log.write(json.dumps(
                        {"type": "contact", **jsonable(event)}) + "\n")
                    corrected_segment = False
                    if active_start is not None and \
                            event["frame"] > active_start["frame"]:
                        corrected_segment = finish_segment(active_start, event)
                    active_start = event
                    reset_smooth_trail_from_contact(event)
                    state = "FLIGHT"
                    if corrected_segment:
                        ekf3d.reset()
                    else:
                        initialize_ekf_from_contact(event, filtered_uv)
                elif state == "CONTACT_PENDING" and not pending:
                    state = "FLIGHT" if active_start else "SEARCHING"

                xyz = None if not ekf3d.active else ekf3d.x[:3].copy()
                if xyz is not None:
                    top_trail.append(xyz[:2].copy())
                    side_trail.append(xyz.copy())
                else:
                    top_trail.append(None)
                    side_trail.append(None)
                if active_start is not None:
                    smooth_uv_trail.add(frame_idx, filtered_uv)

            record = {
                "frame": frame_idx,
                "ball_detection": selected,
                "ball_filtered": None if filtered_uv is None
                else filtered_uv.astype(float).tolist(),
                "players": player_snapshot,
            }
            frame_buffer.append(record)

            elapsed_ms = (time.perf_counter() - frame_start) * 1000
            recent_times.append(elapsed_ms)
            effective_fps = 1000.0 / max(np.mean(recent_times), 1e-6)
            degraded = elapsed_ms > 1000.0 / fps
            timing = {
                    "frame_idx": frame_idx,
                    "elapsed_ms": elapsed_ms,
                    "effective_fps": effective_fps,
                    "degraded": degraded,
                }
            if manual is not None:
                ui["last_context"] = {
                    "frame": frame,
                    "player_snapshot": player_snapshot,
                    "selected": selected,
                    "filtered_uv": filtered_uv,
                    "last_event": last_event,
                    "timing": timing,
                }
                canvas = manual.compose_frame(**ui["last_context"])
            else:
                fit_note = None
                landing_xy = None
                if completed_fit is not None:
                    metrics = completed_fit[1]
                    landing_xyz = metrics.get("landing_xyz_m")
                    if landing_xyz is not None:
                        landing_xy = landing_xyz[:2]
                    if metrics.get("fit_quality") == "sparse":
                        fit_note = (
                            f"SPARSE FIT: "
                            f"{metrics['num_observations']} detections")
                canvas = compose_frame(
                    frame, player_snapshot, selected, filtered_uv,
                    last_event, state, timing, xyz,
                    {
                        "top": list(top_trail),
                        "side": list(side_trail),
                        "smooth_uv": smooth_uv_trail.trail(),
                        "fit_note": fit_note,
                        "landing": landing_xy,
                    },
                    geometry,
                    panel_width)
            if writer is not None:
                writer.write(canvas)

            frame_log = {
                "type": "frame", "frame": frame_idx,
                "t": frame_idx / fps, "state": state,
                "ball_detection": selected,
                "ball_filtered_uv": filtered_uv,
                "ball_predicted_only": predicted_only,
                "ball_nis": (
                    None if ball_filter is None else ball_filter.last_nis),
                "players": player_snapshot,
                "realtime_xyz_low": xyz,
                "ekf3d_nis": None if ekf3d is None else ekf3d.last_nis,
                "processing_ms": elapsed_ms,
                "degraded": degraded,
            }
            log.write(json.dumps(jsonable(frame_log)) + "\n")
            progress.update(frame_idx + 1)

            if args.display:
                scale = min(args.display_width / canvas.shape[1],
                            args.display_height / canvas.shape[0], 1.0)
                if scale < 1.0:
                    preview = cv2.resize(
                        canvas, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_AREA)
                else:
                    preview = canvas
                if manual is not None:
                    manual.set_display_scale(scale)
                ui["last_preview"] = preview
                cv2.imshow(window_name, preview)
                if manual is None:
                    ui["suppress_trackbar"] = True
                    cv2.setTrackbarPos("frame", window_name, frame_idx)
                    ui["suppress_trackbar"] = False
                handle_key(cv2.waitKey(1) & 0xFF, frame_idx)
                if ui["quit"]:
                    break
                if ui["step_once"]:
                    ui["step_once"] = False
            if not args.no_throttle:
                deadline = stream_start + (frame_idx + 1) / fps
                remaining = deadline - time.perf_counter()
                if remaining > 0 and not ui["paused"]:
                    time.sleep(remaining)
            frame_idx += 1

    progress.close()
    if manual is not None:
        manual.close()
    cap.release()
    if writer is not None:
        writer.release()
    if args.display:
        cv2.destroyAllWindows()
    if manual is None:
        print(f"processed {frame_idx} frames -> {output_path}")
    else:
        print(f"processed {frame_idx} frames; manual session -> "
              f"{manual.session.path}")
    print(f"log -> {log_path}")
    if completed_fit is not None:
        metrics = completed_fit[1]
        print("batch correction:",
              f"apex={metrics['apex_m']:.2f}m",
              f"reproj={metrics['reproj_rms_px']:.2f}px",
              f"confidence={metrics['confidence']}")


def main():
    run(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()

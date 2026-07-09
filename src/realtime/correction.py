"""Batch flight correction for completed realtime flights."""
from reconstruct_3d import anchored_fit, trajectory_metrics


SUPPORTED_BATCH_PAIRS = {("player", "floor"), ("net", "floor")}


def build_segment_tracklet(fps, frame_buffer, start_event, end_event):
    segment = []
    for record in frame_buffer:
        if start_event["frame"] <= record["frame"] <= end_event["frame"] \
                and record["ball_detection"] is not None:
            detection = record["ball_detection"]
            segment.append({
                "frame": record["frame"], "t": record["frame"] / fps,
                "u": detection["u"], "v": detection["v"],
                "conf": detection["conf"],
            })
    return {"fps": fps, "tracklet": segment}


def flight_detection_stats(frame_buffer, start_event, end_event):
    """Count accepted detector observations over a contact-to-contact flight."""
    start_frame = int(start_event["frame"])
    end_frame = int(end_event["frame"])
    total_frames = max(0, end_frame - start_frame + 1)
    detected_frames = len({
        int(record["frame"]) for record in frame_buffer
        if start_frame <= int(record["frame"]) <= end_frame
        and record.get("ball_detection") is not None
    })
    detected_frames = min(detected_frames, total_frames)
    missing_frames = max(0, total_frames - detected_frames)
    return {
        "total_flight_frames": total_frames,
        "detected_ball_frames": detected_frames,
        "missing_ball_frames": missing_frames,
        "ball_detection_rate": (
            detected_frames / total_frames if total_frames else 0.0),
    }


def supports_batch_correction(start_event, end_event):
    """Return True for contact pairs supported by the current 3D fitter."""
    return (
        (start_event.get("kind"), end_event.get("kind"))
        in SUPPORTED_BATCH_PAIRS and
        start_event.get("anchor_xy") is not None and
        end_event.get("anchor_xy") is not None
    )


def segment_record(fps, frame_buffer, start_event, end_event,
                   correction=None):
    """Lightweight record for any accepted contact-to-contact segment."""
    tracklet = build_segment_tracklet(fps, frame_buffer, start_event, end_event)
    supported = supports_batch_correction(start_event, end_event)
    return {
        "type": "flight_segment",
        "frame_range": [start_event["frame"], end_event["frame"]],
        "start_kind": start_event.get("kind"),
        "end_kind": end_event.get("kind"),
        "start_anchor_xy": start_event.get("anchor_xy"),
        "end_anchor_xy": end_event.get("anchor_xy"),
        "num_observations": len(tracklet["tracklet"]),
        **flight_detection_stats(
            frame_buffer, start_event, end_event),
        "supported_batch_correction": supported,
        "correction": correction or (
            "batch_supported" if supported else "unsupported_contact_pair"),
    }


def batch_correct(calib, P, H, fps, frame_buffer, start_event, end_event):
    tracklet = build_segment_tracklet(fps, frame_buffer, start_event, end_event)
    contacts = {"contacts": [start_event, end_event]}
    result = anchored_fit(calib, P, H, tracklet, contacts)
    metrics = trajectory_metrics(result, calib.get("court_geometry"))
    metrics.update(flight_detection_stats(
        frame_buffer, start_event, end_event))
    return result, metrics

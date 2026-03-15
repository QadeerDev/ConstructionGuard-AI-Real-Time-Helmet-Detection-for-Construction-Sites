"""
ConstructionGuard-AI — Video Inference Script
============================================
Real-time helmet detection on construction site videos.
Detects: helmet ✅ | head (violation) ❌
Generates: annotated output video + violation report

Author : Muhammad Qadeer | AI/ML Engineer
GitHub : https://github.com/QadeerDev
"""

import cv2
import torch
import argparse
import time
import os
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from ultralytics import YOLO


# ─── Configuration ─────────────────────────────────────────────────────────

CLASS_NAMES = {0: 'helmet', 1: 'head', 2: 'person'}

# Colors: BGR format for OpenCV
COLORS = {
    'helmet': (46, 204, 113),    # Green  — safe ✅
    'head'  : (60,  76,  231),   # Red    — violation ❌
    'person': (219, 152,  52),   # Orange — person 👷
}

CONF_THRESHOLD = 0.40   # Minimum confidence to show detection
IOU_THRESHOLD  = 0.45   # NMS IOU threshold
SKIP_PERSON    = True   # Don't show person class (low accuracy, not our focus)


# ─── Drawing Utilities ─────────────────────────────────────────────────────

def draw_detection(frame, box, cls_id, conf):
    """Draw bounding box + label on frame."""
    cls_name = CLASS_NAMES.get(cls_id, str(cls_id))

    if SKIP_PERSON and cls_name == 'person':
        return

    color          = COLORS.get(cls_name, (255, 255, 255))
    x1, y1, x2, y2 = map(int, box)

    # Bounding box — thicker for visibility
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    # Label
    label          = f"{cls_name} {conf:.2f}"
    font_scale     = 0.75
    font_thickness = 2
    (tw, th), _    = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
    cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw + 6, y1), color, -1)
    cv2.putText(frame, label, (x1 + 3, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), font_thickness)


def draw_mini_chart(frame, per_frame_stats, chart_w=340, chart_h=210):
    """Draw a mini live analytics chart in the bottom-right corner."""
    if len(per_frame_stats) < 2:
        return

    h, w   = frame.shape[:2]
    margin = 15

    x1 = w - chart_w - margin
    y1 = h - chart_h - margin
    x2 = w - margin
    y2 = h - margin

    # Background panel
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 80, 80), 1)

    # Title
    cv2.putText(frame, "LIVE ANALYTICS", (x1 + 8, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    # Chart drawing area
    pad          = 28
    cx1          = x1 + pad
    cy2          = y2 - 40
    cx2          = x2 - 8
    chart_area_w = cx2 - cx1
    chart_area_h = cy2 - (y1 + pad)

    # Last N frames window
    window  = min(len(per_frame_stats), 120)
    recent  = per_frame_stats[-window:]
    helmets = [s['helmet'] for s in recent]
    heads   = [s['head']   for s in recent]
    max_val = max(max(helmets + heads, default=1), 1)

    # Gridlines
    for i in range(3):
        gy = cy2 - int(chart_area_h * (i + 1) / 3)
        cv2.line(frame, (cx1, gy), (cx2, gy), (50, 50, 50), 1)

    # Helmet line (green)
    for i in range(1, len(recent)):
        px1 = cx1 + int((i - 1) / max(len(recent) - 1, 1) * chart_area_w)
        px2 = cx1 + int(i       / max(len(recent) - 1, 1) * chart_area_w)
        py1 = cy2 - int(helmets[i - 1] / max_val * chart_area_h)
        py2 = cy2 - int(helmets[i]     / max_val * chart_area_h)
        cv2.line(frame, (px1, py1), (px2, py2), (46, 204, 113), 2)

    # Violation line (red)
    for i in range(1, len(recent)):
        px1 = cx1 + int((i - 1) / max(len(recent) - 1, 1) * chart_area_w)
        px2 = cx1 + int(i       / max(len(recent) - 1, 1) * chart_area_w)
        py1 = cy2 - int(heads[i - 1] / max_val * chart_area_h)
        py2 = cy2 - int(heads[i]     / max_val * chart_area_h)
        cv2.line(frame, (px1, py1), (px2, py2), (60, 76, 231), 2)

    # Legend
    cv2.rectangle(frame, (x1 + 8,  y2 - 32), (x1 + 18, y2 - 22), (46, 204, 113), -1)
    cv2.putText(frame, "Helmet", (x1 + 22, y2 - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (46, 204, 113), 1)
    cv2.rectangle(frame, (x1 + 90, y2 - 32), (x1 + 100, y2 - 22), (60, 76, 231), -1)
    cv2.putText(frame, "Violation", (x1 + 104, y2 - 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (60, 76, 231), 1)


def draw_dashboard(frame, frame_num, fps, helmet_count, head_count,
                   total_frames, total_helmet, total_head):
    """Draw HUD overlay — counts + cumulative totals + FPS + progress bar."""
    h, w = frame.shape[:2]

    # ── Top dark panel ──────────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # Title
    cv2.putText(frame, "ConstructionGuard-AI", (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (200, 200, 200), 2)

    # Current frame counts — large
    cv2.putText(frame, f"HELMET: {helmet_count}", (14, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (46, 204, 113), 3)
    cv2.putText(frame, f"VIOLATION: {head_count}", (280, 68),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 76, 231), 3)

    # Cumulative totals — top right
    cv2.putText(frame, f"Total Helmets: {total_helmet}", (w - 320, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (46, 204, 113), 1)
    cv2.putText(frame, f"Total Violations: {total_head}", (w - 320, 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 76, 231), 1)

    # FPS + frame counter
    cv2.putText(frame, f"FPS: {fps:.1f}", (w - 320, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)
    cv2.putText(frame, f"{frame_num}/{total_frames}", (w - 160, 82),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1)

    # ── Violation alert banner ──────────────────────────────────────────────
    if head_count > 0:
        alert_overlay = frame.copy()
        cv2.rectangle(alert_overlay, (0, h - 55), (w, h), (0, 0, 160), -1)
        cv2.addWeighted(alert_overlay, 0.75, frame, 0.25, 0, frame)
        cv2.putText(frame,
                    f"WARNING: SAFETY VIOLATION — {head_count} worker(s) without helmet",
                    (14, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)

    # ── Progress bar ────────────────────────────────────────────────────────
    if total_frames > 0:
        progress = int((frame_num / total_frames) * w)
        cv2.rectangle(frame, (0, 88), (w, 93), (40, 40, 40), -1)
        cv2.rectangle(frame, (0, 88), (progress, 93), (46, 204, 113), -1)


# ─── Main Inference Function ───────────────────────────────────────────────

def run_inference(
    model_path: str,
    video_path: str,
    output_path: str = None,
    conf: float = CONF_THRESHOLD,
    iou: float  = IOU_THRESHOLD,
    show: bool  = False,
):
    """
    Run helmet detection on a video file.

    Args:
        model_path  : Path to best.pt weights
        video_path  : Path to input video (.mp4)
        output_path : Path to save output video (auto-generated if None)
        conf        : Confidence threshold (default 0.40)
        iou         : NMS IOU threshold (default 0.45)
        show        : Display video while processing (default False)
    """

    # ── Load model ─────────────────────────────────────────────────────────
    print("=" * 60)
    print("  ConstructionGuard-AI — Helmet Detection Inference")
    print("=" * 60)
    print(f"\n📦 Loading model : {model_path}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model  = YOLO(model_path)
    model.to(device)

    print(f"✅ Model loaded  : YOLOv8s")
    print(f"✅ Device        : {device.upper()}")
    print(f"✅ Conf threshold: {conf}")
    print(f"✅ IOU threshold : {iou}")

    # ── Open video ─────────────────────────────────────────────────────────
    print(f"\n🎬 Input video   : {video_path}")
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps_src      = cap.get(cv2.CAP_PROP_FPS)
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"✅ Resolution    : {width}x{height}")
    print(f"✅ Source FPS    : {fps_src:.1f}")
    print(f"✅ Total frames  : {total_frames}")

    # ── Output video writer ────────────────────────────────────────────────
    if output_path is None:
        stem        = Path(video_path).stem
        output_path = str(Path(video_path).parent / f"{stem}_annotated.mp4")

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps_src, (width, height))
    print(f"\n💾 Output video  : {output_path}")
    print("\n" + "─" * 60)
    print("🚀 Processing...\n")

    # ── Tracking stats ─────────────────────────────────────────────────────
    frame_num        = 0
    total_helmet     = 0
    total_head       = 0
    violation_frames = []
    per_frame_stats  = []
    fps_counter      = 0
    fps_timer        = time.time()
    current_fps      = 0.0

    # ── Process frames ─────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_num   += 1
        fps_counter += 1

        # Update FPS every 30 frames
        if fps_counter >= 30:
            current_fps = fps_counter / (time.time() - fps_timer)
            fps_timer   = time.time()
            fps_counter = 0

        # ── Run YOLO inference ─────────────────────────────────────────────
        results = model.predict(
            frame,
            conf    = conf,
            iou     = iou,
            verbose = False,
            device  = device,
        )[0]

        # ── Parse detections ───────────────────────────────────────────────
        frame_helmet = 0
        frame_head   = 0

        if results.boxes is not None and len(results.boxes) > 0:
            boxes   = results.boxes.xyxy.cpu().numpy()
            cls_ids = results.boxes.cls.cpu().numpy().astype(int)
            confs   = results.boxes.conf.cpu().numpy()

            for box, cls_id, conf_score in zip(boxes, cls_ids, confs):
                cls_name = CLASS_NAMES.get(cls_id, '')
                if cls_name == 'helmet':
                    frame_helmet += 1
                elif cls_name == 'head':
                    frame_head += 1
                draw_detection(frame, box, cls_id, conf_score)

        total_helmet += frame_helmet
        total_head   += frame_head

        if frame_head > 0:
            violation_frames.append(frame_num)

        per_frame_stats.append({
            'frame'  : frame_num,
            'helmet' : frame_helmet,
            'head'   : frame_head,
        })

        # ── Draw HUD + mini live chart ─────────────────────────────────────
        draw_dashboard(frame, frame_num, current_fps,
                       frame_helmet, frame_head, total_frames,
                       total_helmet, total_head)
        draw_mini_chart(frame, per_frame_stats, chart_w=340, chart_h=210)

        # ── Write frame ────────────────────────────────────────────────────
        writer.write(frame)

        if show:
            cv2.imshow('ConstructionGuard-AI', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("\n⚠️  Interrupted by user.")
                break

        # ── Progress print every 100 frames ────────────────────────────────
        if frame_num % 100 == 0 or frame_num == total_frames:
            pct = frame_num / total_frames * 100 if total_frames > 0 else 0
            print(f"  [{pct:5.1f}%] Frame {frame_num:5d}/{total_frames}"
                  f"  |  Helmets: {frame_helmet}  Violations: {frame_head}"
                  f"  |  FPS: {current_fps:.1f}")

    # ── Cleanup ────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    if show:
        cv2.destroyAllWindows()

    # ── Generate Report ────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  📋 DETECTION REPORT — ConstructionGuard-AI")
    print("=" * 60)

    compliance_rate = (
        total_helmet / (total_helmet + total_head) * 100
        if (total_helmet + total_head) > 0 else 0
    )
    violation_rate = 100 - compliance_rate

    print(f"\n  📹 Video           : {Path(video_path).name}")
    print(f"  ⏱️  Total frames    : {frame_num}")
    print(f"  🕐 Duration        : {frame_num / fps_src:.1f}s ({frame_num / fps_src / 60:.1f} min)")
    print(f"\n  ✅ Total helmets detected   : {total_helmet:,}")
    print(f"  ❌ Total violations detected: {total_head:,}")
    print(f"\n  📊 Compliance rate  : {compliance_rate:.1f}%")
    print(f"  ⚠️  Violation rate   : {violation_rate:.1f}%")
    print(f"\n  🚨 Frames with violations: {len(violation_frames):,} / {frame_num:,}"
          f"  ({len(violation_frames)/frame_num*100:.1f}%)")

    if violation_frames:
        print(f"\n  ⏰ First violations at frames: "
              f"{violation_frames[:5]} ...")
        print(f"     (timestamps: "
              f"{[f'{f/fps_src:.1f}s' for f in violation_frames[:5]]} ...)")

    # Safety verdict
    print("\n" + "─" * 60)
    if compliance_rate >= 90:
        print("  🟢 VERDICT: SITE COMPLIANT — Helmet usage > 90%")
    elif compliance_rate >= 70:
        print("  🟡 VERDICT: MODERATE RISK — Helmet usage between 70-90%")
    else:
        print("  🔴 VERDICT: HIGH RISK — Helmet usage below 70%")

    print(f"\n  💾 Annotated video saved to: {output_path}")
    print("=" * 60)

    return {
        'output_path'      : output_path,
        'total_frames'     : frame_num,
        'total_helmet'     : total_helmet,
        'total_head'       : total_head,
        'compliance_rate'  : compliance_rate,
        'violation_frames' : violation_frames,
        'per_frame_stats'  : per_frame_stats,
    }


# ─── CLI Entry Point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="ConstructionGuard-AI — Helmet Detection on Construction Site Videos"
    )
    parser.add_argument('--model',  type=str, required=True,
                        help="Path to best.pt model weights")
    parser.add_argument('--video',  type=str, required=True,
                        help="Path to input video file (.mp4)")
    parser.add_argument('--output', type=str, default=None,
                        help="Path to save annotated output video (optional)")
    parser.add_argument('--conf',   type=float, default=0.40,
                        help="Confidence threshold (default: 0.40)")
    parser.add_argument('--iou',    type=float, default=0.45,
                        help="NMS IOU threshold (default: 0.45)")
    parser.add_argument('--show',   action='store_true',
                        help="Display video while processing")

    args = parser.parse_args()

    run_inference(
        model_path  = args.model,
        video_path  = args.video,
        output_path = args.output,
        conf        = args.conf,
        iou         = args.iou,
        show        = args.show,
    )

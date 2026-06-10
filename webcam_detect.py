"""
webcam_detect.py — Real-time burger detection using YOLOv8 and OpenCV.

Loads a trained YOLOv8 weights file and runs inference on a live webcam feed.
Bounding boxes, confidence scores, FPS, and detection count are overlaid on
each frame. Snapshots of annotated frames can be saved at any time.

Usage:
    python webcam_detect.py --weights best.pt
    python webcam_detect.py --weights best.pt --camera 1 --conf 0.3
    python webcam_detect.py --weights best.pt --show-fps --save-dir my_snaps
    python webcam_detect.py --weights best.pt --iou 0.5 --imgsz 416

Keys during detection:
    q — quit the detector and print session summary
    s — save an annotated snapshot to --save-dir

Exit summary:
    Prints total frames processed and average FPS over the session.
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """Parse and return command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Real-time burger detection via YOLOv8 and OpenCV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--weights",
        default="best.pt",
        help="Path to the trained YOLOv8 .pt weights file.",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Webcam device index (0 = system default, 1 = second camera, …).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum confidence threshold for a detection to be displayed.",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.45,
        help="IoU threshold used during Non-Maximum Suppression (NMS).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (pixels) fed to the model.",
    )
    parser.add_argument(
        "--show-fps",
        action="store_true",
        default=False,
        help="Show rolling FPS counter in the top-left corner of the window.",
    )
    parser.add_argument(
        "--save-dir",
        default="snapshots",
        help="Directory where snapshot images are stored (created if absent).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Overlay helpers
# ---------------------------------------------------------------------------

def _put_text(
    frame,
    text: str,
    origin: tuple,
    color: tuple = (0, 255, 0),
    scale: float = 1.0,
    thickness: int = 2,
) -> None:
    """Draw anti-aliased text with a thin dark shadow for readability."""
    shadow_color = (0, 0, 0)
    shadow_origin = (origin[0] + 1, origin[1] + 1)
    cv2.putText(
        frame,
        text,
        shadow_origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        shadow_color,
        thickness + 1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


# ---------------------------------------------------------------------------
# Core detection loop
# ---------------------------------------------------------------------------

def run_detection(args: argparse.Namespace) -> None:
    """
    Open the webcam and run the YOLOv8 detection loop.

    Parameters
    ----------
    args:
        Parsed CLI arguments from :func:`parse_args`.

    Raises
    ------
    FileNotFoundError
        If the weights file does not exist at the given path.
    RuntimeError
        If the webcam cannot be opened.
    """
    # ------------------------------------------------------------------
    # 1. Validate weights file before touching the camera
    # ------------------------------------------------------------------
    weights_path = os.path.abspath(args.weights)
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}\n"
            "Make sure you have trained the model and the .pt file is accessible.\n"
            "Example: python webcam_detect.py --weights runs/detect/train/weights/best.pt"
        )

    # ------------------------------------------------------------------
    # 2. Ensure snapshot directory exists
    # ------------------------------------------------------------------
    save_dir = os.path.abspath(args.save_dir)
    os.makedirs(save_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # 3. Load YOLOv8 model
    #    GPU is used automatically if available; YOLO falls back to CPU.
    # ------------------------------------------------------------------
    print(f"Loading model: {weights_path}")
    try:
        model = YOLO(weights_path)
    except Exception as exc:
        print(f"[ERROR] Failed to load model: {exc}", file=sys.stderr)
        raise

    print(f"Classes detected by this model: {list(model.names.values())}")

    # ------------------------------------------------------------------
    # 4. Open webcam
    # ------------------------------------------------------------------
    print(f"Opening camera index {args.camera} …")
    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)  # CAP_DSHOW for lower latency on Windows
    if not cap.isOpened():
        # Try without backend hint as a fallback
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera at index {args.camera}.\n"
            "Suggestions:\n"
            "  • Check that the webcam is connected and not in use by another app.\n"
            "  • Try a different index:  --camera 1"
        )

    # Request a reasonable default resolution; the driver may adjust it.
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera opened. Resolution: {actual_w}x{actual_h}")
    print("─" * 50)
    print("  Press  q  to quit")
    print("  Press  s  to save a snapshot")
    print("─" * 50)

    # ------------------------------------------------------------------
    # 5. Detection loop
    # ------------------------------------------------------------------
    frame_times: deque = deque(maxlen=30)   # rolling 30-frame window
    total_frames: int = 0
    fps: float = 0.0

    try:
        while True:
            t0 = time.perf_counter()

            # --- Capture -----------------------------------------------
            ret, frame = cap.read()
            if not ret or frame is None:
                print("[WARNING] Failed to grab frame from camera. Stopping.")
                break

            # --- Inference ---------------------------------------------
            results = model(
                frame,
                conf=args.conf,
                iou=args.iou,
                imgsz=args.imgsz,
                verbose=False,
            )

            # --- Annotate (boxes + labels via Ultralytics) -------------
            annotated = results[0].plot(line_width=2, font_size=10)

            # --- FPS calculation (rolling average) ---------------------
            elapsed = time.perf_counter() - t0
            frame_times.append(elapsed)
            fps = 1.0 / (sum(frame_times) / len(frame_times))

            # --- Overlays ----------------------------------------------
            if args.show_fps:
                _put_text(
                    annotated,
                    f"FPS: {fps:.1f}",
                    origin=(10, 35),
                    color=(0, 255, 0),
                )

            n_det = len(results[0].boxes)
            overlay_y = 75 if args.show_fps else 35
            _put_text(
                annotated,
                f"Burgers: {n_det}",
                origin=(10, overlay_y),
                color=(0, 200, 255),
            )

            # --- Display -----------------------------------------------
            cv2.imshow("Burger Detector", annotated)
            total_frames += 1

            # --- Key handling ------------------------------------------
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("Quit key pressed.")
                break

            elif key == ord("s"):
                snapshot_name = f"snapshot_{int(time.time())}.jpg"
                snapshot_path = os.path.join(save_dir, snapshot_name)
                success = cv2.imwrite(snapshot_path, annotated)
                if success:
                    print(f"Snapshot saved: {snapshot_path}")
                else:
                    print(f"[WARNING] Could not write snapshot to: {snapshot_path}")

    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).")

    finally:
        # ------------------------------------------------------------------
        # 6. Cleanup — always release camera and destroy windows
        # ------------------------------------------------------------------
        cap.release()
        cv2.destroyAllWindows()

        avg_fps = (
            1.0 / (sum(frame_times) / len(frame_times)) if frame_times else 0.0
        )
        print()
        print("=" * 50)
        print("  Session complete")
        print(f"  Total frames processed : {total_frames}")
        print(f"  Average FPS            : {avg_fps:.1f}")
        print("=" * 50)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parsed_args = parse_args()
    run_detection(parsed_args)

#!/usr/bin/env python3
"""
OBS/ Webcam → YOLO → (x,y) coordinates with hotkeys.

Hotkeys (require --show):
  s or SPACE  : toggle start/stop tracking
  q or ESC    : quit

Usage:
  python obs_yolo_coords.py --model yolov8n.pt --show
  python obs_yolo_coords.py --model /path/to/weights.pt --show --ws 8765
  python obs_yolo_coords.py --model yolov8n.pt --show --start_paused
"""

import argparse, json, time, sys, asyncio, threading
import cv2
import numpy as np
from ultralytics import YOLO

# ---------- Optional WebSocket broadcaster ----------
class WSOut:
    def __init__(self, port: int):
        self.port = port
        self.queue = asyncio.Queue()
        self.thread = threading.Thread(target=self._run_loop, daemon=True)
        self.thread.start()

    def _run_loop(self):
        asyncio.run(self._main())

    async def _main(self):
        import websockets
        async def handler(websocket):
            # forward every queued message to this client
            while True:
                msg = await self.queue.get()
                await websocket.send(msg)
        async with websockets.serve(handler, "0.0.0.0", self.port, ping_interval=None):
            await asyncio.Future()  # run forever

    def send(self, obj):
        try:
            msg = json.dumps(obj)
            try:
                self.queue.put_nowait(msg)
            except asyncio.QueueFull:
                _ = self.queue.get_nowait()
                self.queue.put_nowait(msg)
        except Exception:
            pass

# ---------- Helpers ----------
def list_available_cams(max_index=6, backend=None):
    """Quick probe to find a working camera index."""
    candidates = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i, backend) if backend is not None else cv2.VideoCapture(i)
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            candidates.append(i)
        cap.release()
    return candidates

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to YOLO weights (.pt) or a pretrained name (e.g. yolov8n.pt)")
    ap.add_argument("--device", type=int, default=None, help="Camera index for OBS Virtual Camera / webcam")
    ap.add_argument("--backend", type=str, default="AVFOUNDATION", choices=["AVFOUNDATION","ANY"],
                    help="OpenCV backend on macOS; AVFOUNDATION is typical")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence")
    ap.add_argument("--imgsz", type=int, default=640, help="YOLO image size")
    ap.add_argument("--class_ids", type=int, nargs="*", default=None,
                    help="Optional class filter (e.g. --class_ids 0 for person)")
    ap.add_argument("--show", action="store_true", help="Preview window with boxes/IDs and hotkeys")
    ap.add_argument("--ws", type=int, default=None, help="WebSocket port to broadcast JSON (e.g. 8765)")
    ap.add_argument("--fps_limit", type=float, default=0.0, help="Max processing FPS (0 = unlimited)")
    ap.add_argument("--start_paused", action="store_true", help="Start with tracking paused")
    return ap.parse_args()

def draw_paused_banner(img):
    h, w = img.shape[:2]
    overlay = img.copy()
    # translucent black bar
    cv2.rectangle(overlay, (0, 0), (w, 60), (0, 0, 0), -1)
    alpha = 0.5
    img[:] = cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0)
    cv2.putText(img, "PAUSED  (press 's' or SPACE to start)", (12, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

def draw_hint_banner(img, tracking_on):
    h, w = img.shape[:2]
    bar = img.copy()
    cv2.rectangle(bar, (0, h - 34), (w, h), (0, 0, 0), -1)
    img[:] = cv2.addWeighted(bar, 0.35, img, 0.65, 0)
    msg = "Tracking: ON  |  's'/SPACE=toggle, 'q'/ESC=quit" if tracking_on else \
          "Tracking: OFF |  's'/SPACE=toggle, 'q'/ESC=quit"
    cv2.putText(img, msg, (12, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

def main():
    args = parse_args()

    backend = cv2.CAP_AVFOUNDATION if args.backend == "AVFOUNDATION" else 0

    # Find device if not provided
    cam_index = args.device
    if cam_index is None:
        cams = list_available_cams(6, backend)
        if not cams:
            print("ERROR: No camera found. If using OBS, Start Virtual Camera.", file=sys.stderr)
            sys.exit(1)
        cam_index = cams[0]
        print(f"[info] Using camera index {cam_index}", file=sys.stderr)

    cap = cv2.VideoCapture(cam_index, backend)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        print(f"ERROR: Could not open camera index {cam_index}", file=sys.stderr)
        sys.exit(1)

    model = YOLO(args.model)
    ws = WSOut(args.ws) if args.ws else None

    last_time = 0.0
    frame_id = 0
    tracking_enabled = not args.start_paused

    # If --show, create window upfront (helps key focus)
    if args.show:
        cv2.namedWindow("OBS→YOLO", cv2.WINDOW_NORMAL)

    while True:
        ok, frame = cap.read()
        if not ok or frame is None:
            time.sleep(0.005)
            continue

        now = time.time()

        # Throttle (applies only when tracking is ON)
        if tracking_enabled and args.fps_limit > 0:
            min_dt = 1.0 / args.fps_limit
            if now - last_time < min_dt:
                # still show frame + hotkeys
                if args.show:
                    draw_hint_banner(frame, tracking_enabled)
                    cv2.imshow("OBS→YOLO", frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord('q')):  # ESC or q
                        break
                    if key in (ord('s'), 32):   # s or SPACE
                        tracking_enabled = not tracking_enabled
                continue
            last_time = now

        coords = []

        if tracking_enabled:
            # YOLO inference
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                verbose=False,
                classes=args.class_ids
            )
            det = results[0]

            if det.boxes is not None and len(det.boxes) > 0:
                xyxy = det.boxes.xyxy.cpu().numpy()
                confs = det.boxes.conf.cpu().numpy()
                cls   = det.boxes.cls.cpu().numpy() if det.boxes.cls is not None else np.zeros(len(xyxy))

                for i, (x1, y1, x2, y2) in enumerate(xyxy):
                    cx = float((x1 + x2) / 2.0)
                    cy = float((y1 + y2) / 2.0)
                    coords.append({
                        "x": cx,
                        "y": cy,
                        "w": float(x2 - x1),
                        "h": float(y2 - y1),
                        "conf": float(confs[i]),
                        "cls": int(cls[i]),
                    })

                    if args.show:
                        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0,255,0), 2)
                        cv2.circle(frame, (int(cx), int(cy)), 3, (255,0,0), -1)

            # Emit only when tracking is ON
            payload = {
                "ts": now,
                "frame_id": frame_id,
                "detections": coords
            }
            print(json.dumps(payload), flush=True)
            if ws:
                ws.send(payload)

            frame_id += 1
        else:
            # Tracking paused: draw banner, no output
            if args.show:
                draw_paused_banner(frame)

        # Show preview + handle hotkeys
        if args.show:
            draw_hint_banner(frame, tracking_enabled)
            cv2.imshow("OBS→YOLO", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord('q')):  # ESC or q
                break
            if key in (ord('s'), 32):   # s or SPACE
                tracking_enabled = not tracking_enabled

    cap.release()
    if args.show:
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

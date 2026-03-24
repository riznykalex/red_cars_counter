"""
Red car counter - screen overlay for any traffic camera stream.

HOW IT WORKS
  1. Capture screen -> YOLO detects cars -> IoU tracker assigns stable IDs
  2. Check if car bbox centre falls inside a configured counting zone
  3. Crop bbox, gamma-brighten, convert to HSV
  4. Red pixels must dominate AND cover >= MIN_RED_FRAC -> red car confirmed
  5. Must stay red for RED_STREAK_FRAMES in a row -> counted once + flash
  6. Dead tracks purged automatically

ZONES (config.json)
  On first run an interactive setup wizard launches:
    - Click two corners to draw a rectangle zone on the live screen
    - SPACE  = confirm zone (terminal asks for min car height %)
    - ENTER  = done, start counting
    - ESC    = cancel current in-progress zone
  Config saved as config.json next to the script and reused on next run.
  To reconfigure: delete config.json or use --setup flag.

INSTALL
  pip install opencv-python numpy PyQt5 mss onnxruntime

RUN
  python red_car_counter.py               # uses saved config or runs setup
  python red_car_counter.py --setup       # force reconfigure zones
  python red_car_counter.py --no-browser
  python red_car_counter.py --url <url>

QUIT  Q or Esc
"""

import argparse, json, sys, time, urllib.request, webbrowser
from pathlib import Path

import cv2, mss, numpy as np, onnxruntime as ort
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import QApplication, QLabel

# ---------------------------------------------------------------------------
# Tuning constants
# ---------------------------------------------------------------------------
STREAM_URL        = "https://www.youtube.com/watch?v=1xl0hX-nF2E"
MIN_RED_FRAC      = 0.15   # red pixels / inner-crop pixels
RED_STREAK_FRAMES = 3      # consecutive red frames before counting
FLASH_SECONDS     = 0.35
MIN_BOX_AREA      = 0.004  # min bbox area fraction of screen (removes tiny dots)
LAMP_MIN_SAT      = 200    # neon LED taillight saturation floor
LAMP_MIN_VAL      = 245    # neon LED taillight value floor

ONNX_PATH   = Path(__file__).resolve().parent / "yolo11n.onnx"
CONFIG_PATH = Path(__file__).resolve().parent / "config.json"
ONNX_URLS   = [
    "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.onnx",
    "https://huggingface.co/ultralytics/yolo11n/resolve/main/yolo11n.onnx",
]
CAR_CLASS  = 2
INPUT_SIZE = 640


# ---------------------------------------------------------------------------
# Zone config
# ---------------------------------------------------------------------------

def load_zones():
    """Load zones from config.json.
    Each zone dict: {x1, y1, x2, y2, min_box_height}
    min_box_height = fraction of screen height (e.g. 0.05 = 5%)
    """
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text()).get("zones", [])
    return []


def save_zones(zones):
    CONFIG_PATH.write_text(json.dumps({"zones": zones}, indent=2))
    print(f"Config saved -> {CONFIG_PATH}")


def run_setup_wizard(screen_w, screen_h):
    """Full-screen OpenCV UI for defining counting zones.
    Returns list of zone dicts ready to use.
    """
    sct = mss.mss()
    mon = {"top": 0, "left": 0, "width": screen_w, "height": screen_h}
    bg  = cv2.cvtColor(np.array(sct.grab(mon)), cv2.COLOR_BGRA2BGR)

    zones  = []
    clicks = []
    COLORS = [(0,255,0), (0,200,255), (255,100,0), (180,0,255)]

    def redraw():
        img = bg.copy()
        for i, z in enumerate(zones):
            c = COLORS[i % len(COLORS)]
            cv2.rectangle(img, (z["x1"], z["y1"]), (z["x2"], z["y2"]), c, 2)
            cv2.putText(img, f"Zone {i+1}  min {int(z['min_box_height']*100)}% h",
                        (z["x1"]+6, z["y1"]+26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, c, 2)
        if len(clicks) == 1:
            cv2.circle(img, clicks[0], 7, (0,255,255), -1)
        elif len(clicks) == 2:
            cv2.rectangle(img, clicks[0], clicks[1], (0,255,255), 2)
        for i, line in enumerate([
            "SETUP: click 2 corners to draw a counting zone",
            "SPACE = confirm zone | ENTER = finish | ESC = cancel current",
            f"Zones ready: {len(zones)}",
        ]):
            y = 38 + i*30
            cv2.putText(img, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0,0,0), 3)
            cv2.putText(img, line, (18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,255,255), 1)
        cv2.imshow("Setup", img)

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
            clicks.append((x, y))
            redraw()

    cv2.namedWindow("Setup", cv2.WND_PROP_FULLSCREEN)
    cv2.setWindowProperty("Setup", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.setMouseCallback("Setup", on_mouse)
    redraw()

    while True:
        key = cv2.waitKey(30) & 0xFF
        if key == ord(' ') and len(clicks) == 2:
            x1 = min(clicks[0][0], clicks[1][0])
            y1 = min(clicks[0][1], clicks[1][1])
            x2 = max(clicks[0][0], clicks[1][0])
            y2 = max(clicks[0][1], clicks[1][1])
            print(f"\nZone {len(zones)+1}: ({x1},{y1}) -> ({x2},{y2})")
            try:
                pct = float(input(
                    "Min car height % for this zone\n"
                    "  oncoming/far traffic = 5,  nearby traffic = 10: "
                ).strip() or "7")
            except Exception:
                pct = 7.0
            zones.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2,
                          "min_box_height": round(pct / 100, 3)})
            clicks.clear()
            redraw()
        elif key == 13:   # ENTER
            break
        elif key == 27:   # ESC
            clicks.clear()
            redraw()

    cv2.destroyAllWindows()

    if not zones:
        print("No zones defined - using full screen with 7% height filter.")
        zones = [{"x1": 0, "y1": 0, "x2": screen_w, "y2": screen_h,
                  "min_box_height": 0.07}]
    return zones


# ---------------------------------------------------------------------------
# Colour detection
# ---------------------------------------------------------------------------

def _red_mask(hsv):
    """Full red spectrum: bright cherry to dark maroon/burgundy.
    Hue wraps around 0 in OpenCV (0-180 scale), so two ranges are needed.
    Low saturation floor is intentional - dominance check prevents gray hits.
    """
    vivid = cv2.bitwise_or(
        cv2.inRange(hsv, (0,   30, 30), (10,  255, 255)),
        cv2.inRange(hsv, (170, 30, 30), (180, 255, 255)),
    )
    dark = cv2.bitwise_or(
        cv2.inRange(hsv, (0,   20, 15), (12,  255, 160)),
        cv2.inRange(hsv, (168, 20, 15), (180, 255, 160)),
    )
    return cv2.bitwise_or(vivid, dark)


def _strip_lamps(hsv, mask):
    """Remove taillight false positives.
    Case A: neon-bright LEDs - very high S and V.
    Case B: white/silver body - blank bottom 28% where tail lights sit.
    """
    h, s, v = cv2.split(hsv)
    is_red  = (h <= 12) | (h >= 168)
    is_lamp = is_red & (s >= LAMP_MIN_SAT) & (v >= LAMP_MIN_VAL)
    mask    = cv2.bitwise_and(mask, ~(is_lamp.astype(np.uint8) * 255))
    if np.median(s) < 30 and np.median(v) > 180:
        mask[int(mask.shape[0] * 0.72):, :] = 0
    return mask


def _dominant_hue(hsv):
    """Return the name of the most common colour family in this crop."""
    h, s, v = cv2.split(hsv)
    coloured = (s >= 25) & (v >= 20)
    if not coloured.any():
        return "achromatic"
    hc = h[coloured].astype(np.int32)
    buckets = {
        "red":     ((hc <= 10) | (hc >= 170)).sum(),
        "yellow":  ((hc > 10)  & (hc <= 35)).sum(),
        "green":   ((hc > 35)  & (hc <= 85)).sum(),
        "cyan":    ((hc > 85)  & (hc <= 100)).sum(),
        "blue":    ((hc > 100) & (hc <= 135)).sum(),
        "magenta": ((hc > 135) & (hc < 170)).sum(),
    }
    return max(buckets, key=buckets.__getitem__)


# Gamma LUT - built once at import (g=0.55 lifts shadows, preserves highlights)
_GAMMA_LUT = ((np.arange(256, dtype=np.float32) / 255.0) ** 0.55 * 255.0
              ).clip(0, 255).astype(np.uint8)


def is_red_car(frame, x1, y1, x2, y2):
    """True when the bbox crop is dominated by red paint."""
    fh, fw = frame.shape[:2]
    x1, y1, x2, y2 = max(0,x1), max(0,y1), min(fw,x2), min(fh,y2)
    ih, iw = y2-y1, x2-x1
    ins  = 0.07
    crop = frame[
        y1 + int(ih*ins) : y2 - int(ih*ins),
        x1 + int(iw*ins) : x2 - int(iw*ins),
    ]
    if crop.size == 0:
        return False

    crop = cv2.LUT(crop, _GAMMA_LUT)
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = _red_mask(hsv)
    mask = _strip_lamps(hsv, mask)
    mask = cv2.medianBlur(mask, 3)

    # Large bboxes have more non-red surface (glass, grille) so accept lower bar
    threshold = MIN_RED_FRAC * (0.6 if (ih * iw) / (fh * fw) > 0.04 else 1.0)
    red_frac  = np.count_nonzero(mask) / (crop.shape[0] * crop.shape[1])
    return red_frac >= threshold and _dominant_hue(hsv) == "red"


# ---------------------------------------------------------------------------
# YOLO helpers
# ---------------------------------------------------------------------------

def _ensure_onnx():
    if ONNX_PATH.is_file() and ONNX_PATH.stat().st_size > 500_000:
        return
    ONNX_PATH.unlink(missing_ok=True)
    for url in ONNX_URLS:
        try:
            print("Downloading yolo11n.onnx (~11 MB, one-time)...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                ONNX_PATH.write_bytes(r.read())
            if ONNX_PATH.stat().st_size > 500_000:
                return
        except Exception as e:
            print(f"  failed ({e}), trying next...")
        ONNX_PATH.unlink(missing_ok=True)
    raise RuntimeError("Could not download ONNX model.")


def _letterbox(img, size=INPUT_SIZE):
    h0, w0 = img.shape[:2]
    r  = min(size/h0, size/w0)
    nw, nh = int(round(w0*r)), int(round(h0*r))
    pad_x, pad_y = (size-nw)//2, (size-nh)//2
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[pad_y:pad_y+nh, pad_x:pad_x+nw] = cv2.resize(img, (nw, nh))
    blob = canvas.astype(np.float32) / 255.0
    blob = blob.transpose(2, 0, 1)[np.newaxis]
    return blob, (r, pad_x, pad_y, w0, h0)


def _detections(raw, meta, conf=0.28, iou_thr=0.5):
    """Run NMS, return (N,4) xyxy boxes in original-image coords."""
    pred = np.squeeze(raw)
    if pred.shape[0] in (80, 84, 85) and pred.shape[1] > pred.shape[0]:
        pred = pred.T
    scores  = pred[:, 4:].max(axis=1)
    classes = pred[:, 4:].argmax(axis=1)
    keep    = (scores >= conf) & (classes == CAR_CLASS)
    pred, scores = pred[keep], scores[keep]
    if len(pred) == 0:
        return np.zeros((0, 4))

    r, px, py, w0, h0 = meta
    x, y, w, h = pred[:,0], pred[:,1], pred[:,2], pred[:,3]
    boxes = np.stack([(x-w/2-px)/r, (y-h/2-py)/r,
                      (x+w/2-px)/r, (y+h/2-py)/r], axis=1)
    boxes = np.clip(boxes, [0,0,0,0], [w0,h0,w0,h0])

    x1, y1, x2, y2 = boxes.T
    areas = (x2-x1) * (y2-y1)
    order = scores.argsort()[::-1]
    final = []
    while order.size:
        i = order[0]; final.append(i)
        if order.size == 1: break
        rest  = order[1:]
        inter = (np.minimum(x2[i],x2[rest]) - np.maximum(x1[i],x1[rest])).clip(0) * \
                (np.minimum(y2[i],y2[rest]) - np.maximum(y1[i],y1[rest])).clip(0)
        order = rest[inter / (areas[i] + areas[rest] - inter + 1e-6) <= iou_thr]
    return boxes[final]


# ---------------------------------------------------------------------------
# IoU Tracker
# ---------------------------------------------------------------------------

class Tracker:
    IOU_MATCH  = 0.20
    MAX_MISSED = 15

    def __init__(self):
        self._tracks = {}
        self._missed = {}
        self._next_id = 1
        self.purged = []

    @staticmethod
    def _iou(a, b):
        ix1, iy1 = max(a[0],b[0]), max(a[1],b[1])
        ix2, iy2 = min(a[2],b[2]), min(a[3],b[3])
        inter = max(0, ix2-ix1) * max(0, iy2-iy1)
        if inter == 0: return 0.0
        return inter / ((a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter + 1e-6)

    def update(self, dets):
        self.purged = []
        pairs = sorted(
            [(self._iou(tb, d), tid, di)
             for tid, tb in self._tracks.items()
             for di, d in enumerate(dets)
             if self._iou(tb, d) >= self.IOU_MATCH],
            reverse=True
        )
        used_t, used_d, matched = set(), set(), {}
        for _, tid, di in pairs:
            if tid in used_t or di in used_d: continue
            used_t.add(tid); used_d.add(di)
            matched[di] = tid
            self._tracks[tid] = dets[di].copy()
            self._missed[tid] = 0

        for di, d in enumerate(dets):
            if di not in matched:
                matched[di] = self._next_id
                self._tracks[self._next_id] = d.copy()
                self._missed[self._next_id] = 0
                self._next_id += 1

        active = set(matched.values())
        for tid in list(self._tracks):
            if tid not in active:
                self._missed[tid] = self._missed.get(tid, 0) + 1
                if self._missed[tid] > self.MAX_MISSED:
                    del self._tracks[tid], self._missed[tid]
                    self.purged.append(tid)

        return [(dets[di], matched[di]) for di in sorted(matched)]


# ---------------------------------------------------------------------------
# Screen overlay
# ---------------------------------------------------------------------------

class Overlay(QLabel):

    def __init__(self, zones):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground)

        geo = QApplication.instance().primaryScreen().geometry()
        self.W, self.H = geo.width(), geo.height()
        self.setGeometry(0, 0, self.W, self.H)
        self.showFullScreen()
        self.setFocusPolicy(Qt.StrongFocus)

        self._zones = zones

        _ensure_onnx()
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session  = ort.InferenceSession(str(ONNX_PATH), opts,
                                              providers=["CPUExecutionProvider"])
        self._inp_name = self._session.get_inputs()[0].name

        self._sct     = mss.mss()
        self._mon     = {"top": 0, "left": 0, "width": self.W, "height": self.H}
        self._tracker = Tracker()

        self._count   = 0
        self._counted = set()
        self._streak  = {}
        self._flashes = []

        QTimer(self, timeout=self._tick, interval=33).start()

    def _grab(self):
        return cv2.cvtColor(np.array(self._sct.grab(self._mon)), cv2.COLOR_BGRA2BGR)

    def _zone_for(self, x1, y1, x2, y2):
        """Return the zone whose rect contains the bbox centre, or None."""
        cx, cy = (x1+x2)//2, (y1+y2)//2
        for z in self._zones:
            if z["x1"] <= cx <= z["x2"] and z["y1"] <= cy <= z["y2"]:
                return z
        return None

    def _is_big_enough(self, x1, y1, x2, y2, zone):
        bh, bw = y2-y1, x2-x1
        return (bh >= self.H * zone["min_box_height"] and
                bh * bw >= self.H * self.W * MIN_BOX_AREA)

    def _draw_flash(self, overlay, x1, y1, x2, y2, alpha):
        x1,y1 = max(0,x1), max(0,y1);  x2,y2 = min(self.W,x2), min(self.H,y2)
        if x2 <= x1 or y2 <= y1: return
        roi = overlay[y1:y2, x1:x2].astype(np.float32)
        a   = float(np.clip(alpha, 0, 1))
        roi[:,:,:3] = roi[:,:,:3] * (1-a) + 255*a
        roi[:,:, 3] = 255
        overlay[y1:y2, x1:x2] = roi.clip(0, 255).astype(np.uint8)

    def _tick(self):
        frame   = self._grab()
        overlay = np.zeros((self.H, self.W, 4), dtype=np.uint8)
        now     = time.time()

        blob, meta = _letterbox(frame)
        raw   = self._session.run(None, {self._inp_name: blob})[0]
        dets  = _detections(raw, meta)
        items = self._tracker.update(dets)

        for tid in self._tracker.purged:
            self._streak.pop(tid, None)
            self._counted.discard(tid)

        seen = {tid for _, tid in items}

        for box, tid in items:
            x1, y1, x2, y2 = map(int, box)
            zone = self._zone_for(x1, y1, x2, y2)
            if zone is None or not self._is_big_enough(x1, y1, x2, y2, zone):
                self._streak[tid] = 0
                continue

            if is_red_car(frame, x1, y1, x2, y2):
                self._streak[tid] = self._streak.get(tid, 0) + 1
            else:
                self._streak[tid] = 0

            if tid not in self._counted and self._streak.get(tid, 0) >= RED_STREAK_FRAMES:
                self._counted.add(tid)
                self._count += 1
                self._flashes.append((now, x1, y1, x2, y2))

        for tid in list(self._streak):
            if tid not in seen:
                self._streak[tid] = 0

        self._flashes = [f for f in self._flashes if now - f[0] < FLASH_SECONDS * 1.2]
        for t0, x1, y1, x2, y2 in self._flashes:
            u = (now - t0) / FLASH_SECONDS
            if u < 1.0:
                self._draw_flash(overlay, x1, y1, x2, y2, (1-u)**2)

        for z in self._zones:
            cv2.rectangle(overlay,
                          (z["x1"], z["y1"]), (z["x2"], z["y2"]),
                          (80, 80, 80, 100), 1)

        cv2.rectangle(overlay, (10,10), (310,55), (0,0,0,200), -1)
        cv2.putText(overlay, f"Red cars: {self._count}", (20, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 220, 255), 2)

        rgba = np.ascontiguousarray(cv2.cvtColor(overlay, cv2.COLOR_BGRA2RGBA))
        qimg = QImage(rgba.data, self.W, self.H, rgba.strides[0], QImage.Format_RGBA8888)
        self.setPixmap(QPixmap.fromImage(qimg.copy()))

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key_Q, Qt.Key_Escape):
            QApplication.quit()
        super().keyPressEvent(event)


# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--url",   default=STREAM_URL)
    p.add_argument("--setup", action="store_true", help="Force zone reconfiguration")
    a = p.parse_args()

    app = QApplication(sys.argv)
    geo = app.primaryScreen().geometry()
    W, H = geo.width(), geo.height()

    zones = [] if a.setup else load_zones()

    if not zones:
        print("\n=== Zone Setup ===")
        print("Draw counting zones on the screen, then press ENTER to start.\n")
        zones = run_setup_wizard(W, H)
        save_zones(zones)

    print(f"Loaded {len(zones)} zone(s):")
    for i, z in enumerate(zones):
        print(f"  Zone {i+1}: ({z['x1']},{z['y1']})->({z['x2']},{z['y2']})"
              f"  min_height={int(z['min_box_height']*100)}%")

    if not a.no_browser:
        webbrowser.open(a.url, new=1)

    _win = Overlay(zones)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

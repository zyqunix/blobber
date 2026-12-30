import os
import cv2
import numpy as np
import tkinter as tk
from tkinter import ttk, filedialog, colorchooser, simpledialog
from PIL import Image, ImageTk, ImageDraw, ImageFont
import shutil
import subprocess
import random
import json
import time


PRESETS_PATH = os.path.expanduser("~/.blob_tracker_presets.json")
WORD_TIME_BUCKET_S = 1
WORD_POS_BUCKET_PX = 50
YOLO_MODEL_NAME = "yolo26x.pt"
YOLO_CACHE_KEY_DIV = 20
YOLO_CACHE_MAX = 500
YOLO_CROP_PAD = 40
YOLO_MIN_CROP = 320
TRACK_CUSTOM_HUE_TOL = 15

BUILTIN_WORDS = [
    "apple", "river", "mountain", "cloud", "forest", "ocean", "desert", "island",
    "thunder", "crystal", "shadow", "mirror", "lantern", "compass", "feather", "anchor",
    "harbor", "meadow", "canyon", "glacier", "volcano", "meteor", "planet", "comet",
    "spectrum", "emerald", "sapphire", "obsidian", "topaz", "ruby", "silver", "amber",
    "falcon", "rooster", "dragon", "phoenix", "griffin", "unicorn", "serpent", "tiger",
    "winter", "summer", "autumn", "spring", "morning", "evening", "twilight", "midnight",
    "whisper", "silence", "echo", "melody", "harmony", "rhythm", "chorus", "ballad",
    "velvet", "silk", "cotton", "linen", "canvas", "parchment", "paper", "stone",
    "hollow", "cavern", "tunnel", "bridge", "tower", "castle", "palace", "temple",
    "garden", "orchard", "vineyard", "pasture", "valley", "plateau", "cliff", "ridge",
    "beacon", "signal", "compass", "voyage", "journey", "passage", "crossing", "frontier",
]

BAD_SHAPES = {"horizontal bar", "vertical bar", "thin shape"}


def load_presets():
    if os.path.exists(PRESETS_PATH):
        try:
            with open(PRESETS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
    return {}


def save_presets(presets):
    try:
        with open(PRESETS_PATH, "w", encoding="utf-8") as f:
            json.dump(presets, f, indent=2)
    except Exception:
        pass


def list_fonts():
    dirs = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
        os.path.expanduser("~/.local/share/fonts"),
        "/Library/Fonts",
        "/System/Library/Fonts",
        r"C:\Windows\Fonts",
    ]
    fonts = []
    seen = set()
    for d in dirs:
        if os.path.isdir(d):
            for root, _, files in os.walk(d):
                for fn in files:
                    low = fn.lower()
                    if low.endswith((".ttf", ".ttc", ".otf")):
                        p = os.path.join(root, fn)
                        rp = os.path.realpath(p)
                        if rp in seen:
                            continue
                        seen.add(rp)
                        fonts.append(p)
    fonts.sort(key=lambda p: os.path.basename(p).lower())
    return fonts


def find_font():
    candidates = []
    if os.name == "nt":
        candidates += [
            r"C:\Windows\Fonts\msmincho.ttc",
            r"C:\Windows\Fonts\msmincho.ttf",
            r"C:\Windows\Fonts\MSMincho.ttc",
        ]
    candidates += [
        "/System/Library/Fonts/MS Mincho.ttc",
        "/Library/Fonts/MS Mincho.ttc",
        "/usr/share/fonts/truetype/msttcorefonts/msmincho.ttc",
        "/usr/share/fonts/msmincho.ttc",
    ]
    for c in candidates:
        if os.path.exists(c):
            return c
    search_dirs = [
        "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
        os.path.expanduser("~/.local/share/fonts"),
        "/Library/Fonts",
        "/System/Library/Fonts",
    ]
    for d in search_dirs:
        if os.path.isdir(d):
            for root, _, files in os.walk(d):
                for fn in files:
                    low = fn.lower()
                    if "msmincho" in low and low.endswith((".ttc", ".ttf", ".otf")):
                        return os.path.join(root, fn)
    fallbacks = [
        r"C:\Windows\Fonts\arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
        "./MSMINCHO.ttf",
    ]
    for c in fallbacks:
        if os.path.exists(c):
            return c
    return None


class BlobTracker:
    def __init__(self, root):
        self.root = root
        self.root.title("blobber")
        self.root.geometry("1920x1080")

        self.cap = None
        self.is_video = False
        self.playing = False
        self.original_frame = None
        self.processed_frame = None
        self.current_path = None
        self.fps = 30.0
        self.after_id = None
        self.color_rgb = (255, 255, 255)
        self.font_path = find_font()
        self._font_cache = {}
        self.all_fonts = []
        self.font_var = None
        self.font_combo = None
        self.track_color = "white"
        self.track_var = None
        self.track_combo = None
        self.track_custom_rgb = (255, 165, 0)
        self.track_custom_hue = 15
        self._prev_track_color = "white"
        self.adaptive_var = None
        self.motion_var = None
        self.show_lines_var = None
        self.uniform_font_var = None
        self.object_detect_var = None
        self.yolo_model_var = None
        self.yolo_model_combo = None
        self._yolo_model_name = "yolo26x.pt"
        self.motion_prev = None
        self.word_list = []
        self.preset_var = None
        self.preset_combo = None
        self._suppress_reprocess = False
        self._current_time_seconds = None
        self._yolo_model = None
        self._yolo_failed = False
        self._yolo_cache = {}

        self.v_threshold = None
        self.v_max_boxes = None
        self.v_line_width = None
        self.v_detect_size = None
        self.v_font_scale = None
        self.v_motion_threshold = None
        self.v_merge_dist = None

        self.build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def _maybe_reprocess(self):
        if not self._suppress_reprocess:
            self.reprocess()

    def add_slider(self, parent, label, default, lo, hi, fmt="%.0f", length=150):
        var = tk.DoubleVar(value=default)
        lbl = tk.StringVar(value=fmt % default)

        def upd(*a, v=var, l=lbl, f=fmt):
            l.set(f % v.get())

        var.trace_add("write", upd)
        frame = ttk.Frame(parent)
        frame.pack(side=tk.LEFT, padx=8)
        ttk.Label(frame, text=label).pack(side=tk.TOP, anchor=tk.W)
        row = ttk.Frame(frame)
        row.pack(side=tk.TOP)
        ttk.Scale(
            row,
            from_=lo,
            to=hi,
            variable=var,
            orient=tk.HORIZONTAL,
            length=length,
            command=lambda _: self._maybe_reprocess(),
        ).pack(side=tk.LEFT)
        ttk.Label(row, textvariable=lbl, width=5).pack(side=tk.LEFT, padx=(4, 0))
        return var

    def build_ui(self):
        top = ttk.Frame(self.root, padding=8)
        top.pack(side=tk.TOP, fill=tk.X)

        ttk.Button(top, text="load file", command=self.load_file).pack(side=tk.LEFT)
        ttk.Button(top, text="reset", command=self.reset).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="colour", command=self.pick_color).pack(side=tk.LEFT, padx=4)
        self.play_btn = ttk.Button(top, text="play", command=self.toggle_play, state=tk.DISABLED)
        self.play_btn.pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="export", command=self.export).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="word list", command=self.load_word_list).pack(side=tk.LEFT, padx=4)

        self.adaptive_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="adaptive max boxes", variable=self.adaptive_var,
                        command=self._maybe_reprocess).pack(side=tk.LEFT, padx=(16, 0))

        self.motion_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="moving pixels only", variable=self.motion_var,
                        command=self._maybe_reprocess).pack(side=tk.LEFT, padx=(8, 0))

        self.show_lines_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="show lines", variable=self.show_lines_var,
                        command=self._maybe_reprocess).pack(side=tk.LEFT, padx=(8, 0))

        self.uniform_font_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="uniform font size", variable=self.uniform_font_var,
                        command=self._maybe_reprocess).pack(side=tk.LEFT, padx=(8, 0))

        self.object_detect_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="object detection", variable=self.object_detect_var,
                        command=self._on_object_detect_toggle).pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(top, text="yolo:").pack(side=tk.LEFT, padx=(8, 2))
        self.yolo_model_var = tk.StringVar(value="yolo26x.pt")
        self.yolo_model_combo = ttk.Combobox(
            top, textvariable=self.yolo_model_var, state="readonly", width=12,
            values=["yolo26x.pt"],
        )
        self.yolo_model_combo.pack(side=tk.LEFT)
        self.yolo_model_combo.bind("<<ComboboxSelected>>", self.on_yolo_model_change)

        mid = ttk.Frame(self.root, padding=(8, 4, 8, 0))
        mid.pack(side=tk.TOP, fill=tk.X)

        ttk.Label(mid, text="preset:").pack(side=tk.LEFT, padx=(0, 4))
        self.preset_var = tk.StringVar()
        self.preset_combo = ttk.Combobox(mid, textvariable=self.preset_var,
                                         state="readonly", width=20)
        self.preset_combo.pack(side=tk.LEFT)
        self.preset_combo.bind("<<ComboboxSelected>>", self.on_preset_selected)
        ttk.Button(mid, text="save", command=self.save_preset).pack(side=tk.LEFT, padx=2)
        ttk.Button(mid, text="delete", command=self.delete_preset).pack(side=tk.LEFT, padx=2)
        self.refresh_preset_list()

        ttk.Label(mid, text="track:").pack(side=tk.LEFT, padx=(16, 4))
        self.track_var = tk.StringVar(value="white")
        self.track_combo = ttk.Combobox(
            mid, textvariable=self.track_var, state="readonly", width=12,
            values=["white", "black", "red", "orange", "yellow", "green",
                    "cyan", "blue", "purple", "magenta", "custom"],
        )
        self.track_combo.pack(side=tk.LEFT)
        self.track_combo.bind("<<ComboboxSelected>>", self.on_track_color_change)

        ttk.Label(mid, text="font:").pack(side=tk.LEFT, padx=(16, 4))
        self.font_var = tk.StringVar()
        self.font_combo = ttk.Combobox(mid, textvariable=self.font_var,
                                       state="readonly", width=24)
        self.font_combo.pack(side=tk.LEFT)
        self.font_combo.bind("<<ComboboxSelected>>", self.on_font_change)
        self.populate_fonts()

        sliders = ttk.Frame(self.root, padding=(8, 4, 8, 8))
        sliders.pack(side=tk.TOP, fill=tk.X)
        self.v_threshold = self.add_slider(sliders, "threshold", 157, 0, 255, "%.0f")
        self.v_max_boxes = self.add_slider(sliders, "max boxes", 20, 1, 60, "%.0f")
        self.v_line_width = self.add_slider(sliders, "line width", 4, 1, 20, "%.0f")
        self.v_detect_size = self.add_slider(sliders, "detection size", 512, 64, 1024, "%.0f", 140)
        self.v_font_scale = self.add_slider(sliders, "font scale %", 35, 5, 150, "%.0f", 120)
        self.v_motion_threshold = self.add_slider(sliders, "motion threshold", 25, 0, 100, "%.0f", 120)
        self.v_merge_dist = self.add_slider(sliders, "merge distance", 0, 0, 300, "%.0f", 120)

        self.canvas = tk.Canvas(self.root, bg="#111111", highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        self.status = ttk.Label(self.root, text="load an image or video to begin",
                                anchor=tk.W, padding=4)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

        self.canvas.bind("<Configure>", lambda e: self.render_display())

    def _on_object_detect_toggle(self):
        self._yolo_cache = {}
        self._maybe_reprocess()

    def _get_yolo(self):
        if self._yolo_model is not None:
            return self._yolo_model
        if self._yolo_failed:
            return None
        try:
            from ultralytics import YOLO
        except ImportError:
            self._yolo_failed = True
            self.status.config(text="object detection: ultralytics not installed (pip install ultralytics)")
            return None
        try:
            self.status.config(text="loading yolo model " + self._yolo_model_name + "...")
            self.root.update_idletasks()
            self._yolo_model = YOLO(self._yolo_model_name)
            self.status.config(text="yolo loaded: " + self._yolo_model_name)
        except Exception as e:
            self._yolo_failed = True
            self.status.config(text="yolo load failed: " + str(e)[:60])
            return None
        return self._yolo_model

    def on_yolo_model_change(self, event=None):
        self._yolo_model_name = self.yolo_model_var.get()
        self._yolo_model = None
        self._yolo_failed = False
        self._yolo_cache = {}
        self.reprocess()

    def _detect_class_in_box(self, frame, box):
        if self.object_detect_var is None or not self.object_detect_var.get():
            return None
        model = self._get_yolo()
        if model is None:
            return None
        x, y, w, h = box
        if w <= 0 or h <= 0:
            return None
        key = (x // YOLO_CACHE_KEY_DIV, y // YOLO_CACHE_KEY_DIV,
               w // YOLO_CACHE_KEY_DIV, h // YOLO_CACHE_KEY_DIV)
        if key in self._yolo_cache:
            return self._yolo_cache[key]
        fh, fw = frame.shape[:2]
        x1 = max(0, x - YOLO_CROP_PAD)
        y1 = max(0, y - YOLO_CROP_PAD)
        x2 = min(fw, x + w + YOLO_CROP_PAD)
        y2 = min(fh, y + h + YOLO_CROP_PAD)
        if x2 <= x1 or y2 <= y1:
            self._yolo_cache[key] = None
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            self._yolo_cache[key] = None
            return None
        max_dim = max(crop.shape[:2])
        if max_dim < YOLO_MIN_CROP:
            scale = YOLO_MIN_CROP / max_dim
            crop = cv2.resize(crop, (0, 0), fx=scale, fy=scale,
                              interpolation=cv2.INTER_LINEAR)
        try:
            results = model(crop, verbose=False, conf=0.25)
        except Exception:
            self._yolo_cache[key] = None
            return None
        best = None
        best_conf = 0.0
        for r in results:
            names = r.names
            for b in r.boxes:
                try:
                    conf = float(b.conf[0])
                    cls_id = int(b.cls[0])
                except Exception:
                    continue
                if conf > best_conf:
                    best_conf = conf
                    best = names.get(cls_id, "object")
        if len(self._yolo_cache) > YOLO_CACHE_MAX:
            self._yolo_cache.clear()
        self._yolo_cache[key] = best
        return best

    def refresh_preset_list(self):
        presets = load_presets()
        names = sorted(presets.keys())
        self.preset_combo["values"] = names
        if self.preset_var.get() not in names:
            self.preset_var.set("")

    def save_preset(self):
        name = self.preset_var.get().strip()
        if not name:
            name = simpledialog.askstring("save preset", "preset name:")
            if not name:
                return
            name = name.strip()
            if not name:
                return
        presets = load_presets()
        presets[name] = {
            "threshold": float(self.v_threshold.get()),
            "max_boxes": float(self.v_max_boxes.get()),
            "line_width": float(self.v_line_width.get()),
            "detect_size": float(self.v_detect_size.get()),
            "font_scale": float(self.v_font_scale.get()),
            "motion_threshold": float(self.v_motion_threshold.get()),
            "merge_dist": float(self.v_merge_dist.get()),
            "color_rgb": [int(c) for c in self.color_rgb],
            "track_color": self.track_color,
            "track_custom_rgb": [int(c) for c in self.track_custom_rgb],
            "track_custom_hue": int(self.track_custom_hue),
            "adaptive": bool(self.adaptive_var.get()),
            "motion_only": bool(self.motion_var.get()),
            "show_lines": bool(self.show_lines_var.get()),
            "uniform_font": bool(self.uniform_font_var.get()),
            "object_detect": bool(self.object_detect_var.get()),
            "yolo_model": self._yolo_model_name,
            "font_name": os.path.basename(self.font_path) if self.font_path else "",
        }
        save_presets(presets)
        self.refresh_preset_list()
        self.preset_var.set(name)
        self.status.config(text="saved preset: " + name)

    def delete_preset(self):
        name = self.preset_var.get().strip()
        if not name:
            return
        presets = load_presets()
        if name in presets:
            del presets[name]
            save_presets(presets)
            self.refresh_preset_list()
            self.preset_var.set("")
            self.status.config(text="deleted preset: " + name)

    def on_preset_selected(self, event=None):
        name = self.preset_var.get()
        if not name:
            return
        presets = load_presets()
        p = presets.get(name)
        if not p:
            return
        self._suppress_reprocess = True
        try:
            self.v_threshold.set(p.get("threshold", 157))
            self.v_max_boxes.set(p.get("max_boxes", 20))
            self.v_line_width.set(p.get("line_width", 4))
            self.v_detect_size.set(p.get("detect_size", 512))
            self.v_font_scale.set(p.get("font_scale", 35))
            self.v_motion_threshold.set(p.get("motion_threshold", 25))
            self.v_merge_dist.set(p.get("merge_dist", 0))
            rgb = p.get("color_rgb", [255, 255, 255])
            self.color_rgb = tuple(int(c) for c in rgb)
            self.track_color = p.get("track_color", "white")
            self.track_var.set(self.track_color)
            self._prev_track_color = self.track_color
            crgb = p.get("track_custom_rgb", [255, 165, 0])
            self.track_custom_rgb = tuple(int(c) for c in crgb)
            self.track_custom_hue = int(p.get("track_custom_hue", 15))
            self.adaptive_var.set(bool(p.get("adaptive", False)))
            self.motion_var.set(bool(p.get("motion_only", False)))
            self.show_lines_var.set(bool(p.get("show_lines", True)))
            self.uniform_font_var.set(bool(p.get("uniform_font", False)))
            self.object_detect_var.set(bool(p.get("object_detect", False)))
            ym = p.get("yolo_model", "yolo26x.pt")
            self._yolo_model_name = ym
            self.yolo_model_var.set(ym)
            self._yolo_model = None
            self._yolo_failed = False
            self._yolo_cache = {}
            fname = p.get("font_name", "")
            if fname:
                for i, fp in enumerate(self.all_fonts):
                    if os.path.basename(fp) == fname:
                        self.font_combo.current(i)
                        self.font_path = fp
                        self._font_cache = {}
                        break
        finally:
            self._suppress_reprocess = False
        self.reprocess()
        self.status.config(text="loaded preset: " + name)

    def load_word_list(self):
        path = filedialog.askopenfilename(
            title="choose word list",
            filetypes=[("text", "*.txt"), ("all files", "*.*")],
        )
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                words = [line.strip() for line in f if line.strip()]
        except Exception:
            self.status.config(text="could not load word list")
            return
        if not words:
            self.status.config(text="word list is empty")
            return
        self.word_list = words
        self.status.config(text="word list loaded: " + str(len(words)) + " words")
        self.reprocess()

    def populate_fonts(self):
        self.all_fonts = list_fonts()
        names = []
        seen = {}
        for p in self.all_fonts:
            base = os.path.basename(p)
            if base in seen:
                seen[base] += 1
                names.append(base + " (" + str(seen[base]) + ")")
            else:
                seen[base] = 0
                names.append(base)
        self.font_combo["values"] = names
        if self.font_path:
            rp = os.path.realpath(self.font_path)
            for i, p in enumerate(self.all_fonts):
                if os.path.realpath(p) == rp:
                    self.font_combo.current(i)
                    break
        elif self.all_fonts:
            self.font_combo.current(0)
            self.font_path = self.all_fonts[0]

    def on_font_change(self, event=None):
        idx = self.font_combo.current()
        if 0 <= idx < len(self.all_fonts):
            self.font_path = self.all_fonts[idx]
            self._font_cache = {}
            self.reprocess()

    def on_track_color_change(self, event=None):
        chosen = self.track_var.get()
        if chosen == "custom":
            initial = "#%02x%02x%02x" % self.track_custom_rgb
            res = colorchooser.askcolor(color=initial)
            if res and res[0]:
                r, g, b = (int(round(c)) for c in res[0])
                self.track_custom_rgb = (r, g, b)
                px = np.uint8([[[b, g, r]]])
                hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV)
                self.track_custom_hue = int(hsv[0, 0, 0])
                self.track_color = "custom"
                self._prev_track_color = "custom"
            else:
                self.track_var.set(self._prev_track_color)
                self.track_color = self._prev_track_color
                return
        else:
            self.track_color = chosen
            self._prev_track_color = chosen
        self.reprocess()

    def pick_color(self):
        initial = "#%02x%02x%02x" % self.color_rgb
        res = colorchooser.askcolor(color=initial)
        if res and res[0]:
            self.color_rgb = tuple(int(round(c)) for c in res[0])
            self.reprocess()

    def get_font(self, size):
        f = self._font_cache.get(size)
        if f is not None:
            return f
        if self.font_path:
            try:
                f = ImageFont.truetype(self.font_path, size)
            except Exception:
                f = None
        if f is None:
            try:
                f = ImageFont.load_default(size)
            except TypeError:
                f = ImageFont.load_default()
        self._font_cache[size] = f
        return f

    def color_name(self, bgr):
        b, g, r = int(bgr[0]), int(bgr[1]), int(bgr[2])
        mx = max(r, g, b)
        mn = min(r, g, b)
        if mx < 60:
            return "black"
        if mn > 200:
            return "white"
        if mx - mn < 30:
            return "gray"
        if r >= g and r >= b:
            if g > b + 40:
                return "yellow"
            if b > g + 40:
                return "magenta"
            return "red"
        if g >= r and g >= b:
            if r > b + 40:
                return "yellow"
            if b > r + 40:
                return "cyan"
            return "green"
        if r > g + 40:
            return "magenta"
        if g > r + 40:
            return "cyan"
        return "blue"

    def shape_name(self, fill, aspect):
        if aspect > 2.5:
            return "horizontal bar"
        if aspect < 0.4:
            return "vertical bar"
        if fill > 0.85:
            return "square"
        if fill > 0.65:
            return "circle"
        if fill > 0.45:
            return "blob"
        return "thin shape"

    def _center_dist(self, a, b):
        dx = a[0] - b[0]
        dy = a[1] - b[1]
        return (dx * dx + dy * dy) ** 0.5

    def _merge_into(self, m, b):
        x1 = min(m["box"][0], b["box"][0])
        y1 = min(m["box"][1], b["box"][1])
        x2 = max(m["box"][0] + m["box"][2], b["box"][0] + b["box"][2])
        y2 = max(m["box"][1] + m["box"][3], b["box"][1] + b["box"][3])
        bw = x2 - x1
        bh = y2 - y1
        if b["area"] > m["area"]:
            m["color"] = b["color"]
        m["box"] = (x1, y1, bw, bh)
        m["center"] = ((x1 + x2) // 2, (y1 + y2) // 2)
        m["area"] = m["area"] + b["area"]
        fill = m["area"] / max(1, bw * bh)
        m["shape"] = self.shape_name(fill, bw / max(1, bh))
        m["label"] = m["color"] + " " + m["shape"]

    def merge_blobs(self, blobs, dist):
        if dist <= 0 or len(blobs) <= 1:
            return blobs
        merged = []
        for b in blobs:
            placed = False
            for m in merged:
                if self._center_dist(b["center"], m["center"]) <= dist:
                    self._merge_into(m, b)
                    placed = True
                    break
            if not placed:
                merged.append(dict(b))
        merged.sort(key=lambda x: x["area"], reverse=True)
        return merged

    def _get_gray_small(self, frame):
        h, w = frame.shape[:2]
        detect = max(32, int(round(self.v_detect_size.get())))
        scale = min(1.0, detect / max(w, h))
        sw = max(1, int(w * scale))
        sh = max(1, int(h * scale))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        return small, gray, scale, sw, sh

    def _word_seed_time(self):
        if self._current_time_seconds is not None:
            return self._current_time_seconds
        return time.time()

    def _word_for(self, blob):
        cx, cy = blob["center"]
        px = cx // WORD_POS_BUCKET_PX
        py = cy // WORD_POS_BUCKET_PX
        t = self._word_seed_time()
        tb = int(t / WORD_TIME_BUCKET_S)
        seed = ((px * 73856093) ^ (py * 19349663) ^ (tb * 83492791)) & 0xFFFFFFFF
        pool = self.word_list if self.word_list else BUILTIN_WORDS
        return random.Random(seed).choice(pool)

    def load_file(self):
        path = filedialog.askopenfilename(
            title="choose a file",
            filetypes=[
                ("media", "*.mp4 *.mov *.avi *.mkv *.webm *.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp"),
                ("videos", "*.mp4 *.mov *.avi *.mkv *.webm"),
                ("all files", "*.*"),
            ],
        )
        if not path:
            return

        self.stop_playback()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        self.motion_prev = None
        self._yolo_cache = {}
        ext = path.lower().rsplit(".", 1)[-1]
        image_exts = {"jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"}

        if ext in image_exts:
            frame = cv2.imread(path)
            if frame is None:
                self.status.config(text="could not load image")
                return
            self.is_video = False
            self.original_frame = frame
            self.play_btn.config(state=tk.DISABLED)
            self.current_path = path
            self.reprocess()
            self.status.config(text="image loaded: " + os.path.basename(path))
        else:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                self.status.config(text="could not open video")
                return
            fps = cap.get(cv2.CAP_PROP_FPS)
            self.fps = fps if fps and fps > 0 else 30.0
            ret, frame = cap.read()
            if not ret:
                self.status.config(text="could not read first frame")
                cap.release()
                return
            self.cap = cap
            self.is_video = True
            self.original_frame = frame
            self.play_btn.config(state=tk.NORMAL)
            self.current_path = path
            self.reprocess()
            self.status.config(text="video loaded: " + os.path.basename(path))

    def reset(self):
        self.stop_playback()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.original_frame = None
        self.processed_frame = None
        self.is_video = False
        self.current_path = None
        self.motion_prev = None
        self._yolo_cache = {}
        self.play_btn.config(state=tk.DISABLED)
        self.v_threshold.set(157)
        self.v_max_boxes.set(20)
        self.v_line_width.set(4)
        self.v_detect_size.set(512)
        self.v_font_scale.set(35)
        self.v_motion_threshold.set(25)
        self.v_merge_dist.set(0)
        self.color_rgb = (255, 255, 255)
        self.track_color = "white"
        self.track_var.set("white")
        self._prev_track_color = "white"
        self.track_custom_rgb = (255, 165, 0)
        self.track_custom_hue = 15
        self.adaptive_var.set(False)
        self.motion_var.set(False)
        self.show_lines_var.set(True)
        self.uniform_font_var.set(False)
        self.object_detect_var.set(False)
        self._yolo_model_name = "yolo26x.pt"
        self.yolo_model_var.set("yolo26x.pt")
        self._yolo_model = None
        self._yolo_failed = False
        self._current_time_seconds = None
        self.canvas.delete("all")
        self.status.config(text="reset")

    def toggle_play(self):
        if not self.is_video or self.cap is None:
            return
        if self.playing:
            self.stop_playback()
        else:
            self.start_playback()

    def start_playback(self):
        self.playing = True
        self.play_btn.config(text="pause")
        self.advance_frame()

    def stop_playback(self):
        self.playing = False
        self.play_btn.config(text="play")
        if self.after_id is not None:
            self.root.after_cancel(self.after_id)
            self.after_id = None

    def advance_frame(self):
        if not self.playing or self.cap is None:
            return
        ret, frame = self.cap.read()
        if not ret:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
            if not ret:
                self.stop_playback()
                return
        if self.original_frame is not None:
            _, gray_prev, _, _, _ = self._get_gray_small(self.original_frame)
            self.motion_prev = gray_prev
        self.original_frame = frame
        self._current_time_seconds = None
        self.reprocess()
        delay = max(1, int(1000.0 / self.fps))
        self.after_id = self.root.after(delay, self.advance_frame)

    def detect_blobs(self, frame):
        small, gray, scale, sw, sh = self._get_gray_small(frame)
        tv = int(round(self.v_threshold.get()))
        tv = max(0, min(255, tv))
        target = self.track_color

        if target == "white":
            _, binary = cv2.threshold(gray, tv, 255, cv2.THRESH_BINARY)
        elif target == "black":
            _, binary = cv2.threshold(gray, tv, 255, cv2.THRESH_BINARY_INV)
        elif target == "custom":
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            h = self.track_custom_hue
            lo_h = max(0, h - TRACK_CUSTOM_HUE_TOL)
            hi_h = min(180, h + TRACK_CUSTOM_HUE_TOL)
            lo = np.array([lo_h, 60, tv], dtype=np.uint8)
            hi = np.array([hi_h, 255, 255], dtype=np.uint8)
            binary = cv2.inRange(hsv, lo, hi)
        else:
            hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
            ranges = {
                "red": [((0, 80, tv), (10, 255, 255)), ((170, 80, tv), (180, 255, 255))],
                "orange": [((10, 80, tv), (25, 255, 255))],
                "yellow": [((26, 80, tv), (35, 255, 255))],
                "green": [((40, 80, tv), (80, 255, 255))],
                "cyan": [((85, 80, tv), (100, 255, 255))],
                "blue": [((100, 80, tv), (140, 255, 255))],
                "purple": [((125, 80, tv), (155, 255, 255))],
                "magenta": [((140, 80, tv), (170, 255, 255))],
            }
            binary = np.zeros(hsv.shape[:2], dtype=np.uint8)
            for lo, hi in ranges.get(target, []):
                m = cv2.inRange(hsv, np.array(lo), np.array(hi))
                binary = cv2.bitwise_or(binary, m)

        if self.motion_var is not None and self.motion_var.get() and self.motion_prev is not None:
            if self.motion_prev.shape == gray.shape:
                diff = cv2.absdiff(gray, self.motion_prev)
                mt = int(round(self.v_motion_threshold.get()))
                mt = max(0, min(255, mt))
                _, motion_mask = cv2.threshold(diff, mt, 255, cv2.THRESH_BINARY)
                binary = cv2.bitwise_and(binary, motion_mask)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(
            binary, connectivity=4
        )
        blobs = []
        for i in range(1, num):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 5:
                continue
            sx = int(stats[i, cv2.CC_STAT_LEFT])
            sy = int(stats[i, cv2.CC_STAT_TOP])
            swb = int(stats[i, cv2.CC_STAT_WIDTH])
            shb = int(stats[i, cv2.CC_STAT_HEIGHT])
            cx_s = int(centroids[i][0])
            cy_s = int(centroids[i][1])
            fill = area / max(1, swb * shb)
            aspect = swb / max(1, shb)
            r = max(1, min(swb, shb) // 4)
            x0 = max(0, cx_s - r)
            y0 = max(0, cy_s - r)
            x1 = min(sw, cx_s + r + 1)
            y1 = min(sh, cy_s + r + 1)
            patch = small[y0:y1, x0:x1].reshape(-1, 3)
            mean_bgr = patch.mean(axis=0)
            color = self.color_name(mean_bgr)
            shape = self.shape_name(fill, aspect)
            x = int(sx / scale)
            y = int(sy / scale)
            bw = int(swb / scale)
            bh = int(shb / scale)
            cx = int(cx_s / scale)
            cy = int(cy_s / scale)
            blobs.append({
                "area": area,
                "box": (x, y, bw, bh),
                "center": (cx, cy),
                "color": color,
                "shape": shape,
                "label": color + " " + shape,
            })
        blobs.sort(key=lambda b: b["area"], reverse=True)
        md = int(round(self.v_merge_dist.get())) if self.v_merge_dist is not None else 0
        if md > 0:
            blobs = self.merge_blobs(blobs, md)
        limit = max(1, int(round(self.v_max_boxes.get())))
        if self.adaptive_var is not None and self.adaptive_var.get():
            if not blobs:
                return []
            cutoff = blobs[0]["area"] * 0.05
            return [b for b in blobs if b["area"] >= cutoff][:limit]
        return blobs[:limit]

    def _label_text_for(self, blob, idx, frame):
        if self.object_detect_var is not None and self.object_detect_var.get():
            name = self._detect_class_in_box(frame, blob["box"])
            if name:
                return name
        if self.word_list:
            return self._word_for(blob)
        if blob["shape"] in BAD_SHAPES:
            return self._word_for(blob)
        return blob["label"] + " " + str(idx)

    def draw_overlay(self, frame, blobs):
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(img)
        lw = max(1, int(round(self.v_line_width.get())))
        col = self.color_rgb
        fs = self.v_font_scale.get() / 100.0
        uniform = self.uniform_font_var is not None and self.uniform_font_var.get()
        fixed_size = int(round(self.v_font_scale.get()))
        fixed_size = max(8, min(400, fixed_size))
        n = len(blobs)
        if self.show_lines_var is None or self.show_lines_var.get():
            for i in range(n):
                for j in range(i + 1, n):
                    draw.line([blobs[i]["center"], blobs[j]["center"]], fill=col, width=lw)
        for idx, b in enumerate(blobs, start=1):
            x, y, w, h = b["box"]
            draw.rectangle([x, y, x + w, y + h], outline=col, width=lw)
            if uniform:
                size = fixed_size
            else:
                size = int(round(min(w, h) * fs))
                size = max(8, min(400, size))
            font = self.get_font(size)
            text = self._label_text_for(b, idx, frame)
            baseline = max(size, y - 6)
            try:
                draw.text((x, baseline), text, font=font, fill=col, anchor="ls")
            except Exception:
                try:
                    tw = int(draw.textlength(text, font=font))
                except Exception:
                    tw = size * len(text) // 2
                draw.text((x, max(0, baseline - size)), text, font=font, fill=col)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def reprocess(self):
        if self.original_frame is None:
            return
        blobs = self.detect_blobs(self.original_frame)
        self.processed_frame = self.draw_overlay(self.original_frame, blobs)
        self.render_display()

    def render_display(self):
        if self.processed_frame is None:
            return
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 2 or ch < 2:
            return
        fh, fw = self.processed_frame.shape[:2]
        scale = min(cw / fw, ch / fh)
        nw = max(1, int(fw * scale))
        nh = max(1, int(fh * scale))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        resized = cv2.resize(self.processed_frame, (nw, nh), interpolation=interp)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=photo, anchor=tk.CENTER)
        self.canvas.image = photo

    def export(self):
        if self.original_frame is None or self.current_path is None:
            self.status.config(text="nothing to export")
            return
        self.stop_playback()
        if not self.is_video:
            path = filedialog.asksaveasfilename(
                defaultextension=".png",
                filetypes=[("png image", "*.png"), ("jpeg image", "*.jpg *.jpeg")],
            )
            if not path:
                return
            if self.processed_frame is None:
                self.reprocess()
            if path.lower().endswith((".jpg", ".jpeg")):
                ok = cv2.imwrite(path, self.processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            else:
                ok = cv2.imwrite(path, self.processed_frame)
            self.status.config(text="exported image" if ok else "export failed")
        else:
            path = filedialog.asksaveasfilename(
                defaultextension=".mp4",
                filetypes=[("mp4 video", "*.mp4"), ("avi video", "*.avi")],
            )
            if not path:
                return
            self.export_video(path)

    def export_video(self, path):
        cap = cv2.VideoCapture(self.current_path)
        if not cap.isOpened():
            self.status.config(text="could not open video")
            return
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ffmpeg = shutil.which("ffmpeg")
        count = 0
        saved_motion_prev = self.motion_prev
        self.motion_prev = None
        self._yolo_cache = {}
        self.status.config(text="exporting...")
        if ffmpeg:
            ew = w - (w % 2)
            eh = h - (h % 2)
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", str(ew) + "x" + str(eh), "-r", str(fps), "-i", "-",
                "-c:v", "libx264", "-preset", "medium", "-crf", "23",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", path,
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            prev_local = None
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if prev_local is not None:
                    _, gray_prev, _, _, _ = self._get_gray_small(prev_local)
                    self.motion_prev = gray_prev
                if ew != w or eh != h:
                    frame = cv2.resize(frame, (ew, eh))
                self._current_time_seconds = count / fps
                blobs = self.detect_blobs(frame)
                out = self.draw_overlay(frame, blobs)
                proc.stdin.write(out.tobytes())
                prev_local = frame
                count += 1
                if count % 10 == 0:
                    if total > 0:
                        self.status.config(text="exporting " + str(count) + "/" + str(total))
                    else:
                        self.status.config(text="exporting " + str(count))
                    self.root.update_idletasks()
            proc.stdin.close()
            proc.wait()
        else:
            writer = None
            for cc in ["mp4v", "avc1", "XVID", "MJPG"]:
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*cc), fps, (w, h))
                if writer.isOpened():
                    break
                writer.release()
                writer = None
            if writer is None:
                cap.release()
                self.motion_prev = saved_motion_prev
                self._current_time_seconds = None
                self._yolo_cache = {}
                self.status.config(text="could not create output file")
                return
            prev_local = None
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if prev_local is not None:
                    _, gray_prev, _, _, _ = self._get_gray_small(prev_local)
                    self.motion_prev = gray_prev
                self._current_time_seconds = count / fps
                blobs = self.detect_blobs(frame)
                out = self.draw_overlay(frame, blobs)
                writer.write(out)
                prev_local = frame
                count += 1
                if count % 10 == 0:
                    if total > 0:
                        self.status.config(text="exporting " + str(count) + "/" + str(total))
                    else:
                        self.status.config(text="exporting " + str(count))
                    self.root.update_idletasks()
            writer.release()
        cap.release()
        self.motion_prev = saved_motion_prev
        self._current_time_seconds = None
        self._yolo_cache = {}
        self.status.config(text="exported " + str(count) + " frames")
        self.reprocess()

    def on_close(self):
        self.stop_playback()
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = BlobTracker(root)
    root.mainloop()


if __name__ == "__main__":
    main()

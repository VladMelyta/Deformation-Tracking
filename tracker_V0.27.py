# -*- coding: utf-8 -*-
"""
Deformation Tracking — Optical Extensometer
Copyright (c) 2026 Vladyslav Meluta. All rights reserved.

Дозволено використання виключно в навчальних та науково-дослідних цілях
із обов'язковим зазначенням автора. Комерційне використання, модифікація
або публікація без письмової згоди автора заборонені.
"""

__author__ = "Vladyslav Meluta"
__copyright__ = "Copyright (c) 2026 Vladyslav Meluta"
__version__ = "0.27"


import cv2
import numpy as np
import json
import os
import csv
import sys
import time
import urllib.parse
from collections import deque
import tkinter as tk
from tkinter import filedialog, messagebox

# --- ПАРАМЕТРИ ---
BUFFER_SIZE = 5
MEDIAN_WINDOW = 31
AVG_WINDOW = 31
CONFIG_FILE = "config_extensometer.json"
CSV_FILE = "deformation_log.csv"

DEFAULT_CONFIG = {
    "Angle (x10)": 50,
    "Init W (mm)": 2.0,
    "Center X": 640,
    "Search W": 150,
    "Scan Top Y": 300,
    "Scan Bot Y": 700,
    "Sobel Thresh": 40
}


class NeckTracker:
    def __init__(self):
        self.reset()

    def reset(self, initial_width_px=None, y=None, lx=None, rx=None):
        self.min_width_px = float(initial_width_px) if initial_width_px is not None else float('inf')
        self.best_y = y
        self.best_lx = lx
        self.best_rx = rx

    def update(self, current_width_px, current_y, current_lx, current_rx):
        if self.best_y is None:
            self.min_width_px = min(self.min_width_px, float(current_width_px))
            self.best_y = int(current_y)
            self.best_lx = float(current_lx)
            self.best_rx = float(current_rx)
        elif current_width_px < self.min_width_px:
            self.min_width_px = float(current_width_px)
            self.best_y = int(current_y)
            self.best_lx = float(current_lx)
            self.best_rx = float(current_rx)
        return self.min_width_px, self.best_y, self.best_lx, self.best_rx


def get_window_size(win_name, fallback_w, fallback_h):
    try:
        _, _, rw, rh = cv2.getWindowImageRect(win_name)
        if rw >= 200 and rh >= 160:
            return int(rw), int(rh)
    except cv2.error:
        pass
    return int(fallback_w), int(fallback_h)


def fit_image_keep_ratio(img, target_w, target_h, bg_color=(18, 18, 18)):
    target_w = max(1, int(target_w))
    target_h = max(1, int(target_h))
    ih, iw = img.shape[:2]
    scale = min(target_w / iw, target_h / ih)
    new_w = max(1, int(round(iw * scale)))
    new_h = max(1, int(round(ih * scale)))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (new_w, new_h), interpolation=interp)

    if img.ndim == 2:
        fill_val = bg_color[0] if isinstance(bg_color, tuple) else bg_color
        canvas = np.full((target_h, target_w), fill_val, dtype=np.uint8)
    else:
        canvas = np.full((target_h, target_w, img.shape[2]), bg_color, dtype=np.uint8)

    ox = (target_w - new_w) // 2
    oy = (target_h - new_h) // 2
    canvas[oy:oy + new_h, ox:ox + new_w] = resized
    return canvas, scale, ox, oy


def put_text_shadow(img, text, org, font, scale, color, thickness=1):
    x, y = org
    cv2.putText(img, text, (x + 1, y + 1), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


class ResizableControlPanel:

    def __init__(self, sliders_spec):
        self.sliders = []
        self.slider_map = {}
        for name, smin, smax, val in sliders_spec:
            smax = max(int(smin) + 1, int(smax))
            item = {
                "name": name,
                "min": int(smin),
                "max": smax,
                "val": int(max(smin, min(smax, val)))
            }
            self.sliders.append(item)
            self.slider_map[name] = item

        self.panel_ratio = 0.30
        self.collapsed = False
        self.splitter_h = 16
        self.dragging_splitter = False
        self.hover_splitter = False
        self.active_slider = None
        self.hover_slider = None
        self.slider_rects = {}
        self.splitter_rect = (0, 0, 0, 0)
        self.last_win_h = 720

    def get(self, name):
        return self.slider_map[name]["val"]

    def set(self, name, val):
        item = self.slider_map[name]
        item["val"] = int(max(item["min"], min(item["max"], int(round(val)))))

    def compute_heights(self, win_h):
        self.last_win_h = max(160, int(win_h))
        min_video_h = min(140, max(60, self.last_win_h // 4))
        max_panel_h = max(0, self.last_win_h - min_video_h - self.splitter_h)

        if self.collapsed or max_panel_h < 60:
            panel_h = 0
        else:
            desired = int(round(self.last_win_h * self.panel_ratio))
            min_open_h = min(110, max_panel_h)
            panel_h = max(min_open_h, min(max_panel_h, desired))

        video_h = max(1, self.last_win_h - self.splitter_h - panel_h)
        return video_h, panel_h

    def _set_slider_from_x(self, name, x):
        if name not in self.slider_rects:
            return
        _, _, _, _, tx1, tx2 = self.slider_rects[name]
        item = self.slider_map[name]
        ratio = (x - tx1) / max(1, tx2 - tx1)
        ratio = max(0.0, min(1.0, ratio))
        new_val = item["min"] + int(round(ratio * (item["max"] - item["min"])))
        item["val"] = max(item["min"], min(item["max"], new_val))

    def _find_slider_at(self, x, y):
        for name, (rx1, ry1, rx2, ry2, _, _) in self.slider_rects.items():
            if rx1 <= x <= rx2 and ry1 <= y <= ry2:
                return name
        return None

    def handle_mouse(self, event, x, y, flags):
        sy1, sy2 = self.splitter_rect[1], self.splitter_rect[3]
        in_splitter = (sy1 - 3 <= y <= sy2 + 3)

        if event == cv2.EVENT_LBUTTONDBLCLK and in_splitter:
            self.collapsed = not self.collapsed
            if not self.collapsed and self.panel_ratio < 0.16:
                self.panel_ratio = 0.30
            self.dragging_splitter = False
            return True

        if event == cv2.EVENT_LBUTTONDOWN:
            if in_splitter:
                self.dragging_splitter = True
                return True
            hit = self._find_slider_at(x, y)
            if hit is not None:
                self.active_slider = hit
                self._set_slider_from_x(hit, x)
                return True
            return False

        if event == cv2.EVENT_MOUSEMOVE:
            self.hover_splitter = in_splitter
            if self.dragging_splitter:
                new_panel_h = self.last_win_h - y - self.splitter_h // 2
                if new_panel_h < 55:
                    self.collapsed = True
                else:
                    self.collapsed = False
                    min_video_h = min(140, max(60, self.last_win_h // 4))
                    max_panel_h = max(110, self.last_win_h - min_video_h - self.splitter_h)
                    clamped = max(110, min(max_panel_h, new_panel_h))
                    self.panel_ratio = clamped / max(1, self.last_win_h)
                return True
            if self.active_slider is not None:
                self._set_slider_from_x(self.active_slider, x)
                return True
            self.hover_slider = self._find_slider_at(x, y)
            return False

        if event == cv2.EVENT_LBUTTONUP:
            was_dragging = self.dragging_splitter or (self.active_slider is not None)
            self.dragging_splitter = False
            self.active_slider = None
            return was_dragging

        if event == cv2.EVENT_MOUSEWHEEL:
            hit = self._find_slider_at(x, y)
            if hit is not None:
                delta = cv2.getMouseWheelDelta(flags) if hasattr(cv2, "getMouseWheelDelta") else flags
                step = 1 if delta > 0 else -1
                self.set(hit, self.get(hit) + step)
                return True

        return False

    def draw(self, canvas, video_h, win_w, panel_h):
        sy1 = video_h
        sy2 = min(canvas.shape[0], video_h + self.splitter_h)
        self.splitter_rect = (0, sy1, win_w, sy2)

        if self.dragging_splitter:
            bar_color = (60, 130, 75)
        elif self.hover_splitter:
            bar_color = (78, 78, 78)
        else:
            bar_color = (48, 48, 48)

        cv2.rectangle(canvas, (0, sy1), (win_w, sy2), bar_color, -1)
        cv2.line(canvas, (0, sy1), (win_w, sy1), (95, 95, 95), 1)
        cv2.line(canvas, (0, sy2 - 1), (win_w, sy2 - 1), (25, 25, 25), 1)

        hint = (
            "^^^ Drag up or double-click to show controls ^^^"
            if self.collapsed or panel_h <= 0 else
            "=== Drag to resize panel | double-click to hide ==="
        )
        (tw, th), _ = cv2.getTextSize(hint, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        tx = max(8, (win_w - tw) // 2)
        ty = sy1 + (self.splitter_h + th) // 2 - 1
        cv2.putText(canvas, hint, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (205, 205, 205), 1, cv2.LINE_AA)

        self.slider_rects.clear()
        if panel_h <= 0:
            return

        panel_top = sy2
        panel_bot = canvas.shape[0]
        actual_panel_h = max(0, panel_bot - panel_top)
        if actual_panel_h <= 0:
            return

        cv2.rectangle(canvas, (0, panel_top), (win_w, panel_bot), (26, 26, 26), -1)

        num = len(self.sliders)
        use_two_cols = (actual_panel_h < 205 and win_w >= 760)
        cols = 2 if use_two_cols else 1
        rows = (num + cols - 1) // cols

        pad_x = 14
        pad_y = 6
        col_gap = 22
        col_w = max(200, (win_w - 2 * pad_x - col_gap * (cols - 1)) // cols)
        row_h = max(14, (actual_panel_h - 2 * pad_y) // rows)
        font_scale = max(0.38, min(0.52, row_h / 48.0))

        for idx, item in enumerate(self.sliders):
            c = (idx // rows) if use_two_cols else 0
            r = (idx % rows) if use_two_cols else idx

            rx1 = pad_x + c * (col_w + col_gap)
            rx2 = min(win_w - pad_x, rx1 + col_w)
            ry1 = panel_top + pad_y + r * row_h
            ry2 = min(panel_bot - 2, ry1 + row_h)
            cy = (ry1 + ry2) // 2

            label_w = min(210, max(135, int(col_w * 0.31)))
            track_x1 = rx1 + label_w + 8
            track_x2 = max(track_x1 + 40, rx2 - 10)

            name = item["name"]
            smin = item["min"]
            smax = item["max"]
            val = item["val"]

            self.slider_rects[name] = (rx1, ry1, rx2, ry2, track_x1, track_x2)

            is_active = (self.active_slider == name)
            is_hover = (self.hover_slider == name)

            if is_active or is_hover:
                row_bg = (44, 48, 54) if is_active else (36, 36, 36)
                cv2.rectangle(canvas, (rx1 - 4, ry1 + 1), (rx2 + 4, ry2 - 1), row_bg, -1)

            if name == "Frame":
                label_txt = f"{name}: {val}/{smax}"
            elif name == "Init W (mm)":
                label_txt = f"{name}: {val / 100.0:.2f}"
            else:
                label_txt = f"{name}: {val}"

            (_, lth), _ = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            cv2.putText(
                canvas, label_txt, (rx1 + 2, cy + lth // 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (245, 245, 245) if (is_active or is_hover) else (205, 205, 205),
                1, cv2.LINE_AA
            )

            cv2.line(canvas, (track_x1, cy), (track_x2, cy), (75, 75, 75), 4, cv2.LINE_AA)

            frac = (val - smin) / max(1, smax - smin)
            kx = track_x1 + int(round(frac * (track_x2 - track_x1)))

            if kx > track_x1:
                cv2.line(canvas, (track_x1, cy), (kx, cy), (215, 145, 40), 4, cv2.LINE_AA)

            knob_r = max(5, min(8, row_h // 3))
            knob_color = (255, 220, 120) if is_active else ((240, 185, 70) if is_hover else (225, 225, 225))
            cv2.circle(canvas, (kx, cy), knob_r, knob_color, -1, cv2.LINE_AA)
            cv2.circle(canvas, (kx, cy), knob_r, (25, 25, 25), 1, cv2.LINE_AA)


def init_w_to_slider(val):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return 200
    raw = int(round(v)) if (100 <= v <= 300) else int(round(v * 100))
    return max(100, min(300, raw))


def load_config():
    conf = DEFAULT_CONFIG.copy()
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, 'r') as f:
                saved_conf = json.load(f)
                for k, v in saved_conf.items():
                    if k in conf:
                        conf[k] = v
        except Exception:
            pass
    return conf


def save_config(panel):
    conf = {}
    for key in DEFAULT_CONFIG.keys():
        if key == "Init W (mm)":
            conf[key] = round(panel.get(key) / 100.0, 2)
        else:
            conf[key] = panel.get(key)
    with open(CONFIG_FILE, 'w') as f:
        json.dump(conf, f, indent=4)


def fast_temporal_median(stack):
    n = stack.shape[0]
    mid = n // 2
    if n % 2 == 1:
        return np.partition(stack, mid, axis=0)[mid]
    part = np.partition(stack, (mid - 1, mid), axis=0)
    return ((part[mid - 1].astype(np.uint16) + part[mid].astype(np.uint16)) // 2).astype(np.uint8)


def robust_smooth(arr, median_w, avg_w):
    pad_m = median_w // 2
    padded_m = np.pad(arr, (pad_m, pad_m), mode='edge')
    windows = np.lib.stride_tricks.sliding_window_view(padded_m, median_w)
    if median_w % 2 == 1:
        med = np.partition(windows, pad_m, axis=1)[:, pad_m]
    else:
        med = np.median(windows, axis=1)

    pad_a = avg_w // 2
    padded_a = np.pad(med, (pad_a, pad_a), mode='edge')
    smooth = np.convolve(padded_a, np.ones(avg_w, dtype=np.float64) / avg_w, mode='valid')
    return smooth


def detect_neck_from_roi_mask(roi_mask, top_y, roi_left):
    if roi_mask.size == 0 or roi_mask.shape[1] < 2:
        return None

    row_counts = np.count_nonzero(roi_mask, axis=1)
    valid_rows = np.nonzero(row_counts >= 2)[0]
    if len(valid_rows) <= 30:
        return None

    valid_mask = roi_mask[valid_rows]
    roi_w = roi_mask.shape[1]
    specimen_y = valid_rows + top_y
    left_x = np.argmax(valid_mask, axis=1) + roi_left
    right_x = (roi_w - 1 - np.argmax(valid_mask[:, ::-1], axis=1)) + roi_left

    left_x_smooth = robust_smooth(left_x, MEDIAN_WINDOW, AVG_WINDOW)
    right_x_smooth = robust_smooth(right_x, MEDIAN_WINDOW, AVG_WINDOW)
    widths_px_array = right_x_smooth - left_x_smooth

    margin_idx = max(1, int(len(widths_px_array) * 0.10))
    if len(widths_px_array) <= 2 * margin_idx:
        return None

    inner_widths = widths_px_array[margin_idx:-margin_idx]
    inner_y = specimen_y[margin_idx:-margin_idx]
    inner_lx = left_x_smooth[margin_idx:-margin_idx]
    inner_rx = right_x_smooth[margin_idx:-margin_idx]

    min_rel_idx = int(np.argmin(inner_widths))
    return (
        specimen_y,
        left_x_smooth,
        right_x_smooth,
        int(inner_y[min_rel_idx]),
        float(inner_widths[min_rel_idx]),
        float(inner_lx[min_rel_idx]),
        float(inner_rx[min_rel_idx]),
    )


def format_csv_row(frame_idx, fps, init_w_mm, neck_w_mm, true_strain):
    return [
        frame_idx,
        round(frame_idx / fps, 3),
        round(init_w_mm, 3),
        round(neck_w_mm, 4),
        round(true_strain, 4)
    ]


def init_csv():
    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame", "Time_sec", "Init_Width_mm", "Neck_Width_mm", "True_Strain"
        ])


def log_to_csv(frame_idx, fps, init_w_mm, neck_w_mm, true_strain):
    with open(CSV_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(format_csv_row(frame_idx, fps, init_w_mm, neck_w_mm, true_strain))


def clean_dropped_path(raw_path):
    if not raw_path:
        return ""
    path = raw_path.strip()
    if path.startswith("{") and path.endswith("}"):
        path = path[1:-1]
    path = path.strip('"').strip("'").splitlines()[0].strip()
    if path.startswith("file://"):
        path = urllib.parse.unquote(path[7:])
    return path


def select_video_file_gui():
    selected_path = []
    has_dnd = False

    try:
        from tkinterdnd2 import DND_FILES, TkinterDnD
        root = TkinterDnD.Tk()
        has_dnd = True
    except Exception:
        root = tk.Tk()
        has_dnd = False

    root.title("Tensile Test — Завантаження відео")
    root.geometry("640x360")
    root.configure(bg="#1e1e1e")
    root.resizable(False, False)

    def close_window():
        selected_path.clear()
        root.quit()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", close_window)

    def on_file_selected(raw_path):
        cleaned = clean_dropped_path(raw_path)
        if cleaned and os.path.isfile(cleaned):
            selected_path.append(cleaned)
            root.quit()
            root.destroy()
        elif cleaned:
            messagebox.showerror("Помилка", f"Файл не знайдено:\n{cleaned}")

    def open_browse_dialog(event=None):
        file_path = filedialog.askopenfilename(
            title="Оберіть відео розтягу зразка",
            filetypes=[
                ("Video Files", "*.mp4 *.avi *.mkv *.mov *.m4v *.MP4 *.AVI"),
                ("All files", "*.*")
            ]
        )
        if file_path:
            on_file_selected(file_path)

    def on_paste(event=None):
        try:
            clip_text = root.clipboard_get()
            on_file_selected(clip_text)
        except Exception:
            pass

    canvas = tk.Canvas(root, width=580, height=300, bg="#262626", highlightthickness=0, cursor="hand2")
    canvas.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
    canvas.create_rectangle(10, 10, 570, 290, outline="#4CAF50", width=2, dash=(10, 6))

    canvas.create_text(290, 75, text="⬇", font=("Arial", 40, "bold"), fill="#4CAF50")

    main_hint = (
        "Перетягніть відео сюди (Drag & Drop)\nабо клікніть у це поле для вибору файлу"
        if has_dnd else
        "Клікніть у це поле, щоб обрати відеофайл\n(або скопіюйте файл і натисніть Ctrl+V)"
    )
    canvas.create_text(290, 145, text=main_hint, font=("Arial", 12), fill="#ffffff", justify=tk.CENTER)
    canvas.create_text(
        290, 195,
        text="Підтримуються: AVI (MPEG-4), MP4 (H.264), MKV, MOV (аудіо ігнорується)",
        font=("Arial", 9), fill="#9e9e9e", justify=tk.CENTER
    )

    btn_browse = tk.Button(
        root, text="Вибрати відеофайл", command=open_browse_dialog,
        font=("Arial", 11, "bold"), bg="#0288D1", fg="white",
        activebackground="#0277BD", activeforeground="white",
        relief=tk.FLAT, padx=22, pady=7, cursor="hand2"
    )
    canvas.create_window(290, 245, window=btn_browse)

    canvas.bind("<Button-1>", open_browse_dialog)
    root.bind("<Control-v>", on_paste)
    root.bind("<Control-V>", on_paste)

    if has_dnd:
        def drop_handler(event):
            on_file_selected(event.data)
        canvas.drop_target_register(DND_FILES)
        canvas.dnd_bind('<<Drop>>', drop_handler)
        root.drop_target_register(DND_FILES)
        root.dnd_bind('<<Drop>>', drop_handler)

    root.mainloop()
    return selected_path[0] if selected_path else None


def is_window_open(win_name):
    try:
        return cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def draw_progress_overlay(base_img, frame_idx, total_frames, rows_written, elapsed, main_win):
    overlay = base_img.copy()
    h, w = overlay.shape[:2]

    box_w = min(680, w - 40)
    box_h = 200
    x1 = (w - box_w) // 2
    y1 = (h - box_h) // 2
    x2 = x1 + box_w
    y2 = y1 + box_h

    cv2.rectangle(overlay, (x1, y1), (x2, y2), (25, 25, 25), -1)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 220, 120), 2)

    progress = min(1.0, frame_idx / max(1, total_frames))
    proc_fps = frame_idx / max(elapsed, 1e-3)
    eta_sec = max(0.0, (total_frames - frame_idx) / max(proc_fps, 1e-3))

    cv2.putText(overlay, "FAST BATCH EXPORT IN PROGRESS...", (x1 + 24, y1 + 42),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 140), 2)

    bar_x1, bar_y1 = x1 + 24, y1 + 65
    bar_x2, bar_y2 = x2 - 24, y1 + 98
    cv2.rectangle(overlay, (bar_x1, bar_y1), (bar_x2, bar_y2), (65, 65, 65), -1)
    fill_x = bar_x1 + int((bar_x2 - bar_x1) * progress)
    cv2.rectangle(overlay, (bar_x1, bar_y1), (fill_x, bar_y2), (0, 200, 90), -1)
    cv2.rectangle(overlay, (bar_x1, bar_y1), (bar_x2, bar_y2), (200, 200, 200), 1)

    cv2.putText(overlay, f"{progress * 100:5.1f}%  |  Frame {frame_idx} / {total_frames}",
                (x1 + 24, y1 + 132), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (255, 255, 255), 2)
    cv2.putText(overlay, f"Speed: {proc_fps:.1f} fps  |  ETA: {eta_sec:.1f} s  |  Logged: {rows_written}",
                (x1 + 24, y1 + 160), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (190, 230, 255), 1)
    cv2.putText(overlay, "Press [ESC] or [Q] to cancel",
                (x1 + 24, y1 + 186), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (140, 140, 255), 1)

    cv2.imshow(main_win, overlay)


def fast_export_all_frames(
    video_path, main_win, preview_bg, total_frames, fps,
    angle_raw, init_w_mm, cx, search_w, top_y, bot_y, s_thresh, calibration_px
):
    batch_cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if not batch_cap.isOpened():
        batch_cap = cv2.VideoCapture(video_path)
    if not batch_cap.isOpened():
        return False, 0, 0.0, "ERROR: CANNOT OPEN VIDEO"

    ret, first_bgr = batch_cap.read()
    if not ret:
        batch_cap.release()
        return False, 0, 0.0, "ERROR: EMPTY VIDEO"

    h, w = first_bgr.shape[:2]
    if top_y >= bot_y:
        bot_y = min(h - 1, top_y + 10)
    roi_left = max(0, cx - search_w)
    roi_right = min(w, cx + search_w)

    morph_kernel = np.ones((15, 3), np.uint8)
    pad_y, pad_x = 8, 2
    my1 = max(0, top_y - pad_y)
    my2 = min(h, bot_y + pad_y)
    mx1 = max(0, roi_left - pad_x)
    mx2 = min(w, roi_right + pad_x)
    local_top = top_y - my1
    local_bot = bot_y - my1
    local_left = roi_left - mx1
    local_right = roi_right - mx1

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    angle_val = (angle_raw - 50) / 10.0
    need_rotate = abs(angle_val) > 1e-6
    rotation_matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle_val, 1.0) if need_rotate else None

    first_gray = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2GRAY)
    ring = np.empty((BUFFER_SIZE, h, w), dtype=np.uint8)
    ring[:] = first_gray

    batch_tracker = NeckTracker()
    local_calib_px = float(calibration_px) if calibration_px > 0 else 0.0
    if local_calib_px > 0:
        batch_tracker.reset(local_calib_px)

    start_time = time.perf_counter()
    last_ui_update = start_time
    frame_idx = 0
    rows_written = 0
    canceled = False

    with open(CSV_FILE, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame", "Time_sec", "Init_Width_mm", "Neck_Width_mm", "True_Strain"
        ])

        while True:
            if frame_idx > 0:
                ret, frame_bgr = batch_cap.read()
                if not ret:
                    break
                ring[frame_idx % BUFFER_SIZE] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

            gray_med = fast_temporal_median(ring)
            gray_rot = cv2.warpAffine(gray_med, rotation_matrix, (w, h)) if need_rotate else gray_med

            gray_clahe = clahe.apply(gray_rot)
            blur = cv2.GaussianBlur(gray_clahe, (5, 5), 0)
            sobelx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=5)
            abs_sobelx = np.abs(sobelx)
            sobel_8u = cv2.normalize(abs_sobelx, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            _, sobel_bin = cv2.threshold(sobel_8u, s_thresh, 255, cv2.THRESH_BINARY)

            sobel_roi_clean = cv2.morphologyEx(sobel_bin[my1:my2, mx1:mx2], cv2.MORPH_CLOSE, morph_kernel)
            roi_mask = sobel_roi_clean[local_top:local_bot, local_left:local_right] > 0

            res = detect_neck_from_roi_mask(roi_mask, top_y, roi_left)
            if res is not None:
                _, _, _, curr_y, curr_w_px, curr_lx, curr_rx = res

                if local_calib_px <= 0:
                    local_calib_px = curr_w_px
                    batch_tracker.reset(local_calib_px, curr_y, curr_lx, curr_rx)

                mm_per_pixel = init_w_mm / local_calib_px if local_calib_px > 0 else 0.0
                is_valid = (curr_w_px > local_calib_px * 0.12) and (curr_w_px < local_calib_px * 1.35)

                if is_valid and mm_per_pixel > 0:
                    stable_w_px, stable_y, _, _ = batch_tracker.update(curr_w_px, curr_y, curr_lx, curr_rx)
                    if stable_y is not None and stable_w_px != float('inf'):
                        measured_w_px = min(local_calib_px, stable_w_px)
                        neck_w_mm = measured_w_px * mm_per_pixel
                        true_strain = max(0.0, 2.0 * np.log(init_w_mm / max(neck_w_mm, 1e-4)))

                        writer.writerow(format_csv_row(
                            frame_idx, fps, init_w_mm, neck_w_mm, true_strain
                        ))
                        rows_written += 1

            frame_idx += 1

            now = time.perf_counter()
            if now - last_ui_update >= 0.15:
                draw_progress_overlay(preview_bg, frame_idx, total_frames, rows_written, now - start_time, main_win)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q'), ord('Q')) or not is_window_open(main_win):
                    canceled = True
                    break
                last_ui_update = now

    batch_cap.release()
    elapsed = time.perf_counter() - start_time
    avg_fps = frame_idx / max(elapsed, 1e-3)

    if canceled:
        print(f"Швидкий експорт скасовано на кадрі {frame_idx}. Збережено {rows_written} рядків у {CSV_FILE}.")
        return False, rows_written, elapsed, f"CANCELED ({rows_written} rows)"

    print(f"Швидкий експорт завершено за {elapsed:.1f} с ({avg_fps:.1f} fps). Записано {rows_written} рядків у {CSV_FILE}.")
    return True, rows_written, elapsed, f"LOG DONE: {rows_written} rows ({elapsed:.1f}s)"


def process_video(video_path):
    cap = cv2.VideoCapture(video_path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap = cv2.VideoCapture(video_path)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or np.isnan(fps):
        fps = 30.0

    ret, first_frame = cap.read()
    if not ret:
        print("Помилка: не вдалося декодувати відеофайл.")
        cap.release()
        return
    h, w = first_frame.shape[:2]

    init_csv()

    main_win = "Deformation Tracking (by Vladyslav Meluta)"
    mask_win = "Mask Debug (Sobel)"

    win_flags = cv2.WINDOW_NORMAL | getattr(cv2, "WINDOW_GUI_NORMAL", 0)
    cv2.namedWindow(main_win, win_flags)
    cv2.resizeWindow(main_win, 1280, 720)
    cv2.namedWindow(mask_win, win_flags)
    cv2.resizeWindow(mask_win, 640, 480)
    show_mask_win = True

    config = load_config()

    panel = ResizableControlPanel([
        ("Frame", 0, max(1, total_frames - 1), 0),
        ("Angle (x10)", 0, 100, config["Angle (x10)"]),
        ("Init W (mm)", 100, 300, init_w_to_slider(config.get("Init W (mm)", 2.0))),
        ("Center X", 0, max(1, w - 1), min(config["Center X"], w - 1)),
        ("Search W", 0, max(1, w // 2), min(config["Search W"], w // 2)),
        ("Scan Top Y", 0, max(1, h - 1), min(config["Scan Top Y"], h - 2)),
        ("Scan Bot Y", 0, max(1, h - 1), min(config["Scan Bot Y"], h - 1)),
        ("Sobel Thresh", 0, 255, config["Sobel Thresh"]),
    ])

    win_w, win_h = 1280, 720
    mask_w, mask_h = 640, 480

    ui_state = {
        "trigger_fast_export": False,
        "busy": False,
        "btn_rect": (win_w - 226, 14, win_w - 16, 52)
    }

    def on_mouse(event, x, y, flags, param):
        if ui_state["busy"]:
            return
        if panel.handle_mouse(event, x, y, flags):
            return
        if event == cv2.EVENT_LBUTTONDOWN:
            bx1, by1, bx2, by2 = ui_state["btn_rect"]
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                ui_state["trigger_fast_export"] = True

    cv2.setMouseCallback(main_win, on_mouse)

    frame_buffer = deque(maxlen=BUFFER_SIZE)
    tracker = NeckTracker()

    is_paused = True
    saved_msg_timer = 0
    msg_text = ""
    current_frame = 0
    calibration_px = 0.0
    prev_slider_state = None

    morph_kernel = np.ones((15, 3), np.uint8)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

    for _ in range(BUFFER_SIZE):
        frame_buffer.append(first_frame)

    while True:
        if not is_window_open(main_win):
            break

        win_w, win_h = get_window_size(main_win, win_w, win_h)
        video_h, panel_h = panel.compute_heights(win_h)

        trackbar_frame = panel.get("Frame")
        angle_raw = panel.get("Angle (x10)")
        init_w_mm = panel.get("Init W (mm)") / 100.0
        cx = panel.get("Center X")
        search_w = panel.get("Search W")
        top_y = min(panel.get("Scan Top Y"), h - 2)
        bot_y = min(panel.get("Scan Bot Y"), h - 1)
        s_thresh = panel.get("Sobel Thresh")

        current_slider_state = (angle_raw, cx, search_w, top_y, bot_y, s_thresh)

        if (is_paused and trackbar_frame != current_frame) or (not is_paused and abs(trackbar_frame - current_frame) > 1):
            cap.set(cv2.CAP_PROP_POS_FRAMES, trackbar_frame)
            ret, frame = cap.read()
            if ret:
                current_frame = trackbar_frame
                frame_buffer.clear()
                for _ in range(BUFFER_SIZE):
                    frame_buffer.append(frame)
                if current_frame == 0:
                    calibration_px = 0.0
                tracker.reset(calibration_px if calibration_px > 0 else None)
        elif not is_paused:
            ret, frame = cap.read()
            if ret:
                current_frame += 1
                panel.set("Frame", current_frame)
                frame_buffer.append(frame)
            else:
                is_paused = True

        stack = np.array(frame_buffer)
        temporal_median = fast_temporal_median(stack)

        angle_val = (angle_raw - 50) / 10.0
        if abs(angle_val) > 1e-6:
            rotation_matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle_val, 1.0)
            median_rotated = cv2.warpAffine(temporal_median, rotation_matrix, (w, h))
        else:
            median_rotated = temporal_median

        debug_frame = median_rotated.copy()

        gray = cv2.cvtColor(median_rotated, cv2.COLOR_BGR2GRAY)
        gray_clahe = clahe.apply(gray)
        blur = cv2.GaussianBlur(gray_clahe, (5, 5), 0)

        sobelx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=5)
        abs_sobelx = np.abs(sobelx)
        sobel_8u = cv2.normalize(abs_sobelx, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)

        _, sobel_bin = cv2.threshold(sobel_8u, s_thresh, 255, cv2.THRESH_BINARY)
        sobel_clean = cv2.morphologyEx(sobel_bin, cv2.MORPH_CLOSE, morph_kernel)

        if show_mask_win:
            if is_window_open(mask_win):
                mask_w, mask_h = get_window_size(mask_win, mask_w, mask_h)
                mask_display, _, _, _ = fit_image_keep_ratio(sobel_clean, mask_w, mask_h, bg_color=20)
                cv2.imshow(mask_win, mask_display)
            else:
                show_mask_win = False

        if top_y >= bot_y:
            bot_y = min(h - 1, top_y + 10)

        roi_left = max(0, cx - search_w)
        roi_right = min(w, cx + search_w)

        cv2.rectangle(debug_frame, (roi_left, top_y), (roi_right, bot_y), (0, 255, 0), 2)

        roi_mask = sobel_clean[top_y:bot_y, roi_left:roi_right] > 0
        detect_res = detect_neck_from_roi_mask(roi_mask, top_y, roi_left)
        current_neck_width_px = 0.0
        hud_neck_mm = None
        hud_true_strain = None

        if detect_res is not None:
            (
                specimen_y, left_x_smooth, right_x_smooth,
                current_neck_y, current_neck_width_px, current_lx, current_rx
            ) = detect_res

            if calibration_px <= 0 or (current_frame == 0 and current_slider_state != prev_slider_state):
                calibration_px = current_neck_width_px
                tracker.reset(calibration_px, current_neck_y, current_lx, current_rx)
                prev_slider_state = current_slider_state

            mm_per_pixel = init_w_mm / calibration_px if calibration_px > 0 else 0.0

            is_valid_contour = (
                (current_neck_width_px > calibration_px * 0.12)
                and (current_neck_width_px < calibration_px * 1.35)
            )

            if is_valid_contour:
                stable_w_px, stable_y, stable_lx, stable_rx = tracker.update(
                    current_neck_width_px, current_neck_y, current_lx, current_rx
                )
            else:
                stable_w_px = tracker.min_width_px
                stable_y = tracker.best_y
                stable_lx = tracker.best_lx
                stable_rx = tracker.best_rx

            if stable_y is not None and stable_w_px != float('inf') and mm_per_pixel > 0:
                measured_w_px = min(calibration_px, stable_w_px)
                neck_w_mm = measured_w_px * mm_per_pixel
                true_strain = max(0.0, 2.0 * np.log(init_w_mm / max(neck_w_mm, 1e-4)))

                hud_neck_mm = neck_w_mm
                hud_true_strain = true_strain

                if not is_paused and current_frame > 0 and is_valid_contour:
                    log_to_csv(current_frame, fps, init_w_mm, neck_w_mm, true_strain)

                for i in range(0, len(specimen_y), 3):
                    cv2.circle(debug_frame, (int(left_x_smooth[i]), int(specimen_y[i])), 1, (0, 0, 255), -1)
                    cv2.circle(debug_frame, (int(right_x_smooth[i]), int(specimen_y[i])), 1, (0, 0, 255), -1)

                if stable_lx is not None and stable_rx is not None:
                    cv2.line(debug_frame, (int(stable_lx), stable_y), (int(stable_rx), stable_y), (255, 0, 0), 3)
                    cv2.circle(debug_frame, (int(stable_lx), stable_y), 4, (0, 255, 0), -1)
                    cv2.circle(debug_frame, (int(stable_rx), stable_y), 4, (0, 255, 0), -1)

        canvas = np.full((win_h, win_w, 3), (18, 18, 18), dtype=np.uint8)
        video_view, _, _, _ = fit_image_keep_ratio(debug_frame, win_w, video_h, bg_color=(18, 18, 18))
        canvas[0:video_h, 0:win_w] = video_view

        if hud_neck_mm is not None and hud_true_strain is not None:
            put_text_shadow(canvas, f"Neck D: {hud_neck_mm:.3f} mm", (18, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 110, 60), 2)
            put_text_shadow(canvas, f"True Strain: {hud_true_strain:.3f}", (18, 68),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 160, 40), 2)

        if video_h >= 120:
            put_text_shadow(canvas, f"Base D0: {init_w_mm:.2f} mm = {calibration_px:.1f} px",
                            (18, max(95, video_h - 38)), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1)
            if is_paused:
                hint_scale = 0.50 if win_w >= 900 else 0.40
                put_text_shadow(
                    canvas,
                    "PAUSED - [SPACE] PLAY | [F] FAST LOG | [C] RECALIB | [A] AUTO-ROI | [M] MASK | [S] SAVE",
                    (18, max(112, video_h - 12)), cv2.FONT_HERSHEY_SIMPLEX, hint_scale, (0, 255, 255), 1
                )

        btn_w, btn_h = 210, 38
        bx1 = max(10, win_w - btn_w - 16)
        by1 = 14
        bx2 = bx1 + btn_w
        by2 = by1 + btn_h
        ui_state["btn_rect"] = (bx1, by1, bx2, by2)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (40, 150, 40), -1)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (220, 255, 220), 2)
        cv2.putText(canvas, "FAST LOG ALL [F]", (bx1 + 14, by1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 2, cv2.LINE_AA)

        if saved_msg_timer > 0:
            (mtw, mth), _ = cv2.getTextSize(msg_text, cv2.FONT_HERSHEY_SIMPLEX, 0.95, 2)
            mx = max(20, (win_w - mtw) // 2)
            my = max(40, (video_h + mth) // 2)
            put_text_shadow(canvas, msg_text, (mx, my), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2)
            saved_msg_timer -= 1

        panel.draw(canvas, video_h, win_w, panel_h)

        cv2.imshow(main_win, canvas)

        wait_ms = 10 if (panel.dragging_splitter or panel.active_slider is not None) else 25
        key = cv2.waitKey(wait_ms) & 0xFF

        if not is_window_open(main_win) or key in (ord('q'), ord('Q'), 27):
            break
        elif key == ord(' '):
            is_paused = not is_paused
        elif key in (ord('f'), ord('F')) or ui_state["trigger_fast_export"]:
            ui_state["trigger_fast_export"] = False
            ui_state["busy"] = True
            is_paused = True

            _, _, _, result_msg = fast_export_all_frames(
                video_path=video_path,
                main_win=main_win,
                preview_bg=canvas,
                total_frames=total_frames,
                fps=fps,
                angle_raw=angle_raw,
                init_w_mm=init_w_mm,
                cx=cx,
                search_w=search_w,
                top_y=top_y,
                bot_y=bot_y,
                s_thresh=s_thresh,
                calibration_px=calibration_px,
            )

            ui_state["busy"] = False
            msg_text = result_msg
            saved_msg_timer = 50
        elif key in (ord('m'), ord('M')):
            show_mask_win = not show_mask_win
            if show_mask_win:
                cv2.namedWindow(mask_win, win_flags)
                cv2.resizeWindow(mask_win, mask_w, mask_h)
            else:
                try:
                    cv2.destroyWindow(mask_win)
                except cv2.error:
                    pass
        elif key in (ord('s'), ord('S')):
            save_config(panel)
            msg_text = "CONFIG SAVED!"
            saved_msg_timer = 25
        elif key in (ord('c'), ord('C')):
            if current_neck_width_px > 0:
                calibration_px = float(current_neck_width_px)
                tracker.reset(calibration_px, current_neck_y, current_lx, current_rx)
                msg_text = f"CALIBRATED: {calibration_px:.1f} px (0.0%)"
                saved_msg_timer = 30
        elif key in (ord('a'), ord('A')):
            margin = int(w * 0.15)
            slice_y1 = int(h * 0.45)
            slice_y2 = int(h * 0.55)
            roi_slice = sobel_clean[slice_y1:slice_y2, margin:w - margin]
            profile = np.mean(roi_slice, axis=0)
            peaks = np.where(profile > 100)[0]
            if len(peaks) > 0:
                lx = peaks[0] + margin
                rx = peaks[-1] + margin
                new_cx = (lx + rx) // 2
                new_search_w = min(int((rx - lx) / 2 + 60), w // 2)
                panel.set("Center X", new_cx)
                panel.set("Search W", new_search_w)
                if current_neck_width_px > 0:
                    calibration_px = float(current_neck_width_px)
                    tracker.reset(calibration_px, current_neck_y, current_lx, current_rx)
                save_config(panel)
                msg_text = "AUTO-ALIGNED & CALIBRATED!"
                saved_msg_timer = 30

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        target_video = sys.argv[1]
    else:
        target_video = select_video_file_gui()

    if target_video and os.path.isfile(target_video):
        process_video(target_video)
    else:
        print("Роботу завершено (файл не обрано).")

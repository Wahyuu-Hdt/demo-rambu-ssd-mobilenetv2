"""
Demo Aplikasi Deteksi Rambu Lalu Lintas & Peringatan Dini (ADAS Dashboard UI)
Model : SSD MobileNetV2 (TFLite FP16 / INT8 / FP32, 320x320)
Modul : Klasifikasi Warna Lampu Lalu Lintas (HSV Kontras Spasial) + Aturan Prioritas + Peringatan Suara
"""

import io
import json
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

# --- Loader Interpreter TFLite (kompatibel ai-edge-litert, tflite-runtime, & tensorflow) ---
Interpreter = None
INTERPRETER_BACKEND = ""
for _mod, _name in [
    ("ai_edge_litert.interpreter", "ai-edge-litert"),
    ("tflite_runtime.interpreter", "tflite-runtime"),
    ("tensorflow.lite", "tensorflow.lite"),
]:
    try:
        if _mod == "tensorflow.lite":
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
        else:
            Interpreter = __import__(_mod, fromlist=["Interpreter"]).Interpreter
        INTERPRETER_BACKEND = _name
        break
    except Exception:
        continue

# --- Konfigurasi Model, Kelas, HSV Final, & Aturan Prioritas ---
CLASSES = ["trafficlight", "stop", "speedlimit", "crosswalk"]
CLASS_LABELS_ID = {
    "trafficlight": "Lampu Lalu Lintas",
    "stop": "Rambu Stop",
    "speedlimit": "Batas Kecepatan",
    "crosswalk": "Penyeberangan",
}
DEFAULT_THR = 0.40

HSV_CFG = {
    "merah":  [((0, 90, 80), (13, 255, 255)), ((165, 90, 80), (179, 255, 255))],
    "kuning": [((14, 100, 120), (36, 255, 255))],
    "hijau":  [((42, 85, 130), (96, 255, 255))],
}
MIN_RATIO = 0.01
MIN_MARGIN = 1.4

RULES = {
    ("trafficlight", "merah"):       ("LAMPU MERAH! BERHENTI", 1),
    ("trafficlight", "kuning"):      ("LAMPU KUNING! HATI-HATI", 2),
    ("trafficlight", "hijau"):       ("LAMPU HIJAU TERDETEKSI, TETAP WASPADA", 3),
    ("trafficlight", "tidak jelas"): ("LAMPU LALU LINTAS TERDETEKSI, WASPADA", 2),
    ("stop", None):                  ("RAMBU STOP! BERHENTI", 1),
    ("speedlimit", None):            ("PERHATIKAN BATAS KECEPATAN", 2),
    ("crosswalk", None):             ("ADA PENYEBERANGAN, PELANKAN KENDARAAN", 2),
}

BANNER_COL = {
    1: (220, 38, 38),   # Prioritas 1: Merah (bahaya / wajib berhenti)
    2: (234, 179, 8),   # Prioritas 2: Kuning (waspada)
    3: (22, 163, 74),   # Prioritas 3: Hijau (aman / jalan)
}


# --- Fungsi Klasifikasi Warna HSV (dengan Kontras Spasial Vertikal) ---
def color_masks(crop_rgb: np.ndarray) -> dict:
    h, w = crop_rgb.shape[:2]
    mx, my = int(w * 0.16), int(h * 0.06)
    inner = crop_rgb[my:max(my + 1, h - my), mx:max(mx + 1, w - mx)]
    scale = 32.0 / max(1, min(inner.shape[:2]))
    resized = cv2.resize(
        inner,
        (max(8, int(inner.shape[1] * scale)), max(8, int(inner.shape[0] * scale))),
    )
    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)

    v = hsv[:, :, 2]
    v_thr = max(100, int(np.percentile(v, 80)))
    bright = (v >= v_thr).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)

    masks = {}
    for name, ranges in HSV_CFG.items():
        m = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in ranges:
            m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
        m = cv2.bitwise_and(m, bright)
        if min(inner.shape[:2]) >= 24:
            m = cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel)
        masks[name] = m
    return masks


def classify_light(crop_rgb: np.ndarray):
    if crop_rgb.size == 0 or min(crop_rgb.shape[:2]) < 4:
        return "tidak jelas", {"merah": 0.0, "kuning": 0.0, "hijau": 0.0}
    h, w = crop_rgb.shape[:2]
    masks = color_masks(crop_rgb)

    if h >= 1.35 * w:
        mh = next(iter(masks.values())).shape[0]
        t1, t2 = max(1, mh // 3), max(2, (2 * mh) // 3)
        ratio = {}
        for k, m in masks.items():
            r_top = float(m[:t1].mean() / 255.0)
            r_mid = float(m[t1:t2].mean() / 255.0)
            r_bot = float(m[t2:].mean() / 255.0)
            if k == "merah":
                target, other = r_top, 0.5 * (r_mid + r_bot)
            elif k == "kuning":
                target, other = r_mid, 0.5 * (r_top + r_bot)
            else:
                target, other = r_bot, 0.5 * (r_top + r_mid)
            ratio[k] = max(0.0, target - other) if target >= 1.5 * other else 0.0
    else:
        ratio = {k: float(m.mean() / 255.0) for k, m in masks.items()}

    ranked = sorted(ratio.items(), key=lambda kv: -kv[1])
    best_name, best_val = ranked[0]
    second_val = ranked[1][1]
    if best_val < MIN_RATIO or (second_val > 0 and best_val / second_val < MIN_MARGIN):
        return "tidak jelas", ratio
    return best_name, ratio


# --- Wrapper Detektor TFLite ---
class TFLiteRoadSignDetector:
    def __init__(self, model_path: str):
        if Interpreter is None:
            raise RuntimeError(
                "Interpreter TFLite tidak ditemukan. Install salah satu: "
                "ai-edge-litert, tflite-runtime, atau tensorflow."
            )
        self.interp = Interpreter(model_path=model_path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.outs = self.interp.get_output_details()
        self.in_h = int(self.inp["shape"][1])
        self.in_w = int(self.inp["shape"][2])

        self.idx_boxes = next(
            i for i, o in enumerate(self.outs) if len(o["shape"]) == 3 and o["shape"][-1] == 4
        )
        idx_2d = [i for i, o in enumerate(self.outs) if len(o["shape"]) == 2]
        assert len(idx_2d) == 2, f"Bentuk output TFLite tidak terduga: {[o['shape'] for o in self.outs]}"

        dummy = np.zeros((1, self.in_h, self.in_w, 3), dtype=self.inp["dtype"])
        self.interp.set_tensor(self.inp["index"], dummy)
        self.interp.invoke()
        a = self.interp.get_tensor(self.outs[idx_2d[0]]["index"])[0]
        b = self.interp.get_tensor(self.outs[idx_2d[1]]["index"])[0]
        a_is_int = np.allclose(a, np.round(a))
        b_is_int = np.allclose(b, np.round(b))
        if a_is_int and not b_is_int:
            self.idx_scores, self.idx_classes = idx_2d[1], idx_2d[0]
        elif b_is_int and not a_is_int:
            self.idx_scores, self.idx_classes = idx_2d[0], idx_2d[1]
        else:
            self.idx_scores = idx_2d[0]
            self.idx_classes = idx_2d[1]

    def detect(self, img_rgb: np.ndarray, thr_map: dict):
        h, w = img_rgb.shape[:2]
        x = cv2.resize(img_rgb, (self.in_w, self.in_h)).astype(np.float32)
        if self.inp["dtype"] == np.float32:
            x = (x - 127.5) / 127.5
        else:
            x = x.astype(self.inp["dtype"])

        self.interp.set_tensor(self.inp["index"], x[None])
        self.interp.invoke()

        boxes = self.interp.get_tensor(self.outs[self.idx_boxes]["index"])[0]
        scores = self.interp.get_tensor(self.outs[self.idx_scores]["index"])[0]
        classes = self.interp.get_tensor(self.outs[self.idx_classes]["index"])[0]

        results = []
        for b, s, c in zip(boxes, scores, classes):
            cid = int(round(float(c)))
            if 0 <= cid < len(CLASSES):
                cls_name = CLASSES[cid]
                if float(s) >= thr_map[cls_name]:
                    x1 = max(0, min(w, int(round(b[1] * w))))
                    y1 = max(0, min(h, int(round(b[0] * h))))
                    x2 = max(0, min(w, int(round(b[3] * w))))
                    y2 = max(0, min(h, int(round(b[2] * h))))
                    if x2 > x1 and y2 > y1:
                        results.append(dict(cls=cls_name, score=float(s), box=(x1, y1, x2, y2)))
        return sorted(results, key=lambda d: -d["score"])


def analyze_frame(detector: TFLiteRoadSignDetector, img_rgb: np.ndarray, thr_map: dict):
    t0 = time.perf_counter()
    dets = detector.detect(img_rgb, thr_map)
    for d in dets:
        if d["cls"] == "trafficlight":
            x1, y1, x2, y2 = d["box"]
            warna, ratio = classify_light(img_rgb[y1:y2, x1:x2])
            d["warna"] = warna
            d["color_ratio"] = ratio
        else:
            d["warna"] = None
            d["color_ratio"] = None
        d["pesan"], d["prio"] = RULES.get((d["cls"], d["warna"]), ("RAMBU TERDETEKSI, WASPADA", 2))
    dets = sorted(dets, key=lambda d: (d["prio"], -d["score"]))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return dets, elapsed_ms


def draw_overlay(img_rgb: np.ndarray, dets: list, elapsed_ms: float | None = None) -> np.ndarray:
    im = img_rgb.copy()
    h, w = im.shape[:2]
    font_scale = max(0.45, min(0.8, w / 640.0))
    thick = max(1, int(round(w / 320.0)))

    for d in dets:
        x1, y1, x2, y2 = d["box"]
        col_box = BANNER_COL.get(d["prio"], (80, 80, 80))
        cv2.rectangle(im, (x1, y1), (x2, y2), col_box, thick + 1)
        tag = f"{d['cls']}" + (f" ({d['warna']})" if d.get("warna") else "") + f" {d['score']:.2f}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thick)
        ty = max(th + 34, y1 - 6)
        cv2.rectangle(im, (x1, ty - th - 4), (min(w, x1 + tw + 6), ty + 2), col_box, -1)
        cv2.putText(im, tag, (x1 + 3, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thick, cv2.LINE_AA)

    if dets:
        top = dets[0]
        col = BANNER_COL.get(top["prio"], (80, 80, 80))
        banner_h = max(30, int(h * 0.08))
        cv2.rectangle(im, (0, 0), (w, banner_h), col, -1)
        cv2.putText(
            im, top["pesan"], (10, int(banner_h * 0.7)),
            cv2.FONT_HERSHEY_SIMPLEX, max(0.5, font_scale), (255, 255, 255), thick, cv2.LINE_AA,
        )

    if elapsed_ms is not None:
        fps_txt = f"{elapsed_ms:.1f} ms ({1000.0 / max(0.1, elapsed_ms):.1f} FPS)"
        cv2.putText(
            im, fps_txt, (10, h - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 120), 2, cv2.LINE_AA,
        )
    return im


@st.cache_data(show_spinner=False)
def synthesize_audio_bytes(text: str) -> bytes | None:
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text.lower(), lang="id").write_to_fp(buf)
        return buf.getvalue()
    except Exception:
        return None


def render_audio_alert(text: str, use_browser_tts: bool = False):
    if not text:
        return
    audio_bytes = synthesize_audio_bytes(text)
    if audio_bytes is not None and not use_browser_tts:
        st.audio(audio_bytes, format="audio/mp3", autoplay=True)
    else:
        safe_txt = json.dumps(text.lower())
        st.components.v1.html(
            f"""
            <script>
              const u = new SpeechSynthesisUtterance({safe_txt});
              u.lang = "id-ID";
              window.speechSynthesis.cancel();
              window.speechSynthesis.speak(u);
            </script>
            """,
            height=0,
        )


@st.cache_resource(show_spinner="Memuat model TFLite...")
def load_detector(model_path: str) -> TFLiteRoadSignDetector:
    return TFLiteRoadSignDetector(model_path)


def load_default_thresholds() -> dict:
    thr_file = Path("best_thr.json")
    if thr_file.exists():
        try:
            data = json.loads(thr_file.read_text(encoding="utf-8"))
            if all(c in data for c in CLASSES):
                return {c: float(data[c]) for c in CLASSES}
        except Exception:
            pass
    return {c: DEFAULT_THR for c in CLASSES}


# ============================ KONFIGURASI HALAMAN & CSS MODERN ============================
st.set_page_config(
    page_title="RoadSign AI — SSD MobileNetV2",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Global spacing & typography */
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; max-width: 1240px; }

    /* Hero Header ADAS */
    .hero-card {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #0f4c5c 100%);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 18px;
        padding: 1.6rem 2rem;
        color: #f8fafc;
        margin-bottom: 1.3rem;
        box-shadow: 0 10px 28px rgba(15, 23, 42, 0.18);
    }
    .hero-title {
        font-size: 1.85rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #cbd5e1;
        margin: 0 0 0.95rem 0;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.45rem; }
    .pill {
        display: inline-block;
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 600;
        background: rgba(255, 255, 255, 0.11);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: #e2e8f0;
    }
    .pill-accent {
        background: rgba(16, 185, 129, 0.2);
        border-color: rgba(52, 211, 153, 0.4);
        color: #6ee7b7;
    }

    /* Metric KPI Cards */
    .kpi-card {
        background: rgba(248, 250, 252, 0.04);
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-left: 4px solid #0ea5e9;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.8rem;
    }
    .kpi-label { font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.05em; opacity: 0.72; font-weight: 600; }
    .kpi-val { font-size: 1.45rem; font-weight: 800; margin-top: 0.15rem; }

    /* Dynamic Alert Banner */
    .alert-box {
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin: 0.9rem 0 1rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        font-weight: 700;
        letter-spacing: 0.01em;
    }
    .alert-p1 { background: linear-gradient(90deg, #991b1b, #dc2626); color: #fff; box-shadow: 0 6px 20px rgba(220,38,38,0.28); }
    .alert-p2 { background: linear-gradient(90deg, #b45309, #eab308); color: #111827; box-shadow: 0 6px 20px rgba(234,179,8,0.22); }
    .alert-p3 { background: linear-gradient(90deg, #166534, #16a34a); color: #fff; box-shadow: 0 6px 20px rgba(22,163,74,0.22); }
    .alert-badge {
        font-size: 0.74rem;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        background: rgba(0, 0, 0, 0.22);
        color: inherit;
    }

    /* Rounded images & tabs */
    [data-testid="stImage"] img { border-radius: 12px; box-shadow: 0 4px 16px rgba(0,0,0,0.12); }
    .stTabs [data-baseweb="tab-list"] { gap: 0.5rem; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }

    /* Footer */
    .app-footer {
        margin-top: 2.2rem;
        padding-top: 0.9rem;
        border-top: 1px solid rgba(148, 163, 184, 0.2);
        font-size: 0.8rem;
        opacity: 0.7;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_kpi_row(n_det: int, top_prio: int | None, ms: float):
    fps = 1000.0 / max(0.1, ms)
    if top_prio == 1:
        status_txt, status_col = "BAHAYA (P1)", "#ef4444"
    elif top_prio == 2:
        status_txt, status_col = "WASPADA (P2)", "#eab308"
    elif top_prio == 3:
        status_txt, status_col = "AMAN (P3)", "#22c55e"
    else:
        status_txt, status_col = "TIDAK ADA RAMBU", "#64748b"

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            f'<div class="kpi-card" style="border-left-color:#38bdf8;">'
            f'<div class="kpi-label">Objek Terdeteksi</div><div class="kpi-val">{n_det} Rambu</div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="kpi-card" style="border-left-color:{status_col};">'
            f'<div class="kpi-label">Status Prioritas</div><div class="kpi-val" style="color:{status_col};">{status_txt}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="kpi-card" style="border-left-color:#a855f7;">'
            f'<div class="kpi-label">Latency Inferensi</div><div class="kpi-val">{ms:.1f} ms</div></div>',
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            f'<div class="kpi-card" style="border-left-color:#10b981;">'
            f'<div class="kpi-label">Kecepatan</div><div class="kpi-val">{fps:.1f} FPS</div></div>',
            unsafe_allow_html=True,
        )


def render_alert_banner(top: dict):
    prio = top["prio"]
    cls = {1: "alert-p1", 2: "alert-p2", 3: "alert-p3"}.get(prio, "alert-p2")
    icon = {1: "🛑", 2: "⚠️", 3: "✅"}.get(prio, "⚠️")
    st.markdown(
        f'<div class="alert-box {cls}">'
        f'<span>{icon} &nbsp;{top["pesan"]}</span>'
        f'<span class="alert-badge">PRIORITAS {prio} · CONF {top["score"]*100:.1f}%</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# --- Sidebar: Model & Pengaturan ---
with st.sidebar:
    st.markdown("### ⚙️ Konfigurasi Sistem")
    local_models = sorted([str(p) for p in Path(".").glob("*.tflite")])
    preferred = next((m for m in local_models if "fp16" in m.lower()), local_models[0] if local_models else None)

    model_path = None
    if local_models:
        default_idx = local_models.index(preferred) if preferred in local_models else 0
        model_path = st.selectbox("Model TFLite lokal", local_models, index=default_idx)
    else:
        st.info("Taruh `model_rambu_fp16.tflite` di folder `app.py`, atau unggah di bawah.")

    uploaded_model = st.file_uploader("Unggah model `.tflite` lain", type=["tflite"])
    if uploaded_model is not None:
        tmp_model = Path(tempfile.gettempdir()) / uploaded_model.name
        tmp_model.write_bytes(uploaded_model.read())
        model_path = str(tmp_model)

    st.divider()
    st.markdown("### 🎯 Threshold Confidence")
    default_thrs = load_default_thresholds()
    per_class_mode = st.toggle("Atur per kelas", value=False)
    if per_class_mode:
        thr_map = {
            c: st.slider(f"{CLASS_LABELS_ID[c]} (`{c}`)", 0.10, 0.90, float(default_thrs[c]), 0.05)
            for c in CLASSES
        }
    else:
        g_thr = st.slider("Threshold global", 0.10, 0.90, float(default_thrs["trafficlight"]), 0.05)
        thr_map = {c: g_thr for c in CLASSES}

    st.divider()
    st.markdown("### 🔊 Peringatan Suara")
    enable_audio = st.toggle("Aktifkan audio otomatis", value=True)
    offline_tts = st.toggle("Mode offline (Browser TTS)", value=False)

if model_path is None:
    st.warning("Belum ada model `.tflite` yang dimuat. Silakan unggah `model_rambu_fp16.tflite` melalui sidebar.")
    st.stop()

detector = load_detector(model_path)
size_mb = os.path.getsize(model_path) / 1e6

with st.sidebar:
    st.divider()
    st.markdown(
        f"**Status Model Aktif**\n"
        f"- File: `{Path(model_path).name}`\n"
        f"- Ukuran: `{size_mb:.1f} MB` | Input: `{detector.in_w}×{detector.in_h}`\n"
        f"- Runtime: `{INTERPRETER_BACKEND or 'unknown'}`"
    )

# --- Hero Header ---
st.markdown(
    f"""
    <div class="hero-card">
      <div class="hero-title">🚦 RoadSign AI — Deteksi Rambu & Peringatan Dini</div>
      <div class="hero-sub">
        Sistem pengenalan rambu lalu lintas berbasis <b>SSD MobileNetV2 (TFLite)</b> dengan klasifikasi warna lampu
        <b>HSV Kontras Spasial</b> dan peringatan suara prioritas bertingkat.
      </div>
      <div class="pill-row">
        <span class="pill pill-accent">● Model Aktif: {Path(model_path).name} ({size_mb:.1f} MB)</span>
        <span class="pill">Input {detector.in_w}×{detector.in_h}</span>
        <span class="pill">4 Kelas: Trafficlight · Stop · Speedlimit · Crosswalk</span>
        <span class="pill">HSV Spatial-Contrast Filter</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- 3 Tab Mode Demo ---
tab_img, tab_vid, tab_cam = st.tabs(["🖼️ Upload Gambar", "🎬 Video Dashcam", "📷 Webcam / Kamera"])

# --- TAB 1: UPLOAD GAMBAR ---
with tab_img:
    up_img = st.file_uploader(
        "Pilih atau seret gambar rambu lalu lintas ke sini (PNG / JPG)",
        type=["png", "jpg", "jpeg"],
    )
    if up_img is None:
        st.info("Unggah gambar jalan raya atau rambu lalu lintas untuk memulai deteksi, inspeksi HSV, dan peringatan suara.")
    else:
        pil_im = Image.open(up_img).convert("RGB")
        img_rgb = np.array(pil_im)
        dets, ms = analyze_frame(detector, img_rgb, thr_map)
        vis = draw_overlay(img_rgb, dets, elapsed_ms=ms)

        render_kpi_row(len(dets), dets[0]["prio"] if dets else None, ms)

        if dets:
            render_alert_banner(dets[0])
            if enable_audio:
                render_audio_alert(dets[0]["pesan"], use_browser_tts=offline_tts)

        col1, col2 = st.columns(2, gap="medium")
        with col1:
            st.markdown("##### Gambar Asli")
            st.image(img_rgb, use_container_width=True)
        with col2:
            st.markdown("##### Hasil Deteksi & Overlay")
            st.image(vis, use_container_width=True)

        if dets:
            st.markdown("##### 📋 Rincian Objek Terdeteksi")
            rows = [
                {
                    "Kelas": f"{CLASS_LABELS_ID[d['cls']]} ({d['cls']})",
                    "Confidence": f"{d['score']*100:.1f}%",
                    "Warna HSV": (d["warna"] or "-").upper(),
                    "Prioritas": f"P{d['prio']}",
                    "Pesan Peringatan": d["pesan"],
                    "BBox (x1,y1,x2,y2)": str(d["box"]),
                }
                for d in dets
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            # Panel Inspeksi HSV khusus jika ada trafficlight (bagus untuk penjelasan PCD ke dosen)
            tl_dets = [d for d in dets if d["cls"] == "trafficlight" and d.get("color_ratio")]
            if tl_dets:
                with st.expander(f"🔬 Inspeksi Detail Crop & Skor Kontras HSV ({len(tl_dets)} lampu lalu lintas)", expanded=True):
                    cols_tl = st.columns(min(3, len(tl_dets)))
                    for i, d in enumerate(tl_dets):
                        x1, y1, x2, y2 = d["box"]
                        crop = img_rgb[y1:y2, x1:x2]
                        r = d["color_ratio"]
                        with cols_tl[i % len(cols_tl)]:
                            st.image(crop, caption=f"#{i+1} → {d['warna'].upper()} (conf {d['score']:.2f})", width=130)
                            for cname, emoji in [("merah", "🔴"), ("kuning", "🟡"), ("hijau", "🟢")]:
                                val = min(1.0, float(r.get(cname, 0.0)))
                                st.progress(val, text=f"{emoji} {cname.capitalize()}: {r.get(cname, 0.0):.3f}")
        else:
            st.info("Tidak ada rambu yang terdeteksi di atas threshold saat ini. Coba turunkan slider threshold di sidebar.")

# --- TAB 2: UPLOAD VIDEO ---
with tab_vid:
    col_v1, col_v2 = st.columns([3, 1])
    with col_v1:
        up_vid = st.file_uploader("Unggah video dashcam / jalan raya (MP4 / AVI / MOV)", type=["mp4", "avi", "mov"])
    with col_v2:
        frame_skip = st.slider("Proses tiap N frame", 1, 5, 2, help="Naikkan nilai ini agar pemrosesan video lebih cepat.")

    if up_vid is not None and st.button("▶️ Mulai Deteksi Video", type="primary", use_container_width=True):
        in_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=Path(up_vid.name).suffix)
        in_tmp.write(up_vid.read())
        in_tmp.close()

        cap = cv2.VideoCapture(in_tmp.name)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 25.0
        w_in = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        out_path = str(Path(tempfile.gettempdir()) / "hasil_deteksi_rambu.mp4")
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in / frame_skip, (w_in, h_in))

        frame_slot = st.empty()
        prog = st.progress(0.0)
        stat_slot = st.empty()

        idx, lat_list, last_msg = 0, [], ""
        while cap.isOpened():
            ok, frame_bgr = cap.read()
            if not ok:
                break
            idx += 1
            if idx % frame_skip != 0:
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            dets, ms = analyze_frame(detector, frame_rgb, thr_map)
            lat_list.append(ms)
            vis = draw_overlay(frame_rgb, dets, elapsed_ms=ms)
            writer.write(cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            frame_slot.image(vis, use_container_width=True)
            prog.progress(min(1.0, idx / total_frames))
            if dets:
                last_msg = dets[0]["pesan"]
            stat_slot.caption(
                f"Frame {idx}/{total_frames} · Rata-rata: {np.mean(lat_list):.1f} ms "
                f"({1000.0/max(0.1, np.mean(lat_list)):.1f} FPS) · Peringatan terakhir: {last_msg or '-'}"
            )

        cap.release()
        writer.release()
        os.unlink(in_tmp.name)

        st.success(f"Selesai memproses {len(lat_list)} frame (rata-rata {np.mean(lat_list):.1f} ms/frame).")
        with open(out_path, "rb") as vf:
            st.download_button("⬇️ Unduh Video Hasil Deteksi (.mp4)", vf, file_name="hasil_deteksi_rambu.mp4", mime="video/mp4")

# --- TAB 3: WEBCAM / KAMERA ---
with tab_cam:
    cam_mode = st.radio(
        "Pilih Mode Kamera",
        ["📸 Ambil Foto (Browser Camera — cocok untuk Cloud & HP)", "🎥 Streaming Lokal (OpenCV — khusus laptop lokal)"],
        horizontal=True,
    )

    if cam_mode.startswith("📸"):
        snap = st.camera_input("Arahkan kamera ke rambu lalu lintas")
        if snap is not None:
            img_rgb = np.array(Image.open(snap).convert("RGB"))
            dets, ms = analyze_frame(detector, img_rgb, thr_map)
            vis = draw_overlay(img_rgb, dets, elapsed_ms=ms)
            render_kpi_row(len(dets), dets[0]["prio"] if dets else None, ms)
            if dets:
                render_alert_banner(dets[0])
                if enable_audio:
                    render_audio_alert(dets[0]["pesan"], use_browser_tts=offline_tts)
            st.image(vis, use_container_width=True)
    else:
        c_id, c_tog = st.columns([1, 2])
        with c_id:
            cam_id = st.number_input("Indeks Kamera", min_value=0, max_value=4, value=0, step=1)
        with c_tog:
            st.write("")
            run_cam = st.toggle("🎥 Aktifkan Webcam Real-Time", value=False)

        alert_slot = st.empty()
        cam_slot = st.empty()

        if run_cam:
            cap = cv2.VideoCapture(int(cam_id))
            if not cap.isOpened():
                st.error("Kamera tidak dapat dibuka. Pastikan webcam tersedia dan tidak sedang dipakai aplikasi lain.")
            else:
                last_spoken, last_t = "", 0.0
                while run_cam and cap.isOpened():
                    ok, frame_bgr = cap.read()
                    if not ok:
                        break
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    dets, ms = analyze_frame(detector, frame_rgb, thr_map)
                    vis = draw_overlay(frame_rgb, dets, elapsed_ms=ms)
                    cam_slot.image(vis, use_container_width=True)
                    if dets:
                        msg = dets[0]["pesan"]
                        alert_slot.markdown(f"#### 🚦 Peringatan Aktif: **{msg}**")
                        if enable_audio and (msg != last_spoken or time.time() - last_t > 4.0):
                            render_audio_alert(msg, use_browser_tts=offline_tts)
                            last_spoken, last_t = msg, time.time()
                    else:
                        alert_slot.empty()
                cap.release()

st.markdown(
    '<div class="app-footer">UAS Pengolahan Citra Digital · SSD MobileNetV2 (TF2 OD API → TFLite) + Klasifikasi Warna HSV Kontras Spasial</div>',
    unsafe_allow_html=True,
)
"""Sunucu paketi ve şartnameye uygun değerlendirme videosu kaydı."""
from __future__ import annotations

import datetime as dt
import json
import threading
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from .qr_pipeline import QRObservation, StrikeArea


def server_clock(t_server_s: float) -> dict:
    """Sunucu saatini {saat, dakika, saniye, milisaniye} biçimine çevirir."""
    d = dt.datetime.fromtimestamp(t_server_s, tz=dt.timezone.utc)
    return {"saat": d.hour, "dakika": d.minute, "saniye": d.second, "milisaniye": d.microsecond // 1000}


def build_kamikaze_packet(dive_start_t: float, dive_end_t: float, qr_text: str) -> str:
    """Kamikaze paketi (JSON).

    NOT: Alan adları önceki yılların TEKNOFEST haberleşme dokümanı biçimine göre yazıldı.
    2026 Haberleşme Dokümanı yayımlanınca alan adlarını ve saat biçimini ona göre güncelleyin.
    Dalış bitiş zamanı = vuruş alanında okunan EN İYİ karenin sunucu saati.
    """
    return json.dumps({
        "kamikazeBaslangicZamani": server_clock(dive_start_t),
        "kamikazeBitisZamani": server_clock(dive_end_t),
        "qrMetni": qr_text,
    }, ensure_ascii=False)


class EvaluationRecorder:
    """Hakem videosu: sabit FPS, ham kamera karesi, sağ üstte ms'li sunucu saati,
    kilitlenme sırasında kırmızı (#FF0000) ve <=3 px dörtgen. Zoom/çizim/post-process yok.

    Dosya adı: [MüsabakaNo]_[TakımAdı]_[gg_aa_yyyy].mp4 (Türkçe/özel karakter yok).
    Kayıt ayrı bir iş parçacığında yapılır; kare düşerse son kare tekrarlanarak FPS sabit tutulur.
    """

    def __init__(self, path: str, width: int, height: int, fps: int = 30):
        if cv2 is None:
            raise RuntimeError("Kayıt için OpenCV gerekli")
        self.fps = fps
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
        self._latest: Optional[tuple[np.ndarray, float, Optional[np.ndarray]]] = None
        self._lock = threading.Lock()
        self._run = True
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def push(self, frame: np.ndarray, t_server: float, lock_box: Optional[np.ndarray] = None):
        with self._lock:
            self._latest = (frame, t_server, lock_box)

    @staticmethod
    def annotate(frame: np.ndarray, t_server: float, lock_box: Optional[np.ndarray]) -> np.ndarray:
        img = frame.copy()
        c = server_clock(t_server)
        txt = f"{c['saat']:02d}:{c['dakika']:02d}:{c['saniye']:02d}.{c['milisaniye']:03d}"
        scale = img.shape[1] / 1280
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        cv2.putText(img, txt, (img.shape[1] - tw - int(20 * scale), th + int(20 * scale)),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 2, cv2.LINE_AA)
        if lock_box is not None:
            x0, y0 = lock_box.min(axis=0).astype(int)
            x1, y1 = lock_box.max(axis=0).astype(int)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 3)   # BGR -> #FF0000
        return img

    def _loop(self):
        import time
        period = 1.0 / self.fps
        nxt = time.monotonic()
        while self._run:
            with self._lock:
                item = self._latest
            if item is not None:
                self.writer.write(self.annotate(*item))
            nxt += period
            time.sleep(max(0.0, nxt - time.monotonic()))

    def close(self):
        self._run = False
        self._th.join(timeout=2)
        self.writer.release()


def draw_debug(frame: np.ndarray, area: StrikeArea, obs: Optional[QRObservation]) -> np.ndarray:
    """Yer istasyonu ekranı için (KAYDA GİRMEZ): vuruş alanı ve QR poligonu."""
    img = frame.copy()
    x0, y0, x1, y1 = area.rect()
    cv2.rectangle(img, (x0, y0), (x1, y1), (0, 255, 255), 2)
    if obs is not None and obs.corners is not None:
        cv2.polylines(img, [obs.corners.astype(np.int32).reshape(-1, 1, 2)], True,
                      (0, 255, 0) if obs.text else (0, 165, 255), 2)
    return img

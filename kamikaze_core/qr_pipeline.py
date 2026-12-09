"""QR tespiti, Hedef Vuruş Alanı doğrulaması, çoklu kare oylama ve en iyi kare seçimi.

Şartname (Savaşan İHA 6.2): dalış bitiş zamanının ±1 sn'si içinde en az bir karede
QR'ın TAMAMI Hedef Vuruş Alanında olmalı ve QR okunabilmeli. Vuruş alanı: yatayda
kenarlardan %25, dikeyde %10 içeride kalan dikdörtgen. Sınırda tolerans yok.
"""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

try:
    import cv2
except ImportError:  # simülasyon cv2 olmadan da çalışır
    cv2 = None


@dataclass
class QRObservation:
    t_server: float                  # karenin sunucu saati (s)
    corners: Optional[np.ndarray]    # 4x2 piksel köşeleri, yoksa None
    text: str = ""                   # çözülen metin, yoksa ""
    frame_id: int = -1

    @property
    def size_px(self) -> float:
        if self.corners is None:
            return 0.0
        c = self.corners
        return float(np.mean([np.linalg.norm(c[i] - c[(i + 1) % 4]) for i in range(4)]))

    @property
    def center(self) -> Optional[np.ndarray]:
        return None if self.corners is None else self.corners.mean(axis=0)


@dataclass
class StrikeArea:
    width: int
    height: int
    margin_x: float = 0.25
    margin_y: float = 0.10
    inner_pad: float = 0.03   # şartnamede tolerans yok -> içeriden emniyet payı

    def contains_all(self, pts: np.ndarray) -> bool:
        x0 = self.width * (self.margin_x + self.inner_pad)
        x1 = self.width * (1 - self.margin_x - self.inner_pad)
        y0 = self.height * (self.margin_y + self.inner_pad)
        y1 = self.height * (1 - self.margin_y - self.inner_pad)
        return bool(np.all(pts[:, 0] >= x0) and np.all(pts[:, 0] <= x1)
                    and np.all(pts[:, 1] >= y0) and np.all(pts[:, 1] <= y1))

    def rect(self, pad: bool = False) -> tuple[int, int, int, int]:
        p = self.inner_pad if pad else 0.0
        return (int(self.width * (self.margin_x + p)), int(self.height * (self.margin_y + p)),
                int(self.width * (1 - self.margin_x - p)), int(self.height * (1 - self.margin_y - p)))


class QRDetector:
    """Gerçek kameradan QR tespiti ve çözümü.

    1) Bulucu desen (finder pattern) konturlarıyla aday ROI'ler bulunur (hızlı).
    2) ROI kırpılır, gerekirse büyütülür; ham, keskinleştirilmiş ve Otsu ikili
       varyantları sırayla çözücülere verilir.
    3) Çözücü sırası: WeChatQRCode (varsa) -> OpenCV QRCodeDetectorAruco -> pyzbar (varsa).
    """

    def __init__(self, min_roi_px: int = 24, upscale_to: int = 400, max_rois: int = 4):
        if cv2 is None:
            raise RuntimeError("QRDetector için OpenCV gerekli")
        self.max_rois = max_rois
        self._track = None   # (t, köşeler) son başarılı okuma
        self.min_roi_px = min_roi_px
        self.upscale_to = upscale_to
        self._wechat = None
        if hasattr(cv2, "wechat_qrcode_WeChatQRCode"):
            try:
                self._wechat = cv2.wechat_qrcode_WeChatQRCode()
            except Exception:
                self._wechat = None
        self._cv = cv2.QRCodeDetectorAruco() if hasattr(cv2, "QRCodeDetectorAruco") else cv2.QRCodeDetector()
        try:
            from pyzbar.pyzbar import decode as zdecode, ZBarSymbol
            self._zbar = (zdecode, ZBarSymbol)
        except Exception:
            self._zbar = None

    # -- aday bölgeler -------------------------------------------------------
    def candidate_rois(self, gray: np.ndarray) -> list[tuple[int, int, int, int]]:
        h, w = gray.shape[:2]
        s = min(1.0, 960.0 / w)
        small = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
        th = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 2)
        cnts, hier = cv2.findContours(th, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            return []
        hier = hier[0]
        boxes = []
        for i, c in enumerate(cnts):
            ch = hier[i][2]
            if ch == -1 or hier[ch][2] == -1:
                continue           # bulucu desen: iç içe en az üç kontur
            x, y, bw, bh = cv2.boundingRect(c)
            if bw < 3 or bh < 3 or not 0.6 <= bw / bh <= 1.6:
                continue
            boxes.append((x, y, bw, bh))
        rois = []
        used = [False] * len(boxes)
        for i, (x, y, bw, bh) in enumerate(boxes):
            if used[i]:
                continue
            grp = [boxes[i]]
            used[i] = True
            for j in range(i + 1, len(boxes)):
                xj, yj, wj, hj = boxes[j]
                if not used[j] and abs((x + bw / 2) - (xj + wj / 2)) + abs((y + bh / 2) - (yj + hj / 2)) < 12 * max(bw, bh):
                    grp.append(boxes[j])
                    used[j] = True
            gx0 = min(b[0] for b in grp); gy0 = min(b[1] for b in grp)
            gx1 = max(b[0] + b[2] for b in grp); gy1 = max(b[1] + b[3] for b in grp)
            pad = 3.5 * max(bw, bh) if len(grp) == 1 else 0.25 * max(gx1 - gx0, gy1 - gy0)
            x0 = int(max(0, (gx0 - pad) / s)); y0 = int(max(0, (gy0 - pad) / s))
            x1 = int(min(w, (gx1 + pad) / s)); y1 = int(min(h, (gy1 + pad) / s))
            if x1 - x0 >= self.min_roi_px and y1 - y0 >= self.min_roi_px:
                rois.append((len(grp) == 3, x0, y0, x1 - x0, y1 - y0))
        rois.sort(key=lambda r: (not r[0], abs(r[3] - r[4])))   # 3 bulucu desenli, kareye yakın olan önce
        return [r[1:] for r in rois]

    # -- çözücüler -------------------------------------------------------------
    def _decode_img(self, img: np.ndarray) -> tuple[str, Optional[np.ndarray]]:
        if self._wechat is not None:
            texts, pts = self._wechat.detectAndDecode(img)
            if texts and texts[0]:
                return texts[0], np.asarray(pts[0], dtype=float).reshape(-1, 2)[:4]
        txt, pts, _ = self._cv.detectAndDecode(img)
        if txt and pts is not None:
            return txt, np.asarray(pts, dtype=float).reshape(-1, 2)[:4]
        if self._zbar is not None:
            zdecode, sym = self._zbar
            for o in zdecode(img, symbols=[sym.QRCODE]):
                if o.data and len(o.polygon) >= 4:
                    return o.data.decode("utf-8", "replace"), np.array([(p.x, p.y) for p in o.polygon[:4]], float)
        return "", None

    def detect(self, frame: np.ndarray, t_server: float, frame_id: int = -1,
               roi_hint: Optional[tuple[int, int, int, int]] = None) -> QRObservation:
        """İki aşamalı tespit.

        Arama bölgesi önceliği: (1) önceki karede bulunan köşeler (takip),
        (2) telemetriden tahmin edilen ROI (geometry.predict_qr_roi), (3) tüm kare.
        Bölge içinde bulucu desenlerle QR'ın DAR kutusu bulunur; çözücü yalnızca bu dar
        kırpıntıyı görür (4K karede ~10 ms; büyük bölgeyi doğrudan çözmek ~1 sn sürüyordu).
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        H, W = gray.shape[:2]
        search = None
        if self._track is not None and t_server - self._track[0] < 0.25:
            c = self._track[1]
            pad = 0.6 * float(np.ptp(c[:, 0]) + np.ptp(c[:, 1])) / 2 + 20
            search = (int(max(0, c[:, 0].min() - pad)), int(max(0, c[:, 1].min() - pad)),
                      int(min(W, c[:, 0].max() + pad)), int(min(H, c[:, 1].max() + pad)))
        elif roi_hint is not None:
            x, y, w, h = roi_hint
            search = (x, y, x + w, y + h)
        x0, y0, x1, y1 = search if search else (0, 0, W, H)
        region = gray[y0:y1, x0:x1]
        tight = [(x0 + a, y0 + b, c, d) for a, b, c, d in self.candidate_rois(region)][: self.max_rois]
        if not tight and max(region.shape) <= self.upscale_to:
            tight = [(x0, y0, x1 - x0, y1 - y0)]       # bölge zaten küçük: doğrudan çöz
        obs = self._detect_in(gray, tight, t_server, frame_id)
        self._track = (t_server, obs.corners) if obs.text else None
        return obs

    def _detect_in(self, gray, rois, t_server, frame_id) -> QRObservation:
        seen = None
        sharpen = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], np.float32)
        for x, y, w, h in rois:
            crop = gray[y:y + h, x:x + w]
            k = min(4.0, self.upscale_to / max(w, h, 1)) if max(w, h) < 200 else 1.0
            big = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) if k > 1 else crop
            for i in range(3):        # ham -> keskin -> Otsu; başarıda hemen çık
                var = big if i == 0 else (cv2.filter2D(big, -1, sharpen) if i == 1 else
                                          cv2.threshold(big, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1])
                txt, pts = self._decode_img(var)
                if txt:
                    return QRObservation(t_server, pts / k + np.array([x, y], float), txt.strip(), frame_id)
            if seen is None:
                seen = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], float)
        return QRObservation(t_server, seen, "", frame_id)


@dataclass
class CaptureEvaluator:
    """Kare kare gelen gözlemleri değerlendirir; paket kararı için en iyi kareyi tutar."""
    area: StrikeArea
    min_votes: int = 2
    window_s: float = 1.5
    min_size_px: float = 90.0   # hakemin de okuyabilmesi için emniyetli QR boyutu (~3 px/modül)
    history: deque = field(default_factory=lambda: deque(maxlen=120))

    def push(self, obs: QRObservation) -> bool:
        """Gözlemi ekler; kare 'geçerli' ise True (çözüldü + tamamen vuruş alanında)."""
        valid = (bool(obs.text) and obs.corners is not None
                 and obs.size_px >= self.min_size_px and self.area.contains_all(obs.corners))
        self.history.append((obs, valid))
        return valid

    def voted_text(self) -> str:
        c = Counter(o.text for o, v in self.history if v)
        if not c:
            return ""
        text, n = c.most_common(1)[0]
        return text if n >= self.min_votes else ""

    def best_frame(self, t_now: float) -> Optional[QRObservation]:
        """Oylanan metni taşıyan, son `window_s` içindeki en büyük (en okunaklı) geçerli kare."""
        text = self.voted_text()
        if not text:
            return None
        cands = [o for o, v in self.history if v and o.text == text and t_now - o.t_server <= self.window_s]
        if not cands:
            return None
        cx, cy = self.area.width / 2, self.area.height / 2
        # büyük ve merkeze yakın kare tercih edilir
        return max(cands, key=lambda o: o.size_px - 0.05 * float(np.hypot(*(o.center - (cx, cy)))))

    def clear(self):
        self.history.clear()

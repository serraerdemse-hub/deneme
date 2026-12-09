"""Kamikaze görevi için geometri ve fizik hesapları.

Koordinat sistemi: hedef (QR merkezi) orijinde, yerel ENU (x doğu, y kuzey, z yukarı), metre.
Açılar radyan; yön açıları matematik yönünde (+x ekseninden saat yönünün tersine).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

G = 9.80665


def wrap_pi(a: float) -> float:
    """Açıyı [-pi, pi) aralığına sarar."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def los_depression(rel_h: float, horiz_dist: float) -> float:
    """Hedefe görüş hattının yatayla yaptığı aşağı açı (lambda)."""
    return math.atan2(rel_h, max(horiz_dist, 1e-3))


def pullout_radius(v: float, n_max: float) -> float:
    """Sabit yük faktörüyle düz uçuşa dönüş yarıçapı: R = V^2 / (g (n-1))."""
    return v * v / (G * max(n_max - 1.0, 0.2))


def pullout_altitude(v: float, gamma: float, n_max: float, h_min: float,
                     t_react: float, margin: float) -> float:
    """Çıkışın en geç başlaması gereken irtifa.

    h_po = h_min + R (1 - cos|gamma|) + V sin|gamma| t_tepki + pay
    """
    g_abs = abs(gamma)
    r = pullout_radius(v, n_max)
    return h_min + r * (1.0 - math.cos(g_abs)) + v * math.sin(g_abs) * t_react + margin


def focal_px(width_px: int, hfov_rad: float) -> float:
    return (width_px / 2.0) / math.tan(hfov_rad / 2.0)


def qr_pixel_size(f_px: float, slant_m: float, qr_size_m: float = 2.0,
                  view_elev_rad: float = math.pi / 2) -> float:
    """QR'ın görüntüdeki yaklaşık kenar uzunluğu (piksel), perspektif kısalması dahil."""
    return f_px * qr_size_m / max(slant_m, 1e-3) * math.sqrt(max(math.sin(view_elev_rad), 0.05))


def wall_visible(cam_xyz, qr_half: float = 1.0, wall_h: float = 3.0,
                 wall_angle_deg: float = 45.0) -> bool:
    """QR'ın dört köşesinin hepsi kameradan görünür mü?

    Plakalar QR kenarından dışa doğru `wall_angle` açıyla `wall_h` yüksekliğe çıkar.
    İçerisi dışbükey bir koni olduğu için, köşeden kameraya giden ışının plaka
    üst kotundaki noktası açıklığın içindeyse ışın engellenmemiştir.
    """
    cx, cy, cz = cam_xyz
    if cz <= wall_h:
        return False
    spread = wall_h / math.tan(math.radians(wall_angle_deg))
    lim = qr_half + spread
    for qx in (-qr_half, qr_half):
        for qy in (-qr_half, qr_half):
            t = wall_h / cz
            px = qx + t * (cx - qx)
            py = qy + t * (cy - qy)
            if abs(px) > lim + 1e-9 or abs(py) > lim + 1e-9:
                return False
    return True


def min_view_elevation(qr_half: float = 1.0, wall_h: float = 3.0,
                       wall_angle_deg: float = 45.0) -> float:
    """Tam görünürlük için en düşük görüş açısı (bir eksen boyunca yaklaşırken)."""
    spread = wall_h / math.tan(math.radians(wall_angle_deg))
    # en kritik köşe: kameraya yakın kenar (x = +qr_half) -> açıklık x = qr_half + spread
    return math.atan2(wall_h, spread)


@dataclass
class EntryGate:
    """Dalış giriş kapısı: yaklaşma hattı ve tetikleme açısı."""
    approach_heading: float   # yaklaşma yönü (hedefe doğru uçuş yönü)
    altitude: float           # giriş irtifası (hedef zeminine göre)
    trigger_los: float        # pushover'ı başlatan görüş hattı açısı
    start_distance: float     # bilgi için: tetiklemenin yaklaşık yatay mesafesi


def plan_entry_gate(wind_to_heading: float | None, altitude: float,
                    dive_angle: float, pushover_lead: float) -> EntryGate:
    """Rüzgâra karşı yaklaşan, LOS açısıyla tetiklenen giriş kapısı.

    wind_to_heading: rüzgârın estiği yön (hava kütlesinin gittiği yön). Rüzgâra karşı
    uçmak için yaklaşma yönü = wind_to_heading + pi. Rüzgâr bilinmiyorsa None.
    """
    heading = 0.0 if wind_to_heading is None else wrap_pi(wind_to_heading + math.pi)
    trig = dive_angle - pushover_lead
    return EntryGate(heading, altitude, trig, altitude / math.tan(trig))


def budget_table(v: float, gamma_deg: float, n_max: float, h_min: float,
                 t_react: float, margin: float, width_px: int, hfov_deg: float,
                 qr_size: float = 2.0) -> dict:
    """Rapor için: çıkış irtifası, o andaki eğik mesafe ve QR piksel boyutu."""
    g = math.radians(gamma_deg)
    h_po = pullout_altitude(v, g, n_max, h_min, t_react, margin)
    slant = h_po / math.sin(g)
    f = focal_px(width_px, math.radians(hfov_deg))
    px = qr_pixel_size(f, slant, qr_size, g)
    return {"h_pullout": h_po, "slant": slant, "qr_px": px,
            "loss": pullout_radius(v, n_max) * (1 - math.cos(g))}


def project_points(pts_xyz, pos_xyz, chi: float, theta: float, phi: float,
                   f_px: float, width: int, height: int):
    """Pinhole kamera (burunda, gövde eksenine paralel) ile dünya noktalarını piksele izdüşürür.

    theta: burun yukarı pozitif pitch, phi: sağ kanat aşağı pozitif roll, chi: ENU rota/yönelim.
    Kamera arkasındaki nokta varsa None döner.
    """
    import numpy as np
    fwd = np.array([math.cos(theta) * math.cos(chi), math.cos(theta) * math.sin(chi), math.sin(theta)])
    r0 = np.array([math.sin(chi), -math.cos(chi), 0.0])
    up0 = np.cross(r0, fwd)
    right = math.cos(phi) * r0 - math.sin(phi) * up0
    up = math.sin(phi) * r0 + math.cos(phi) * up0
    d = np.asarray(pts_xyz, float) - np.asarray(pos_xyz, float)
    zc = d @ fwd
    if np.any(zc <= 0.5):
        return None
    u = width / 2 + f_px * (d @ right) / zc
    v = height / 2 - f_px * (d @ up) / zc
    return np.stack([u, v], axis=1)


def predict_qr_roi(pos_xyz, chi: float, theta: float, phi: float, f_px: float,
                   width: int, height: int, pos_err_m: float = 4.0, att_err_deg: float = 3.0,
                   qr_half: float = 1.0):
    """Telemetri güdümlü ROI: QR'ın görüntüde bekleneceği dikdörtgen (x, y, w, h) veya None.

    Konum belirsizliği (GPS + hedef koordinatı) metre olarak, duruş belirsizliği derece olarak
    pikselde pay olarak eklenir. Böylece 4K karenin tamamı yerine küçük bir bölge çözülür.
    """
    import numpy as np
    c = np.array([[-qr_half, -qr_half, 0], [qr_half, -qr_half, 0], [qr_half, qr_half, 0], [-qr_half, qr_half, 0]], float)
    px = project_points(c, pos_xyz, chi, theta, phi, f_px, width, height)
    if px is None:
        return None
    rng = math.dist(pos_xyz, (0.0, 0.0, 0.0))
    pad = f_px * (pos_err_m / max(rng, 1.0) + math.radians(att_err_deg))
    x0 = max(0, int(px[:, 0].min() - pad)); y0 = max(0, int(px[:, 1].min() - pad))
    x1 = min(width, int(px[:, 0].max() + pad)); y1 = min(height, int(px[:, 1].max() + pad))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return (x0, y0, x1 - x0, y1 - y0)

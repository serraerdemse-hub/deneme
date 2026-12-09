"""Dalış güdümü: vektör alanı yaklaşma, açı kısıtlı sapmalı takip (biased pursuit),
görsel servo (IBVS) karışımı ve enerji (hız) yönetimi.

Çıktı: uçuş yolu açısı komutu (gamma_cmd), yatış komutu (phi_cmd), gaz (0..1),
hava freni (0/1) ve izin verilen en büyük yük faktörü. Otopilotun iç döngüsü bu
komutları pitch/roll hedefine çevirir (pitch = gamma_cmd + alfa_tahmini).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .geometry import G, wrap_pi, los_depression


@dataclass
class GuidanceParams:
    dive_angle: float = math.radians(60.0)      # hedeflenen dalış açısı
    k_bias: float = 1.0                         # açı kısıtı sapma kazancı
    k_chi: float = 1.2                          # yön hatası kazancı (1/s)
    phi_max: float = math.radians(35.0)
    phi_max_dive: float = math.radians(20.0)
    vf_chi_inf: float = math.radians(60.0)      # vektör alanı en büyük yaklaşma açısı
    vf_k: float = 0.04                          # vektör alanı keskinliği (1/m)
    k_h: float = 0.35                           # irtifa tutma (1/s)
    gamma_climb_max: float = math.radians(12.0)
    v_cruise: float = 17.0
    v_dive_max: float = 24.0                    # bunun üstünde hava freni
    k_v: float = 0.15                           # hız -> gaz kazancı
    k_img_v: float = 2.0                        # görsel servo dikey kazanç
    k_img_h: float = 1.6                        # görsel servo yatay kazanç
    blend_time: float = 0.3                     # GPS->görsel geçiş süresi
    n_max: float = 3.5
    n_min: float = 0.0


@dataclass
class GuidanceCmd:
    gamma_cmd: float
    phi_cmd: float
    throttle: float
    airbrake: bool
    n_max: float


def _phi_from_heading_err(err: float, v: float, k: float, lim: float) -> float:
    # Sağa yatış (phi>0) yönü saat yönünde çevirir (matematik açısı azalır).
    return max(-lim, min(lim, math.atan(-v * k * err / G)))


def _throttle(v: float, v_ref: float, k: float, base: float = 0.38) -> float:
    return max(0.0, min(1.0, base + k * (v_ref - v)))


def approach(p, chi: float, h: float, v: float, gate_heading: float, gate_alt: float,
             prm: GuidanceParams) -> GuidanceCmd:
    """Giriş kapısına hizalanma: hedeften geçen hatta vektör alanı + irtifa tutma."""
    nx, ny = -math.sin(gate_heading), math.cos(gate_heading)
    e = p[0] * nx + p[1] * ny                  # hattın soluna sapma (+)
    chi_cmd = gate_heading - prm.vf_chi_inf * (2.0 / math.pi) * math.atan(prm.vf_k * e)
    phi = _phi_from_heading_err(wrap_pi(chi_cmd - chi), v, prm.k_chi, prm.phi_max)
    gamma = max(-prm.gamma_climb_max, min(prm.gamma_climb_max, prm.k_h * (gate_alt - h) / max(v, 5.0)))
    return GuidanceCmd(gamma, phi, _throttle(v, prm.v_cruise, prm.k_v), False, prm.n_max)


def dive(p, chi: float, h: float, v: float, prm: GuidanceParams,
         img_err: tuple[float, float] | None, w_img: float) -> GuidanceCmd:
    """Dalış: açı kısıtlı sapmalı takip, görüntü varsa IBVS ile karıştırılır.

    lambda = hedefe görüş hattı açısı. gamma_cmd = -(lambda - k_b (gamma_d - lambda)).
    lambda < gamma_d iken uçuş yolu görüş hattından sığ tutulur -> görüş hattı dikleşir;
    tersinde dikleşir. Böylece lambda, kapanırken gamma_d'ye yakınsar.
    """
    horiz = math.hypot(p[0], p[1])
    lam = los_depression(h, horiz)
    gamma_gps = -(lam - prm.k_bias * (prm.dive_angle - lam))
    bearing = math.atan2(-p[1], -p[0])
    phi_gps = _phi_from_heading_err(wrap_pi(bearing - chi), v, prm.k_chi, prm.phi_max_dive)

    gamma_cmd, phi_cmd = gamma_gps, phi_gps
    if img_err is not None and w_img > 0.0:
        eh, ev = img_err   # açısal hata: hedef sağda eh>0, hedef aşağıda ev>0
        gamma_img = -lam - prm.k_img_v * ev          # görüş hattına kilitlen + düzelt
        phi_img = max(-prm.phi_max_dive, min(prm.phi_max_dive,
                      math.atan(v * prm.k_img_h * eh / G)))
        gamma_cmd = (1 - w_img) * gamma_gps + w_img * gamma_img
        phi_cmd = (1 - w_img) * phi_gps + w_img * phi_img

    airbrake = v > prm.v_dive_max
    return GuidanceCmd(gamma_cmd, phi_cmd, 0.0, airbrake, prm.n_max)


def pullout(chi: float, v: float, prm: GuidanceParams) -> GuidanceCmd:
    """Azami yükle düz uçuşa dön, kanatlar düz, tam gaz."""
    return GuidanceCmd(math.radians(10.0), 0.0, 1.0, False, prm.n_max)


def climb_out(chi: float, h: float, v: float, target_alt: float, prm: GuidanceParams) -> GuidanceCmd:
    gamma = max(-prm.gamma_climb_max, min(prm.gamma_climb_max, prm.k_h * (target_alt - h) / max(v, 5.0)))
    return GuidanceCmd(gamma, 0.0, _throttle(v, prm.v_cruise, prm.k_v, 0.55), False, prm.n_max)

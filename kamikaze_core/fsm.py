"""Kamikaze görev durum makinesi (FSM).

Durumlar: IDLE -> ALIGN -> DIVE -> TERMINAL -> PULL_OUT -> EVALUATE -> (SEND -> DONE | ALIGN)
Güvenlik kuralı: PULL_OUT tetikleyicisi yalnızca irtifa, hız ve uçuş yolu açısına bağlıdır;
QR çözücüsüne, sunucuya veya başka bir düğüme bağlı DEĞİLDİR. Her tick'te ilk o kontrol edilir.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from . import guidance as gd
from .geometry import pullout_altitude, los_depression, wrap_pi, plan_entry_gate, EntryGate
from .qr_pipeline import CaptureEvaluator, QRObservation


class S(Enum):
    IDLE = "IDLE"
    ALIGN = "ALIGN"
    DIVE = "DIVE"
    TERMINAL = "TERMINAL"
    PULL_OUT = "PULL_OUT"
    EVALUATE = "EVALUATE"
    SEND = "SEND"
    DONE = "DONE"
    ABORT = "ABORT"


@dataclass
class MissionParams:
    entry_alt: float = 120.0          # giriş irtifası (pist/hedef zeminine göre)
    min_dive_start_alt: float = 105.0 # şartname >=100 m, +5 m pay
    pushover_lead: float = math.radians(7.0)
    align_xtrack_tol: float = 6.0     # m
    align_heading_tol: float = math.radians(8.0)
    h_min: float = 25.0               # alan alt sınırı (hakemler açıklayacak) - parametre
    t_react: float = 0.25
    pullout_margin: float = 6.0
    v_abort: float = 32.0             # aşırı hız -> erken çıkış
    lost_track_s: float = 0.5
    early_exit_px: float = 150.0      # geçerli kare bu boyuttaysa erken çık
    packet_deadline_s: float = 2.0
    max_attempts: int = 3
    setup_extra_m: float = 160.0     # kapıdan önce hizalanma mesafesi
    retry_dive_step: float = math.radians(4.0)   # başarısız denemede dalışı dikleştir
    retry_vmax_step: float = 2.0                 # başarısız denemede hız sınırını düşür
    dive_angle_max: float = math.radians(68.0)
    gp: gd.GuidanceParams = field(default_factory=gd.GuidanceParams)


@dataclass
class KamikazePacket:
    dive_end_server_time: float
    qr_text: str
    dive_start_alt: float


@dataclass
class Nav:
    t: float          # sunucu saati (s)
    p: tuple          # (x, y) hedefe göre yatay konum, m
    h: float          # hedef zeminine göre irtifa, m
    v: float          # hava hızı, m/s
    gamma: float      # uçuş yolu açısı, rad
    chi: float        # rota açısı, rad
    wind_to: Optional[float] = None   # rüzgâr yönü (estiği yön), rad


class KamikazeFSM:
    def __init__(self, prm: MissionParams, evaluator: CaptureEvaluator, f_px: float, cx: float, cy: float):
        self.prm = prm
        self.ev = evaluator
        self.f, self.cx, self.cy = f_px, cx, cy
        self.state = S.IDLE
        self.gate: Optional[EntryGate] = None
        self.attempts = 0
        self.dive_start_alt: Optional[float] = None
        self.t_last_seen: Optional[float] = None
        self.t_img_start: Optional[float] = None
        self.packet: Optional[KamikazePacket] = None
        self.inbound = False
        self.log: list[tuple[float, str]] = []

    # ------------------------------------------------------------------ yardımcılar
    def _go(self, s: S, t: float, why: str = ""):
        self.log.append((t, f"{self.state.value}->{s.value} {why}"))
        self.state = s

    def h_pullout(self, nav: Nav) -> float:
        return pullout_altitude(nav.v, nav.gamma, self.prm.gp.n_max, self.prm.h_min,
                                self.prm.t_react, self.prm.pullout_margin)

    def _img_err(self, obs: Optional[QRObservation]):
        if obs is None or obs.corners is None:
            return None
        u, v = obs.center
        return math.atan2(u - self.cx, self.f), math.atan2(v - self.cy, self.f)

    # ------------------------------------------------------------------ ana döngü
    def start(self, nav: Nav):
        if self.attempts >= 1 and self.packet is None:
            # uyarlamalı yeniden deneme: aynı yörüngeyi tekrarlama
            gp = self.prm.gp
            gp.dive_angle = min(gp.dive_angle + self.prm.retry_dive_step, self.prm.dive_angle_max)
            gp.v_dive_max = max(gp.v_dive_max - self.prm.retry_vmax_step, 16.0)
            self.log.append((nav.t, f"uyarlama: dalis={math.degrees(gp.dive_angle):.0f} vmax={gp.v_dive_max:.0f}"))
        self.gate = plan_entry_gate(nav.wind_to, self.prm.entry_alt, self.prm.gp.dive_angle,
                                    self.prm.pushover_lead)
        self.attempts += 1
        self.inbound = False
        self.ev.clear()
        self._go(S.ALIGN, nav.t, f"deneme {self.attempts}")

    def on_frame(self, obs: QRObservation):
        """Kamera düğümünden gelen her gözlem (yalnızca DIVE/TERMINAL sırasında anlamlı)."""
        if self.state in (S.DIVE, S.TERMINAL, S.PULL_OUT):
            self.ev.push(obs)
            if obs.corners is not None:
                self.t_last_seen = obs.t_server
                if self.state == S.DIVE:
                    self.t_img_start = obs.t_server
                    self._go(S.TERMINAL, obs.t_server, "QR görüldü")
        self._last_obs = obs

    def step(self, nav: Nav) -> gd.GuidanceCmd:
        prm, gp = self.prm, self.prm.gp

        # 1) GÜVENLİK: dalış fazlarında çıkış koşulu her şeyden önce
        if self.state in (S.DIVE, S.TERMINAL):
            if nav.h <= self.h_pullout(nav):
                self._go(S.PULL_OUT, nav.t, f"h={nav.h:.1f} <= h_po")
            elif nav.v >= prm.v_abort:
                self._go(S.PULL_OUT, nav.t, f"aşırı hız {nav.v:.1f}")
            elif self.state == S.TERMINAL and self.t_last_seen is not None \
                    and nav.t - self.t_last_seen > prm.lost_track_s:
                self._go(S.PULL_OUT, nav.t, "hedef kayıp")
            else:
                best = self.ev.best_frame(nav.t)
                if best is not None and best.size_px >= prm.early_exit_px:
                    self._go(S.PULL_OUT, nav.t, f"yakalama tamam ({best.size_px:.0f}px)")

        s = self.state
        if s in (S.IDLE, S.DONE, S.ABORT):
            return gd.climb_out(nav.chi, nav.h, nav.v, prm.entry_alt, gp)

        if s == S.ALIGN:
            g = self.gate
            along = nav.p[0] * math.cos(g.approach_heading) + nav.p[1] * math.sin(g.approach_heading)
            setup = g.start_distance + prm.setup_extra_m
            if not self.inbound:
                # hedefe çok yakın / geçmişsek: dışarı uç, kurulum mesafesinde geri dön
                if along < -setup:
                    self.inbound = True
                else:
                    out_hdg = wrap_pi(g.approach_heading + math.pi)
                    return gd.approach(nav.p, nav.chi, nav.h, nav.v, out_hdg, g.altitude, gp)
            cmd = gd.approach(nav.p, nav.chi, nav.h, nav.v, g.approach_heading, g.altitude, gp)
            xtrack = -nav.p[0] * math.sin(g.approach_heading) + nav.p[1] * math.cos(g.approach_heading)
            lam = los_depression(nav.h, math.hypot(*nav.p))
            aligned = (abs(xtrack) < prm.align_xtrack_tol
                       and abs(wrap_pi(nav.chi - g.approach_heading)) < prm.align_heading_tol)
            if along < 0 and lam >= g.trigger_los:
                if aligned and nav.h >= prm.min_dive_start_alt:
                    self.dive_start_alt = nav.h
                    self.ev.clear()
                    self.t_last_seen = None
                    self._go(S.DIVE, nav.t, f"h0={nav.h:.1f} lam={math.degrees(lam):.1f}")
                    return gd.dive(nav.p, nav.chi, nav.h, nav.v, gp, None, 0.0)
                # hizalanmadan kapıya geldik: geç ve tekrar dön (dalışa zorlama yok)
                self._go(S.EVALUATE, nav.t, "hizasız kapı, tekrar")
            return cmd

        if s == S.DIVE:
            return gd.dive(nav.p, nav.chi, nav.h, nav.v, gp, None, 0.0)

        if s == S.TERMINAL:
            obs = getattr(self, "_last_obs", None)
            w = min(1.0, (nav.t - (self.t_img_start or nav.t)) / gp.blend_time)
            return gd.dive(nav.p, nav.chi, nav.h, nav.v, gp, self._img_err(obs), w)

        if s == S.PULL_OUT:
            if nav.gamma >= math.radians(3.0):
                self._go(S.EVALUATE, nav.t, "düz uçuşa dönüldü")
            # paket kararı çıkışın İLK anında verilir (2 sn sınırı)
            if self.packet is None:
                self._try_packet(nav.t)
            return gd.pullout(nav.chi, nav.v, gp)

        if s == S.EVALUATE:
            if self.packet is not None:
                self._go(S.DONE, nav.t, "paket gönderildi")
            elif self.attempts < prm.max_attempts:
                self.start(nav)
            else:
                self._go(S.ABORT, nav.t, "deneme hakkı bitti")
            return gd.climb_out(nav.chi, nav.h, nav.v, prm.entry_alt, gp)

        return gd.climb_out(nav.chi, nav.h, nav.v, prm.entry_alt, gp)

    def _try_packet(self, t_now: float):
        best = self.ev.best_frame(t_now)
        if best is None:
            return
        if t_now - best.t_server > self.prm.packet_deadline_s - 0.2:
            return
        self.packet = KamikazePacket(best.t_server, self.ev.voted_text(), self.dive_start_alt or 0.0)
        self.log.append((t_now, f"PAKET dalis_bitis={best.t_server:.3f} metin='{self.packet.qr_text}'"))

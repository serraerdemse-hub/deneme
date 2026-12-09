"""Kamikaze görevi Monte Carlo simülatörü (nokta-kütle sabit kanat + pinhole kamera).

Amaç algoritma mantığını doğrulamak: geometri, durum makinesi, güdüm, vuruş alanı,
paket zamanlaması. Aerodinamik bilerek basit tutuldu; sayılar Gazebo/SITL ile
yeniden doğrulanmalıdır.

Kullanım:  python3 sim/sim.py            (tüm senaryolar)
           python3 sim/sim.py --runs 50
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kamikaze_core import (GuidanceParams, MissionParams, KamikazeFSM, Nav, S,  # noqa: E402
                           QRObservation, StrikeArea, CaptureEvaluator)
from kamikaze_core.geometry import G, wall_visible, focal_px, wrap_pi  # noqa: E402
from kamikaze_core import guidance as gd  # noqa: E402

QR_TEXT = "TEKNOFEST-QR-OK"
QR_MODULES = 25 + 8      # QR v2 (25 modül) + 4er modül sessiz bölge (varsayım)


# ---------------------------------------------------------------- uçak modeli
@dataclass
class Plane:
    x: float; y: float; h: float; v: float; gamma: float; chi: float
    phi: float = 0.0; n: float = 1.0
    cd0_k: float = 0.0022        # parazit sürükleme ivmesi katsayısı (1/m)
    cdi_k: float = 160.0         # indüklenmiş sürükleme
    thr_k: float = 6.0           # azami itki ivmesi (m/s^2) V=0'da
    v_prop: float = 40.0
    airbrake_mult: float = 2.6
    tau_n: float = 0.25; tau_phi: float = 0.30

    def step(self, cmd: gd.GuidanceCmd, wind: np.ndarray, dt: float, k_gamma: float = 2.5):
        # iç döngü: gamma komutu -> yük faktörü (otopilot), sınırlı
        n_cmd = math.cos(self.gamma) + self.v / G * k_gamma * (cmd.gamma_cmd - self.gamma)
        n_cmd = max(0.0, min(cmd.n_max, n_cmd))
        self.n += (n_cmd - self.n) * min(1.0, dt / self.tau_n)
        self.phi += (cmd.phi_cmd - self.phi) * min(1.0, dt / self.tau_phi)
        drag = self.cd0_k * self.v ** 2 * (self.airbrake_mult if cmd.airbrake else 1.0) \
            + self.cdi_k * self.n ** 2 / max(self.v, 5.0) ** 2
        thrust = cmd.throttle * self.thr_k * max(0.0, 1 - self.v / self.v_prop)
        self.v += (thrust - drag - G * math.sin(self.gamma)) * dt
        self.v = max(self.v, 8.0)
        self.gamma += G / self.v * (self.n * math.cos(self.phi) - math.cos(self.gamma)) * dt
        self.chi += -G * self.n * math.sin(self.phi) / (self.v * max(math.cos(self.gamma), 0.2)) * dt
        self.x += (self.v * math.cos(self.gamma) * math.cos(self.chi) + wind[0]) * dt
        self.y += (self.v * math.cos(self.gamma) * math.sin(self.chi) + wind[1]) * dt
        self.h += self.v * math.sin(self.gamma) * dt

    def alpha(self) -> float:
        return math.radians(3.0) * (18.0 / self.v) ** 2 * self.n


# ---------------------------------------------------------------- kamera modeli
@dataclass
class Camera:
    w: int = 3840; h: int = 2160; hfov_deg: float = 60.0
    exposure_s: float = 1 / 1000

    @property
    def f(self) -> float:
        return focal_px(self.w, math.radians(self.hfov_deg))

    def project(self, pl: Plane, pts: np.ndarray):
        th = pl.gamma + pl.alpha()
        fwd = np.array([math.cos(th) * math.cos(pl.chi), math.cos(th) * math.sin(pl.chi), math.sin(th)])
        r0 = np.array([math.sin(pl.chi), -math.cos(pl.chi), 0.0])
        up0 = np.cross(r0, fwd)
        right = math.cos(pl.phi) * r0 - math.sin(pl.phi) * up0
        up = math.sin(pl.phi) * r0 + math.cos(pl.phi) * up0
        d = pts - np.array([pl.x, pl.y, pl.h])
        zc = d @ fwd
        if np.any(zc <= 0.5):
            return None
        u = self.w / 2 + self.f * (d @ right) / zc
        v = self.h / 2 - self.f * (d @ up) / zc
        return np.stack([u, v], axis=1)


QR_CORNERS = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], float)


def observe(pl: Plane, cam: Camera, t: float, fid: int, rng, walls: bool,
            pitch_rate: float, decode_noise: bool = True):
    """Sentetik gözlem + hakemin okunabilirlik gerçeği (ground truth)."""
    px = cam.project(pl, QR_CORNERS)
    truth = {"in_frame": False, "visible": False, "readable": False, "size": 0.0}
    if px is None:
        return QRObservation(t, None, "", fid), truth
    in_frame = bool(np.all((px[:, 0] >= 0) & (px[:, 0] < cam.w) & (px[:, 1] >= 0) & (px[:, 1] < cam.h)))
    vis = (not walls) or wall_visible((pl.x, pl.y, pl.h))
    size = float(np.mean([np.linalg.norm(px[i] - px[(i + 1) % 4]) for i in range(4)]))
    ppm = size / QR_MODULES                       # modül başına piksel
    blur = abs(pitch_rate) * cam.exposure_s * cam.f + pl.v * cam.exposure_s / max(math.hypot(pl.x, pl.y, pl.h), 1) * cam.f
    readable = in_frame and vis and ppm >= 2.5 and blur < 1.5 * ppm
    truth.update(in_frame=in_frame, visible=vis, readable=readable, size=size)
    if not (in_frame and vis) or size < 10:
        return QRObservation(t, None, "", fid), truth
    noisy = px + (rng.normal(0, 1.0, px.shape) if decode_noise else 0)
    p_dec = min(1.0, max(0.0, (ppm - 2.0) / 1.5)) * (1.0 if blur < ppm else 0.3)
    if rng.random() < p_dec:
        text = QR_TEXT if (ppm > 3.0 or rng.random() > 0.05) else "BOZUK" + str(fid)
        return QRObservation(t, noisy, text, fid), truth
    return QRObservation(t, noisy, "", fid), truth


# ---------------------------------------------------------------- temel (GitHub benzeri) denetleyici
class BaselineRepoLike:
    """koesan/Teknofest_Savasan_IHA kamikaze mantığının özeti:
    150 m seyir, hedefe düz yaklaşma, mesafe tetiklemeli 18° süzülüş hattı (PI),
    QR çözülünce VEYA h<=25 m VEYA hedef geçilince tırmanış, başarı = metin çözüldü
    (vuruş alanı kontrolü yok), sunucu paketi yok.
    """
    def __init__(self):
        self.state = "APPROACH"; self.angle = math.radians(18.0); self.rec = 25.0
        self.offset = 8.0; self.i = 0.0; self.min_d = 1e9
        self.success_obs = None; self.dive_start_alt = None; self.packet = None

    def step(self, nav: Nav, gp: GuidanceParams):
        d = math.hypot(*nav.p)
        if self.state == "APPROACH":
            trig = self.offset + (nav.h - self.rec) / math.tan(self.angle) + 8 + 10
            cmd = gd.approach(nav.p, nav.chi, nav.h, nav.v, math.atan2(-nav.p[1], -nav.p[0]), 150.0, gp)
            if d <= trig:
                self.state = "DIVE"; self.dive_start_alt = nav.h
            return cmd
        if self.state == "DIVE":
            self.min_d = min(self.min_d, d)
            ideal = self.rec + max(d - self.offset, 0) * math.tan(self.angle)
            err = nav.h - ideal
            self.i = max(-150, min(150, self.i + err * 0.02))
            gamma = -self.angle - math.radians(0.6) * (err + 0.1 * self.i)
            bearing = math.atan2(-nav.p[1], -nav.p[0])
            phi = max(-0.3, min(0.3, math.atan(-nav.v * 1.2 * wrap_pi(bearing - nav.chi) / G)))
            if nav.h <= self.rec or d > self.min_d + 3:
                self.state = "PULLUP"
            return gd.GuidanceCmd(max(gamma, -math.radians(40)), phi, 0.1, False, 3.5)
        return gd.pullout(nav.chi, nav.v, gp)

    def on_frame(self, obs: QRObservation, t: float):
        if self.state == "DIVE" and obs.text:
            self.success_obs = obs; self.packet = (obs.t_server, obs.text); self.state = "PULLUP"


# ---------------------------------------------------------------- tek koşu
@dataclass
class Scenario:
    name: str
    algo: str = "opt"              # "opt" | "base"
    walls: bool = True
    wind_max: float = 0.0
    gps_sigma: float = 0.0
    target_sigma: float = 0.0
    cam: Camera = field(default_factory=Camera)
    h_min: float = 25.0
    airbrake: bool = True


def run_once(sc: Scenario, seed: int, dt: float = 1 / 60, t_max: float = 240.0, keep_trace=False):
    rng = np.random.default_rng(seed)
    wdir = rng.uniform(-math.pi, math.pi); wspd = rng.uniform(0, sc.wind_max)
    wind = wspd * np.array([math.cos(wdir), math.sin(wdir)])
    tgt_err = rng.normal(0, sc.target_sigma, 2)       # sunucu hedef konumu hatası
    start_ang = rng.uniform(-math.pi, math.pi)
    pl = Plane(x=420 * math.cos(start_ang), y=420 * math.sin(start_ang), h=120.0 if sc.algo == "opt" else 150.0,
               v=17.0, gamma=0.0, chi=start_ang + math.pi + rng.uniform(-0.6, 0.6))
    cam = sc.cam
    area = StrikeArea(cam.w, cam.h)
    gp = GuidanceParams()
    if not sc.airbrake:
        gp.v_dive_max = 1e9
    mp = MissionParams(h_min=sc.h_min, gp=gp)
    fsm = KamikazeFSM(mp, CaptureEvaluator(area), cam.f, cam.w / 2, cam.h / 2) if sc.algo == "opt" else None
    base = BaselineRepoLike() if sc.algo == "base" else None
    gps_bias = rng.normal(0, sc.gps_sigma, 2)

    t, fid, frame_every = 0.0, 0, 2   # 30 fps
    min_h_dive = 1e9; truth_frames = []; prev_th = pl.gamma; trace = []
    started = False
    while t < t_max:
        nav = Nav(t=t, p=(pl.x + gps_bias[0] - tgt_err[0], pl.y + gps_bias[1] - tgt_err[1]),
                  h=pl.h, v=pl.v, gamma=pl.gamma, chi=pl.chi, wind_to=wdir if wspd > 0.5 else None)
        if fsm is not None:
            if not started:
                fsm.start(nav); started = True
            cmd = fsm.step(nav)
            active = fsm.state in (S.DIVE, S.TERMINAL, S.PULL_OUT)
        else:
            cmd = base.step(nav, gp)
            active = base.state in ("DIVE", "PULLUP")
        th = pl.gamma + pl.alpha()
        prate = (th - prev_th) / dt; prev_th = th
        if fid % frame_every == 0 and active:
            obs, tr = observe(pl, cam, t, fid, rng, sc.walls, prate)
            tr["t"] = t
            if tr["in_frame"]:
                tr["in_area"] = area.contains_all(cam.project(pl, QR_CORNERS)) if False else \
                    (lambda p: bool(np.all((p[:, 0] >= cam.w * .25) & (p[:, 0] <= cam.w * .75) &
                                           (p[:, 1] >= cam.h * .10) & (p[:, 1] <= cam.h * .90))))(cam.project(pl, QR_CORNERS))
            else:
                tr["in_area"] = False
            truth_frames.append(tr)
            if fsm is not None:
                fsm.on_frame(obs)
            else:
                base.on_frame(obs, t)
        if (fsm is not None and fsm.state in (S.DIVE, S.TERMINAL, S.PULL_OUT)) or \
           (base is not None and base.state in ("DIVE", "PULLUP")):
            min_h_dive = min(min_h_dive, pl.h)
        if keep_trace and fid % 6 == 0:
            trace.append((round(t, 2), round(pl.x, 1), round(pl.y, 1), round(pl.h, 1), round(pl.v, 1),
                          round(math.degrees(pl.gamma), 1), fsm.state.value if fsm else base.state))
        pl.step(cmd, wind, dt)
        t += dt; fid += 1
        if pl.h <= 0.5:
            break
        if fsm is not None and fsm.state in (S.DONE, S.ABORT) and pl.h > 60:
            break
        if base is not None and base.state == "PULLUP" and pl.gamma > 0.05:
            break

    # ---- şartnameye göre puanlama (hakem gözüyle)
    if fsm is not None:
        pkt = fsm.packet
        packet = (pkt.dive_end_server_time, pkt.qr_text) if pkt else None
        dive_alt = fsm.dive_start_alt
        sent_t = next((tt for tt, m in fsm.log if m.startswith("PAKET")), None)
    else:
        packet = base.packet; dive_alt = base.dive_start_alt
        sent_t = packet[0] if packet else None
    ok_alt = dive_alt is not None and dive_alt >= 100.0
    ok_floor = min_h_dive >= sc.h_min
    crashed = pl.h <= 0.5
    ok_frame = False; best_size = 0.0
    if packet:
        t_end = packet[0]
        win = [f for f in truth_frames if abs(f["t"] - t_end) <= 1.0]
        good = [f for f in win if f["readable"] and f["in_area"]]
        ok_frame = bool(good)
        best_size = max((f["size"] for f in good), default=0.0)
    ok_text = bool(packet) and packet[1] == QR_TEXT
    ok_deadline = bool(packet) and sent_t is not None and sent_t - packet[0] <= 2.0
    success = bool(packet) and ok_alt and ok_floor and ok_frame and ok_text and ok_deadline and not crashed
    false_pkt = bool(packet) and not success
    return {"success": success, "packet": bool(packet), "false_packet": false_pkt,
            "ok_alt": ok_alt, "ok_floor": ok_floor, "ok_frame": ok_frame, "ok_text": ok_text,
            "crash": crashed, "min_h": min_h_dive, "best_px": best_size,
            "attempts": fsm.attempts if fsm else 1, "time": t,
            "max_visible": any(f["visible"] and f["in_frame"] for f in truth_frames),
            "trace": trace, "log": fsm.log if fsm else []}


def summarize(name, res):
    n = len(res)
    f = lambda k: sum(r[k] for r in res) / n * 100
    s = [r for r in res if r["success"]]
    return {"senaryo": name, "kosu": n, "basari_%": round(f("success"), 1),
            "hatali_paket_%": round(f("false_packet"), 1), "carpma_%": round(f("crash"), 1),
            "taban_ihlali_%": round(100 - f("ok_floor"), 1),
            "ort_deneme": round(sum(r["attempts"] for r in s) / max(len(s), 1), 2),
            "ort_qr_px": round(sum(r["best_px"] for r in s) / max(len(s), 1), 0),
            "min_irtifa_m": round(min(r["min_h"] for r in res), 1),
            "ort_sure_s": round(sum(r["time"] for r in s) / max(len(s), 1), 1)}


SCENARIOS = [
    Scenario("A GitHub mantığı, plakasız 2x2 QR", algo="base", walls=False),
    Scenario("B GitHub mantığı, şartname hedefi", algo="base", walls=True),
    Scenario("C Optimize, sakin hava", walls=True),
    Scenario("D Optimize, rüzgâr ≤7 m/s + GPS hatası", walls=True, wind_max=7.0, gps_sigma=1.5, target_sigma=1.0),
    Scenario("E Optimize, D + 1080p kamera", walls=True, wind_max=7.0, gps_sigma=1.5, target_sigma=1.0,
             cam=Camera(1920, 1080, 60.0)),
    Scenario("G Optimize, D + alt sınır 35 m", walls=True, wind_max=7.0, gps_sigma=1.5, target_sigma=1.0,
             h_min=35.0),
    Scenario("H Optimize, G + 50° lens", walls=True, wind_max=7.0, gps_sigma=1.5, target_sigma=1.0,
             h_min=35.0, cam=Camera(3840, 2160, 50.0)),
    Scenario("F Optimize, D + hava freni yok", walls=True, wind_max=7.0, gps_sigma=1.5, target_sigma=1.0,
             airbrake=False),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=200)
    ap.add_argument("--out", default="sim_results.json")
    a = ap.parse_args()
    rows = []
    for sc in SCENARIOS:
        res = [run_once(sc, seed) for seed in range(a.runs)]
        rows.append(summarize(sc.name, res))
        print(json.dumps(rows[-1], ensure_ascii=False))
    json.dump(rows, open(a.out, "w"), ensure_ascii=False, indent=1)

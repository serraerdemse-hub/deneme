"""ROS2 kamikaze görev düğümü (MAVROS + ArduPlane).

Akış: MAVROS telemetrisi + kamera -> KamikazeFSM -> attitude hedefi (veya RC override yedeği)
       QR algılama ayrı iş parçacığında, kuyrukta yalnızca en son kare tutulur.

Abonelikler:
  /mavros/global_position/global      sensor_msgs/NavSatFix
  /mavros/global_position/rel_alt     std_msgs/Float64     (kalkış noktasına göre irtifa)
  /mavros/local_position/odom         nav_msgs/Odometry    (ENU hız, yönelim)
  /mavros/vfr_hud                     mavros_msgs/VfrHud   (hava hızı)
  /camera/image_raw                   sensor_msgs/Image
  /kamikaze/target                    std_msgs/String  JSON {"lat":..,"lon":..}   (sunucu istemcisi)
  /kamikaze/server_time_offset        std_msgs/Float64 (sunucu - yerel saat, s)
  /kamikaze/start                     std_msgs/Empty   (YKİ'den görev başlat)
Yayınlar:
  /mavros/setpoint_raw/attitude       mavros_msgs/AttitudeTarget   (control_mode=attitude)
  /mavros/rc/override                 mavros_msgs/OverrideRCIn     (control_mode=rc_override)
  /kamikaze/packet                    std_msgs/String  (sunucu istemcisi gönderir)
  /kamikaze/state                     std_msgs/String

ÖNEMLİ: ArduPlane'in GUIDED modda SET_ATTITUDE_TARGET desteğini kullandığınız ArduPilot
sürümünde SITL'de doğrulayın. Desteklenmiyorsa control_mode:=rc_override (FBWA + RC override,
GitHub örneğindeki yöntem) kullanın. Hangi yöntemi kullandığınızı hakem kuruluna bildirin.
"""
from __future__ import annotations

import json
import math
import os
import queue
import sys
import threading
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String, Float64, Empty
from sensor_msgs.msg import NavSatFix, Image
from nav_msgs.msg import Odometry
from mavros_msgs.msg import AttitudeTarget, OverrideRCIn, VfrHud
from cv_bridge import CvBridge

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kamikaze_core import (KamikazeFSM, MissionParams, GuidanceParams, Nav, S,  # noqa: E402
                           StrikeArea, CaptureEvaluator, QRObservation)
from kamikaze_core.geometry import focal_px, predict_qr_roi  # noqa: E402
from kamikaze_core.qr_pipeline import QRDetector  # noqa: E402
from kamikaze_core.io_utils import build_kamikaze_packet, EvaluationRecorder  # noqa: E402

R_EARTH = 6378137.0


def euler_to_quat(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy)   # w, x, y, z


class KamikazeNode(Node):
    def __init__(self):
        super().__init__("kamikaze_node")
        p = self.declare_parameter
        p("control_mode", "attitude")       # attitude | rc_override
        p("image_width", 3840); p("image_height", 2160); p("hfov_deg", 60.0)
        p("h_min", 25.0); p("entry_alt", 120.0); p("dive_angle_deg", 60.0)
        p("record_path", "")
        g = lambda n: self.get_parameter(n).value

        self.W, self.H = int(g("image_width")), int(g("image_height"))
        f = focal_px(self.W, math.radians(g("hfov_deg")))
        gp = GuidanceParams(dive_angle=math.radians(g("dive_angle_deg")))
        mp = MissionParams(entry_alt=g("entry_alt"), h_min=g("h_min"), gp=gp)
        self.area = StrikeArea(self.W, self.H)
        self.fsm = KamikazeFSM(mp, CaptureEvaluator(self.area), f, self.W / 2, self.H / 2)
        self.mode = g("control_mode")
        self.detector = QRDetector()
        self.bridge = CvBridge()
        self.recorder = EvaluationRecorder(g("record_path"), self.W, self.H) if g("record_path") else None

        self.target = None; self.ref = None
        self.lat = self.lon = None; self.alt = None; self.vel = (0.0, 0.0, 0.0)
        self.yaw = 0.0; self.roll = 0.0; self.pitch_up = 0.0; self.airspeed = None; self.offset = 0.0
        self.f = f
        self.dive_t0 = None; self.packet_sent = False
        self.frames: queue.Queue = queue.Queue(maxsize=1)

        self.create_subscription(NavSatFix, "/mavros/global_position/global", self.cb_gps, qos_profile_sensor_data)
        self.create_subscription(Float64, "/mavros/global_position/rel_alt", lambda m: setattr(self, "alt", m.data), qos_profile_sensor_data)
        self.create_subscription(Odometry, "/mavros/local_position/odom", self.cb_odom, qos_profile_sensor_data)
        self.create_subscription(VfrHud, "/mavros/vfr_hud", lambda m: setattr(self, "airspeed", m.airspeed), qos_profile_sensor_data)
        self.create_subscription(Image, "/camera/image_raw", self.cb_image, qos_profile_sensor_data)
        self.create_subscription(String, "/kamikaze/target", self.cb_target, 10)
        self.create_subscription(Float64, "/kamikaze/server_time_offset", lambda m: setattr(self, "offset", m.data), 10)
        self.create_subscription(Empty, "/kamikaze/start", self.cb_start, 10)
        self.pub_att = self.create_publisher(AttitudeTarget, "/mavros/setpoint_raw/attitude", 10)
        self.pub_rc = self.create_publisher(OverrideRCIn, "/mavros/rc/override", 10)
        self.pub_pkt = self.create_publisher(String, "/kamikaze/packet", 10)
        self.pub_state = self.create_publisher(String, "/kamikaze/state", 10)
        self.create_timer(0.02, self.tick)                         # 50 Hz güdüm
        threading.Thread(target=self.qr_loop, daemon=True).start()

    # ---------------------------------------------------------------- girişler
    def now_server(self) -> float:
        return time.time() + self.offset

    def cb_gps(self, m):
        self.lat, self.lon = m.latitude, m.longitude

    def cb_odom(self, m):
        v = m.twist.twist.linear
        self.vel = (v.x, v.y, v.z)
        q = m.pose.pose.orientation
        self.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.roll = math.atan2(2 * (q.w * q.x + q.y * q.z), 1 - 2 * (q.x * q.x + q.y * q.y))
        # ENU/FLU'da +pitch burun aşağı -> burun yukarı pozitif açıya çevir
        self.pitch_up = -math.asin(max(-1.0, min(1.0, 2 * (q.w * q.y - q.z * q.x))))

    def cb_target(self, m):
        d = json.loads(m.data)
        self.target = (d["lat"], d["lon"])

    def cb_start(self, _):
        nav = self.nav()
        if nav is not None and self.fsm.state in (S.IDLE, S.ABORT):
            self.fsm.start(nav)

    def cb_image(self, m):
        frame = self.bridge.imgmsg_to_cv2(m, "bgr8")
        t = self.now_server()
        if self.recorder:
            self.recorder.push(frame, t, None)
        try:
            self.frames.put_nowait((frame, t))
        except queue.Full:
            try:
                self.frames.get_nowait()
            except queue.Empty:
                pass
            self.frames.put_nowait((frame, t))

    def qr_loop(self):
        fid = 0
        while rclpy.ok():
            frame, t = self.frames.get()
            if self.fsm.state not in (S.DIVE, S.TERMINAL, S.PULL_OUT):
                continue
            nav = self.nav()
            hint = None
            if nav is not None:   # telemetri güdümlü ROI: QR'ın beklenen yeri
                hint = predict_qr_roi((nav.p[0], nav.p[1], nav.h), self.yaw, self.pitch_up, self.roll,
                                      self.f, self.W, self.H)
            obs = self.detector.detect(frame, t, fid, roi_hint=hint); fid += 1
            self.fsm.on_frame(obs)
            if self.recorder and obs.text and obs.corners is not None:
                self.recorder.push(frame, t, obs.corners)

    def nav(self):
        if None in (self.lat, self.alt, self.target):
            return None
        lat0, lon0 = self.target
        x = math.radians(self.lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
        y = math.radians(self.lat - lat0) * R_EARTH
        vx, vy, vz = self.vel
        gs = math.hypot(vx, vy)
        v = self.airspeed if self.airspeed else math.sqrt(gs * gs + vz * vz)
        gamma = math.atan2(vz, max(gs, 1e-3))
        chi = math.atan2(vy, vx) if gs > 3 else self.yaw
        return Nav(t=self.now_server(), p=(x, y), h=self.alt, v=v, gamma=gamma, chi=chi, wind_to=None)

    # ---------------------------------------------------------------- döngü
    def tick(self):
        nav = self.nav()
        if nav is None or self.fsm.state == S.IDLE:
            return
        prev = self.fsm.state
        cmd = self.fsm.step(nav)
        if self.fsm.state == S.DIVE and prev != S.DIVE:
            self.dive_t0 = nav.t
        if self.fsm.packet is not None and not self.packet_sent:
            pk = self.fsm.packet
            self.pub_pkt.publish(String(data=build_kamikaze_packet(self.dive_t0 or pk.dive_end_server_time,
                                                                   pk.dive_end_server_time, pk.qr_text)))
            self.packet_sent = True
        self.pub_state.publish(String(data=self.fsm.state.value))
        alpha = math.radians(3.0) * (18.0 / max(nav.v, 8.0)) ** 2
        pitch = cmd.gamma_cmd + alpha
        if self.mode == "attitude":
            # ROS ENU/FLU kuralı: +roll = sağ kanat aşağı, +pitch = BURUN AŞAĞI, yaw = ENU rota açısı.
            # Bizim pitch'imiz burun yukarı pozitif olduğu için işareti çevrilir. MAVROS NED'e çevirir.
            w, x, y, z = euler_to_quat(cmd.phi_cmd, -pitch, nav.chi)
            m = AttitudeTarget()
            m.type_mask = AttitudeTarget.IGNORE_ROLL_RATE | AttitudeTarget.IGNORE_PITCH_RATE | AttitudeTarget.IGNORE_YAW_RATE
            m.orientation.w, m.orientation.x, m.orientation.y, m.orientation.z = w, x, y, z
            m.thrust = float(cmd.throttle)
            self.pub_att.publish(m)
        else:
            # FBWA'da roll/pitch açı hedefi kumanda çubuğuna orantılıdır (LIM_ROLL_CD, PTCH_LIM_*).
            roll_pwm = int(1500 + 500 * max(-1, min(1, cmd.phi_cmd / math.radians(45))))
            pitch_pwm = int(1500 - 500 * max(-1, min(1, pitch / math.radians(45))))   # kanal yönünü doğrulayın
            thr_pwm = int(1000 + 1000 * cmd.throttle)
            m = OverrideRCIn()
            ch = [65535] * 18
            ch[0], ch[1], ch[2] = roll_pwm, pitch_pwm, thr_pwm
            m.channels = ch
            self.pub_rc.publish(m)
        # hava freni: ArduPlane'de bir AUX kanalına AIRBRAKE (RCx_OPTION=210) atanır; burada yayınlanmalı

    def destroy_node(self):
        if self.recorder:
            self.recorder.close()
        super().destroy_node()


def main():
    rclpy.init()
    n = KamikazeNode()
    try:
        rclpy.spin(n)
    finally:
        n.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

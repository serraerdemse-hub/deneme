"""Sunucudan gelen enlem/boylam/irtifa bilgisini yerel koordinata çevirir.

Neden gerekli?
    Hakem sunucusu hedefin konumunu enlem, boylam ve irtifa olarak (WGS84) gönderir.
    Uçağın hedefe olan uzaklığını ve yönünü metre cinsinden hesaplamak için bu
    açıları yerel, düz bir koordinat sistemine çevirmek gerekir.

Kullanılan sistemler
    WGS84 (geodetik): enlem, boylam (derece), elipsoit yüksekliği (m). GPS'in dili.
    ECEF: Dünya merkezli, Dünya'ya bağlı kartezyen eksenler (m). Ara adım.
    ENU: Seçilen bir başlangıç noktasında x doğu, y kuzey, z yukarı (m). ROS'un kullandığı yön.
    NED: x kuzey, y doğu, z aşağı (m). ArduPilot ve PX4'ün kullandığı yön.

MAVROS, ROS2 tarafında ENU, otopilot tarafında NED kullanır ve aradaki dönüşümü kendisi
yapar. Bu yüzden ROS2 düğümlerimizde her şeyi ENU olarak tutuyoruz.

İrtifa uyarısı
    Şartnameye göre dalış başlangıç irtifası kalkış pistine göre ölçülür. GPS'ten gelen
    elipsoit yüksekliği, deniz seviyesine göre (AMSL) yükseklik ve kalkış noktasına göre
    (göreli) yükseklik birbirinden farklıdır; aralarında onlarca metre olabilir.
    Sunucunun irtifayı hangi referansla verdiği Haberleşme Dokümanında kontrol edilmeli.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# WGS84 elipsoit sabitleri
WGS84_A = 6378137.0                 # büyük yarı eksen (m)
WGS84_F = 1.0 / 298.257223563       # basıklık
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # birinci dışmerkezliğin karesi


@dataclass(frozen=True)
class Geodetic:
    lat_deg: float
    lon_deg: float
    alt_m: float = 0.0


def geodetic_to_ecef(p: Geodetic) -> tuple[float, float, float]:
    """WGS84 enlem/boylam/yükseklik -> ECEF (m)."""
    lat, lon = math.radians(p.lat_deg), math.radians(p.lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)   # doğu-batı eğrilik yarıçapı
    x = (n + p.alt_m) * cl * math.cos(lon)
    y = (n + p.alt_m) * cl * math.sin(lon)
    z = (n * (1.0 - WGS84_E2) + p.alt_m) * sl
    return x, y, z


def ecef_to_geodetic(x: float, y: float, z: float) -> Geodetic:
    """ECEF -> WGS84 (yinelemeli çözüm; birkaç adımda mm hassasiyetine yakınsar)."""
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1.0 - WGS84_E2))
    alt = 0.0
    for _ in range(10):
        sl = math.sin(lat)
        n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1.0 - WGS84_E2 * n / (n + alt)))
    return Geodetic(math.degrees(lat), math.degrees(lon), alt)


def geodetic_to_enu(p: Geodetic, origin: Geodetic) -> tuple[float, float, float]:
    """`p` noktasının `origin` merkezli ENU koordinatları (doğu, kuzey, yukarı) metre olarak."""
    x, y, z = geodetic_to_ecef(p)
    x0, y0, z0 = geodetic_to_ecef(origin)
    dx, dy, dz = x - x0, y - y0, z - z0
    lat0, lon0 = math.radians(origin.lat_deg), math.radians(origin.lon_deg)
    sl, cl = math.sin(lat0), math.cos(lat0)
    so, co = math.sin(lon0), math.cos(lon0)
    e = -so * dx + co * dy
    n = -sl * co * dx - sl * so * dy + cl * dz
    u = cl * co * dx + cl * so * dy + sl * dz
    return e, n, u


def enu_to_geodetic(e: float, n: float, u: float, origin: Geodetic) -> Geodetic:
    """ENU (origin merkezli) -> WGS84. Testlerde ve harita çizimlerinde kullanılır."""
    lat0, lon0 = math.radians(origin.lat_deg), math.radians(origin.lon_deg)
    sl, cl = math.sin(lat0), math.cos(lat0)
    so, co = math.sin(lon0), math.cos(lon0)
    dx = -so * e - sl * co * n + cl * co * u
    dy = co * e - sl * so * n + cl * so * u
    dz = cl * n + sl * u
    x0, y0, z0 = geodetic_to_ecef(origin)
    return ecef_to_geodetic(x0 + dx, y0 + dy, z0 + dz)


def geodetic_to_enu_flat(p: Geodetic, origin: Geodetic) -> tuple[float, float, float]:
    """Düz Dünya yaklaşımı (eski düğümdeki yöntem). Yarışma alanı gibi birkaç km'lik
    mesafelerde hata santimetreler mertebesindedir; karşılaştırma için tutuluyor."""
    lat0 = math.radians(origin.lat_deg)
    sl = math.sin(lat0)
    rn = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sl * sl)                 # doğu-batı
    rm = WGS84_A * (1.0 - WGS84_E2) / (1.0 - WGS84_E2 * sl * sl) ** 1.5  # kuzey-güney
    e = math.radians(p.lon_deg - origin.lon_deg) * rn * math.cos(lat0)
    n = math.radians(p.lat_deg - origin.lat_deg) * rm
    return e, n, p.alt_m - origin.alt_m


def enu_to_ned(e: float, n: float, u: float) -> tuple[float, float, float]:
    """ROS (ENU) -> otopilot (NED)."""
    return n, e, -u


def ned_to_enu(n: float, e: float, d: float) -> tuple[float, float, float]:
    """Otopilot (NED) -> ROS (ENU)."""
    return e, n, -d


def horizontal_distance_bearing(p: Geodetic, target: Geodetic) -> tuple[float, float]:
    """Uçaktan hedefe yatay mesafe (m) ve pusula yönü (derece, kuzeyden saat yönünde 0-360)."""
    e, n, _ = geodetic_to_enu(target, p)
    return math.hypot(e, n), math.degrees(math.atan2(e, n)) % 360.0


def compass_to_enu_yaw(bearing_deg: float) -> float:
    """Pusula yönü (kuzey=0, saat yönü) -> ENU yaw (doğu=0, saat yönünün tersi), radyan."""
    return math.radians(90.0 - bearing_deg)

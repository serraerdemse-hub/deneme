import math

import pytest

from kamikaze_core.coords import (
    Geodetic, compass_to_enu_yaw, ecef_to_geodetic, enu_to_geodetic, enu_to_ned,
    geodetic_to_ecef, geodetic_to_enu, geodetic_to_enu_flat, horizontal_distance_bearing, ned_to_enu,
)

# Örnek başlangıç noktası (2026 finalinin yapıldığı Siirt Havalimanı civarı, yaklaşık)
EV = Geodetic(37.979, 41.840, 640.0)


def test_ecef_gidis_donus():
    p = Geodetic(37.98, 41.85, 700.0)
    q = ecef_to_geodetic(*geodetic_to_ecef(p))
    assert q.lat_deg == pytest.approx(p.lat_deg, abs=1e-9)
    assert q.lon_deg == pytest.approx(p.lon_deg, abs=1e-9)
    assert q.alt_m == pytest.approx(p.alt_m, abs=1e-3)


def test_baslangic_noktasi_sifirdir():
    assert geodetic_to_enu(EV, EV) == pytest.approx((0.0, 0.0, 0.0), abs=1e-6)


def test_enu_gidis_donus():
    for e, n, u in [(500.0, -300.0, 120.0), (-1500.0, 2000.0, 0.0), (0.0, 0.0, 100.0)]:
        p = enu_to_geodetic(e, n, u, EV)
        assert geodetic_to_enu(p, EV) == pytest.approx((e, n, u), abs=1e-3)


def test_kuzeye_bir_dakika_yaklasik_1852_m():
    p = Geodetic(EV.lat_deg + 1 / 60, EV.lon_deg, EV.alt_m)
    e, n, _ = geodetic_to_enu(p, EV)
    assert abs(e) < 0.01
    assert n == pytest.approx(1849.0, abs=5.0)   # 38° enleminde bir yay dakikası


def test_duz_dunya_yaklasimi_yaris_alaninda_yeterli():
    for e, n in [(800.0, 600.0), (-1200.0, 1500.0)]:
        p = enu_to_geodetic(e, n, 0.0, EV)
        ef, nf, _ = geodetic_to_enu_flat(p, EV)
        assert ef == pytest.approx(e, abs=0.5)
        assert nf == pytest.approx(n, abs=0.5)


def test_mesafe_ve_yon():
    hedef = enu_to_geodetic(300.0, 400.0, 0.0, EV)  # doğu 300, kuzey 400
    d, brg = horizontal_distance_bearing(EV, hedef)
    assert d == pytest.approx(500.0, abs=0.01)
    assert brg == pytest.approx(math.degrees(math.atan2(300, 400)), abs=1e-4)


def test_enu_ned_donusumu():
    assert enu_to_ned(1.0, 2.0, 3.0) == (2.0, 1.0, -3.0)
    assert ned_to_enu(*enu_to_ned(1.0, 2.0, 3.0)) == (1.0, 2.0, 3.0)


def test_pusula_enu_yaw():
    assert compass_to_enu_yaw(0.0) == pytest.approx(math.pi / 2)   # kuzey
    assert compass_to_enu_yaw(90.0) == pytest.approx(0.0)          # doğu

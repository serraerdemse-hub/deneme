import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

from dalis_acisi_analizi import main, satir_hesapla  # noqa: E402
from kamikaze_core.geometry import min_view_elevation, wall_visible  # noqa: E402


def test_plaka_siniri_45_derece():
    assert math.degrees(min_view_elevation()) == pytest.approx(45.0)


def test_plaka_gorunurlugu_sinirin_iki_yaninda():
    # Hedefe x ekseni boyunca, 60 m yükseklikten bakıyoruz.
    def yatay(aci):
        return 60.0 / math.tan(math.radians(aci))
    assert not wall_visible((yatay(43.0), 0.0, 60.0))
    assert wall_visible((yatay(48.0), 0.0, 60.0))


def test_dik_dalista_kayip_artar():
    sig = satir_hesapla(48, 20, 3, 25, 0.25, 6, 1920, 81, 45)
    dik = satir_hesapla(60, 20, 3, 25, 0.25, 6, 1920, 81, 45)
    assert dik["kayip"] > sig["kayip"]
    assert sig["plaka_payi"] == pytest.approx(3)


def test_cozunurluk_qr_boyutunu_olcekler():
    hd = satir_hesapla(50, 20, 3, 25, 0.25, 6, 1920, 81, 45)
    k4 = satir_hesapla(50, 20, 3, 25, 0.25, 6, 3840, 81, 45)
    assert k4["qr_px"] == pytest.approx(2 * hd["qr_px"])


def test_komut_satiri_calisir(capsys):
    assert main(["--markdown", "--acilar", "45,50"]) == 0
    out = capsys.readouterr().out
    assert "| 45 |" in out and "| 50 |" in out

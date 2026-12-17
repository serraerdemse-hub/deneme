"""Dalış açısı analizi: QR görünürlüğü, çıkış irtifa kaybı ve QR piksel boyutu.

Bu araç 2. haftanın sorusunu cevaplamak için yazıldı:
    "QR'ı plakaların arasından görebilmek için ne kadar dik dalmamız gerekiyor,
     ve bu açıdan uçak güvenle çıkabiliyor mu?"

Her dalış açısı için tablo şu sütunları üretir:
    - plaka payı: bakış açısının 45° görünürlük sınırının kaç derece üstünde olduğu
    - çıkış kaybı: dalıştan düz uçuşa dönerken kaybedilen irtifa
    - çıkış irtifası: çıkışın en geç başlaması gereken irtifa (alt sınır + kayıp + tepki + pay)
    - QR boyutu: o anda QR'ın kamera görüntüsünde kaç piksel olduğu

Çalıştırma örnekleri:
    python3 tools/dalis_acisi_analizi.py                      # SIYI A8 mini, 1080p yayın
    python3 tools/dalis_acisi_analizi.py --kamera a8mini-4k   # SD karta 4K kayıt
    python3 tools/dalis_acisi_analizi.py --n-max 3.0 --hiz 20 --h-min 35
    python3 tools/dalis_acisi_analizi.py --markdown > sonuc.md

UYARI: n_max (yük faktörü), hız ve h_min uçuş ekibinin ölçeceği / hakemlerin açıklayacağı
değerlerdir. Varsayılanlar yalnızca örnektir; rapora koymadan önce gerçek değerleri girin.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from kamikaze_core.geometry import (  # noqa: E402
    focal_px, min_view_elevation, pullout_altitude, pullout_radius, qr_pixel_size,
)

# Kamera profilleri. SIYI A8 mini: yatay görüş açısı 81°, dikey 65° (üretici SSS sayfası).
# Canlı yayın ve HDMI çıkışı en fazla 1080p; 4K yalnızca kameranın kendi SD kartına kaydediliyor.
# Hakem videosuna sunucu saati yazılması gerektiği için görüntü işleme bilgisayarına gelen
# yayın çözünürlüğü (1080p) esas alınmalı.
KAMERALAR = {
    "a8mini-1080p": {"genislik": 1920, "hfov": 81.0, "aciklama": "SIYI A8 mini, 1080p yayın"},
    "a8mini-720p": {"genislik": 1280, "hfov": 81.0, "aciklama": "SIYI A8 mini, 720p yayın"},
    "a8mini-4k": {"genislik": 3840, "hfov": 81.0, "aciklama": "SIYI A8 mini, 4K SD kart kaydı"},
    "ilk-rapor": {"genislik": 3840, "hfov": 60.0, "aciklama": "İlk rapordaki varsayım (4K, 60°)"},
}


def satir_hesapla(aci_deg: float, hiz: float, n_max: float, h_min: float, t_tepki: float,
                  pay: float, genislik: int, hfov: float, plaka_siniri_deg: float) -> dict:
    g = math.radians(aci_deg)
    kayip = pullout_radius(hiz, n_max) * (1.0 - math.cos(g))
    h_po = pullout_altitude(hiz, g, n_max, h_min, t_tepki, pay)
    egik = h_po / math.sin(g)
    f = focal_px(genislik, math.radians(hfov))
    px = qr_pixel_size(f, egik, 2.0, g)
    return {
        "aci": aci_deg,
        "plaka_payi": aci_deg - plaka_siniri_deg,
        "kayip": kayip,
        "h_po": h_po,
        "egik": egik,
        "qr_px": px,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kamera", choices=sorted(KAMERALAR), default="a8mini-1080p")
    ap.add_argument("--hiz", type=float, default=20.0, help="çıkış anındaki hız, m/s (örnek)")
    ap.add_argument("--n-max", type=float, default=3.0, help="izin verilen en yüksek yük faktörü, g (örnek)")
    ap.add_argument("--h-min", type=float, default=25.0, help="alanda açıklanacak minimum irtifa, m (örnek)")
    ap.add_argument("--t-tepki", type=float, default=0.25, help="çıkış komutunun gecikmesi, s")
    ap.add_argument("--pay", type=float, default=6.0, help="ek güvenlik payı, m")
    ap.add_argument("--esik-px", type=float, default=90.0, help="okunabilir kabul edilen QR boyutu, px")
    ap.add_argument("--acilar", default="45,48,50,52,55,58,60", help="virgülle ayrılmış dalış açıları")
    ap.add_argument("--markdown", action="store_true", help="çıktıyı markdown tablo olarak yaz")
    a = ap.parse_args(argv)

    kam = KAMERALAR[a.kamera]
    sinir = math.degrees(min_view_elevation())
    satirlar = [satir_hesapla(float(x), a.hiz, a.n_max, a.h_min, a.t_tepki, a.pay,
                              kam["genislik"], kam["hfov"], sinir) for x in a.acilar.split(",")]

    print(f"Kamera: {kam['aciklama']} ({kam['genislik']} px, yatay {kam['hfov']:.0f}°)")
    print(f"Varsayımlar: hız {a.hiz:.0f} m/s, n_max {a.n_max:.1f} g, h_min {a.h_min:.0f} m, "
          f"tepki {a.t_tepki:.2f} s, pay {a.pay:.0f} m")
    print(f"Plaka görünürlük sınırı: {sinir:.1f}° (bunun altında QR'ın tamamı görünmez)\n")

    bas = ["Dalış açısı (°)", "Plaka payı (°)", "Çıkış kaybı (m)", "Çıkış irtifası (m)",
           "Eğik mesafe (m)", "QR boyutu (px)", f"≥{a.esik_px:.0f} px?"]
    if a.markdown:
        print("| " + " | ".join(bas) + " |")
        print("| " + " | ".join("---" for _ in bas) + " |")
    else:
        print("  ".join(f"{b:>18}" for b in bas))
    for r in satirlar:
        hucre = [f"{r['aci']:.0f}", f"{r['plaka_payi']:+.0f}", f"{r['kayip']:.1f}", f"{r['h_po']:.1f}",
                 f"{r['egik']:.1f}", f"{r['qr_px']:.0f}", "evet" if r["qr_px"] >= a.esik_px else "hayır"]
        if a.markdown:
            print("| " + " | ".join(hucre) + " |")
        else:
            print("  ".join(f"{h:>18}" for h in hucre))
    if any(r["plaka_payi"] <= 0 for r in satirlar):
        print("\nNot: Plaka payı 0 veya altındaki açılarda QR'ın tamamı görünmez; bu açılar kullanılamaz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

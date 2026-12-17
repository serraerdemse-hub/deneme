# Optimize Kamikaze İHA Algoritması (TEKNOFEST 2026 Savaşan İHA)

Şartname 6.2'ye göre otonom dalış, QR okuma, güvenli çıkış ve sunucu paketi.
Ayrıntılı açıklama ve sonuçlar teknik raporda.

## Klasörler

| Yol | İçerik |
| --- | --- |
| `kamikaze_core/geometry.py` | Çıkış irtifası, plaka görünürlüğü, giriş kapısı, kamera izdüşümü, telemetri ROI |
| `kamikaze_core/guidance.py` | Vektör alanı yaklaşma, açı kısıtlı sapmalı takip, görsel servo, hız yönetimi |
| `kamikaze_core/qr_pipeline.py` | İki aşamalı QR tespiti (ROI + bulucu desen + çözücüler), vuruş alanı, oylama |
| `kamikaze_core/fsm.py` | Görev durum makinesi, bağımsız güvenlik koşulu, uyarlamalı yeniden deneme |
| `kamikaze_core/io_utils.py` | Kamikaze paketi (JSON), şartnameye uygun video kaydı |
| `ros2/kamikaze_node.py` | MAVROS + ArduPlane ROS2 düğümü |
| `sim/sim.py` | Monte Carlo simülatörü ve GitHub mantığıyla karşılaştırma |
| `config.yaml` | Tüm parametreler |
| `kamikaze_core/coords.py` | Sunucudan gelen enlem/boylam/irtifayı yerel ENU/NED koordinatına çevirme (2. hafta) |
| `tools/dalis_acisi_analizi.py` | Dalış açısına göre plaka payı, çıkış kaybı ve QR piksel boyutu tablosu (2. hafta) |
| `tests/` | `pytest` ile çalışan birim testleri |

## 2. hafta eklemeleri

```bash
pip install numpy pytest
python3 -m pytest -q tests                                   # tüm testler
python3 tools/dalis_acisi_analizi.py                         # SIYI A8 mini, 1080p yayın
python3 tools/dalis_acisi_analizi.py --kamera a8mini-4k --markdown
python3 tools/dalis_acisi_analizi.py --n-max 3.5 --hiz 18 --h-min 35   # uçuş ekibinin değerleriyle
```

Koordinat dönüşümü örneği:

```python
from kamikaze_core.coords import Geodetic, geodetic_to_enu, horizontal_distance_bearing
hedef = Geodetic(37.9800, 41.8420, 640.0)      # sunucudan gelen hedef
ucak  = Geodetic(37.9785, 41.8400, 760.0)      # GPS'ten gelen uçak konumu
e, n, u = geodetic_to_enu(ucak, hedef)         # hedefe göre doğu, kuzey, yukarı (m)
mesafe, yon = horizontal_distance_bearing(ucak, hedef)
```

Notlar:
- `config.yaml` hâlâ ilk rapordaki 4K / 60° kamera varsayımını içeriyor. Analiz aracı SIYI A8 mini
  değerlerini (yatay 81°, yayın en fazla 1080p) kullanıyor. Kamera kararı netleşince config güncellenecek.
- Analizdeki `--hiz`, `--n-max`, `--h-min` varsayılanları örnektir; uçuş ekibinin ölçümleriyle değiştirin.

## Çalıştırma

```bash
pip install numpy opencv-contrib-python      # WeChatQRCode için contrib
python3 sim/sim.py --runs 200                 # senaryoları koşturur, sim/sim_results.json yazar

# ROS2 (Humble/Jazzy) + MAVROS + ArduPilot SITL
ros2 run mavros mavros_node --ros-args -p fcu_url:=udp://:14550@
python3 ros2/kamikaze_node.py --ros-args -p h_min:=25.0 -p record_path:=1_TakimAdi_24_08_2026.mp4
ros2 topic pub --once /kamikaze/target std_msgs/String '{data: "{\"lat\": 37.93, \"lon\": 41.94}"}'
ros2 topic pub --once /kamikaze/start std_msgs/Empty {}
```

## Yarışmadan önce mutlaka

1. 2026 Haberleşme Dokümanı yayımlanınca `io_utils.build_kamikaze_packet` alan adlarını güncelleyin.
2. `h_min` değerini alanda açıklanan alt sınıra göre girin (35 m ise lensi 50°'ye düşürün).
3. ArduPlane GUIDED attitude desteğini kullandığınız sürümde SITL'de doğrulayın; yoksa `control_mode:=rc_override`.
4. Hava frenini (AIRBRAKE, RCx_OPTION=210) bir AUX kanalına atayın.
5. Kullanılan modları ve komut yöntemini hakem kuruluna bildirin.

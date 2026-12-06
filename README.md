# Borsa İstanbul için Topolojik Erken Uyarı Sistemi

Topolojik veri analizi (persistent homology), lojistik regresyon ve derin öğrenmeyle BIST100'de
**önümüzdeki 20 işlem günü içinde %10'dan fazla düşüş** olasılığını tahmin eden bir model.
Walk-forward doğrulama, embargo ve katı bir "t günü ne biliniyordu?" kuralıyla geleceğe ait bilgi
sızıntısı engellenir.

> Yatırım tavsiyesi değildir.

## Durum

| Adım | İçerik | Durum |
|---|---|---|
| 1 | Veri, temizlik, log getiri, hedef değişken | ✅ |
| 2 | Persistent homology, korelasyon ağı, Takens, topolojik hız, Forman–Ricci, Mapper | ✅ |
| 3 | Baz model, Elastic Net, XGBoost, DeLong testi | ✅ |
| 4 | Persistence image + CNN, PersLay, hibrit model | ✅ |
| 5 | Walk-forward + embargo, kalibrasyon, vaka analizleri | ✅ |
| 6 | Katsayılar, SHAP, görseller | ✅ |

## Kurulum ve çalıştırma

Gereksinim: [uv](https://docs.astral.sh/uv/) (Python 3.12'yi kendisi kurar).

```powershell
uv sync
uv run python scripts/01_veri_hazirla.py              # eksik ham veriyi indirir, veri setini kurar
uv run python scripts/01_veri_hazirla.py --cevrimdisi # yalnızca data/raw'dan kurar (ağ yok)
uv run python scripts/01_veri_hazirla.py --yenile     # tüm kaynakları yeniden indirir
uv run python scripts/02_topolojik_ozellikler.py      # topolojik özellikler (~40 sn)
uv run python scripts/03_klasik_modeller.py           # walk-forward: LR, Elastic Net, XGBoost
uv run python scripts/04_derin_ogrenme.py             # walk-forward: PI-CNN, PersLay, LSTM, hibrit (~5 dk)
uv run python scripts/05_final.py                     # kalibrasyon, alarm kuralı, vakalar, final tablo (~1 dk)
uv run python scripts/06_aciklanabilirlik.py          # katsayılar, SHAP, kayma tanısı
uv run pytest                                         # çevrim dışı testler
```

Çıktılar: `data/processed/*.parquet`, [`reports/01_veri_kalitesi.md`](reports/01_veri_kalitesi.md) ve
[`reports/02_topolojik_ozellikler.md`](reports/02_topolojik_ozellikler.md).

## Veri kaynakları

| Seri | Kaynak | Not |
|---|---|---|
| 24 BIST endeksi (XU100, XU030, 4 ana grup, 18 sektör) | İş Yatırım grafik verisi uç noktası | Yahoo'da tam geçmişi olan BIST endeksi yalnızca 4 tane. Resmî olmayan uç nokta; Yahoo ile ortak 3.461 günde göreli fark medyanı 5·10⁻⁷. |
| USD/TRY | Yahoo Finance grafik API'si (`USDTRY=X`) | Doğrudan `requests` ile; ham JSON saklanır. |
| VIX | Cboe resmî günlük geçmiş dosyası | |
| Türkiye 5Y CDS | Investing.com'dan elle indirilen CSV (isteğe bağlı) | Ücretsiz API yok. `data/raw/manual/turkiye_cds_5y.csv` konursa otomatik eklenir. |

Ham yanıtlar `data/raw/` altında değiştirilmeden saklanır; `data/raw/manifest.json` her dosyanın
URL'sini, çekilme anını ve SHA-256 özetini tutar. Veri repoya konmaz (BIST endeks verisinin hakları
Borsa İstanbul'a aittir).

## Sızıntıya karşı kurallar (1. adımda uygulananlar)

* **Bilgi kümesi:** t günü BIST kapanışında (18:00) yalnızca o an bilinen veri kullanılır. VIX
  (New York kapanışı), Yahoo kur çubuğu (Londra gece yarısı) ve CDS bu saatten sonra oluşur; d
  tarihli gözlem en erken d+1'de kullanılır (`hizalama.makroyu_hizala`).
* **Ortak takvim:** Herhangi bir endeksin değeri olmayan gün tüm seriler için atılır; ileri
  doldurma yapılmaz (sahte sıfır getiri üretirdi).
* **Hedef:** Son 20 günün geleceği bilinmediği için etiketsizdir (NaN), 0 sayılmaz.
* **Sessiz düzeltme yok:** Bir endekste |log getiri| > 0,40 (ölçek hatası) görülürse işlem durur.

## Hedef değişken

$$m_t = \min_{k=1..20} \frac{P_{t+k}}{P_t} - 1, \qquad y_t = \mathbb{1}\{m_t < -0{,}10\}$$

XU100, TL bazında. 2015 sonrası 2.971 etiketli günün %10,1'i pozitif, 28 epizot. Sağlamlık için
uç nokta (`y_uc_tl`) ve USD bazlı (`y_dip_usd`, `y_uc_usd`) tanımlar da üretilir. TL bazlı uç nokta
tanımı 2018 kur krizini ve Aralık 2021 kur şokunu hiç etiketlemediği için ana hedef olarak seçilmedi.

## Topolojik özellikler (2. adım)

Her gün için t dahil son 50 işlem gününden dört diyagram ailesi (H0 ve H1) hesaplanır: beş sektörün
getiri bulutu (ham ve pencere içi z-skorlu), 19 sektörün korelasyon uzaklığı ağı ve USD/TRY'nin
Takens gömmesi. Bunlardan landscape normları, kalıcı entropi, toplam/en uzun ömür ve Betti tepesi;
ardışık günler arası Wasserstein uzaklığı ("topolojik hız") ve Forman–Ricci eğriliği türetilir
(59 özellik). Diyagramlar 4. adım için ayrıca saklanır.

* Persistent homology: [ripser](https://github.com/scikit-tda/ripser.py). giotto-tda 0.6.2 numpy<2 ve
  scikit-learn 1.3 istediği için bu yığınla kurulamıyor; özetler açık formüllerle yazıldı ve testlerde
  persim'in bağımsız uygulamasıyla karşılaştırıldı.
* Tüm landscape katmanlarının L^p normu kapalı forma iner: ‖λ‖_p^p = Σ 2(ℓ/2)^{p+1}/(p+1), ℓ = ömür.
* Mapper yalnızca rejim görselleştirmesi içindir, tahmine girmez.

## Klasik modeller ve walk-forward protokolü (3. adım)

Model merdiveni: M0 baz lojistik regresyon (klasik özellikler) → M1 Elastic Net (klasik + topolojik,
ana model) → M2 XGBoost; ablasyonlar M1a (Elastic Net, yalnız klasik) ve M1b (yalnız topolojik).
"Topoloji katkı sağlıyor mu?" sorusunun temiz cevabı M1 − M1a farkıdır.

* Genişleyen pencere, her 126 işlem gününde yeniden eğitim; ilk test günü 2018-01-02.
* Eğitim ile test arası 30 gün: 20 gün arındırma (etiket ufku) + 10 gün embargo.
* Ayar seçimi yalnızca eğitim içinde, ileriye doğru katlarla.
* AUC farkları: DeLong testi ve örtüşen etiketlerin bağımlılığına dayanıklı dairesel blok bootstrap.
* Protokol `ayarlar.py`'de sonuçlardan önce sabitlendi.

**Sonuç (tek çalıştırma, protokol değiştirilmeden):** Test döneminde (2018–2026, 21 kriz epizodu)
ROC-AUC 0,50–0,61. En yükseği yalnız topolojik model (M1b, 0,61), ama blok bootstrap ile hiçbir
model farkı istatistiksel olarak anlamlı değil. DeLong'un "anlamlı" bulduğu farklar, örtüşen
etiketlerin bağımlılığı hesaba katılınca kayboluyor. Ayrıntılar:
[`reports/03_klasik_modeller.md`](reports/03_klasik_modeller.md).

## Derin öğrenme (4. adım)

D1 persistence image + CNN, D2 PersLay (öğrenilebilir diyagram temsili, Carrière vd. 2020; PyTorch'ta
sıfırdan yazıldı çünkü giotto-deep bu yığınla kurulamıyor), D3a LSTM (son 60 günün klasik
özellikleri), D3 hibrit (PersLay + LSTM). Modeller küçük (905–2.650 parametre), 3. adımla aynı
walk-forward blokları; protokol sonuçlardan önce commit'lendi (`1dc2c0f`).

**Sonuç:** Derin modeller basit modelleri geçemedi (ROC-AUC D1 0,46, D2 0,46, D3a 0,55, D3 0,45).
Hibrit, yalnız-LSTM ablasyonundan anlamlı biçimde kötü (ΔAUC −0,10, blok bootstrap p = 0,004).
Topolojik kollu modellerde erken durdurma çoğu blokta 1.–2. epoğu seçti: eğitim döneminden
doğrulama dönemine taşınan bir örüntü öğrenilemedi. Ayrıntılar:
[`reports/04_derin_ogrenme.md`](reports/04_derin_ogrenme.md).

## Kalibrasyon, alarm kuralı ve vaka analizleri (5. adım)

Hiçbir model yeniden eğitilmedi; 3. ve 4. adımın örneklem dışı test tahminleri kullanıldı. Protokol
sonuçlardan önce commit'lendi (`84af4f6`).

* **Kalibrasyon:** Platt ölçeklemesi p = σ(a + b·logit s), b ≥ 0; (a, b) yalnızca önceki blokların,
  etiketi kesinleşmiş test günlerinden. Referans: "her gün eğitim taban oranını söyle" (iklim tahmini),
  Brier beceri skoru BSS = 1 − Brier / Brier_iklim.
* **Alarm kuralı:** skor, modelin kendi son 250 günlük skorlarının %80'lik değerini aşarsa alarm.
* **Olay düzeyi:** her krizde %10'luk düşüşün gerçekleştiği gün E; uyarı penceresi E'den önceki 20 gün.
  Öncülük ve kapsama (pencerenin alarmlı payı); rastlantı karşılaştırması alarm serisinin dairesel
  kaydırmalarıyla, Holm düzeltmesi.

**Sonuç (olumsuz):** Hiçbir model rastlantıdan ayrılamadı.
* Tek model ROC-AUC'lerinin %95 blok bootstrap aralıklarının hepsi 0,5'i içeriyor (Holm p = 1).
* Kalibrasyon ham olasılıkların büyük hatasını gideriyor (Brier 0,18–0,37 → 0,105–0,109), ama
  kalibre olasılıkların hiçbiri iklim tahmininden iyi değil (BSS −0,046 ile −0,002 arası). PersLay ve
  hibrit modelde Platt eğimi her blokta 0 çıktı: geçmiş skorları etiketle ilişkisizdi.
* Alarm kuralında en iyi olay kapsaması D3a (%41, rastlantı %28) ve M0 (%33, rastlantı %20), ikisi de
  Holm p = 0,115. Dört vakanın her birini en az bir model 17–20 gün önceden yakalıyor, ama hiçbir model
  dördünü birden yakalamıyor. Tek tek vaka isabetleri kanıt sayılmaz (%20 alarm oranında bir
  "yakalama" kolay); sistematik ölçüt yukarıdaki kapsama testidir.

Ayrıntılar: [`reports/05_final.md`](reports/05_final.md).

## Açıklanabilirlik: modeller neden çalışmadı? (6. adım)

M0, M1 ve M2'nin 18 blok modeli 3. adımın walk-forward'ı yeniden çalıştırılarak üretildi; test tahminleri
kaydedilenlerle bit bit aynı (fark 0). SHAP için ek paket kullanılmadı: lojistik modellerde kapalı form
φ_j = β_j (z_j − z̄_j), XGBoost'ta kendi kesin TreeSHAP'ı. Protokol commit'i `8fdeb9d`.

* **Topoloji kararı veriyor ama genellemiyor.** SHAP kütlesinin M1'de ~%78'i, M2'de ~%73'ü topolojik
  ailelerden geliyor. En güçlü özellik `nb_ham_h1_entropi` (beş sektörün getiri bulutunda H1 kalıcı
  entropisi): 18 bloğun hepsinde seçildi ve hep pozitif katsayı aldı, ama tek değişkenli AUC'si ilk
  eğitimde 0,80 iken test döneminde 0,58.
* **İlişkilerin yönü kayıyor.** İlk eğitimde |AUC − 0,5| ≥ 0,05 olan 37 özelliğin 2018'de yalnız %27'si
  yönünü korudu (M1'in 2018 AUC'si 0,20); sonraki yıllarda oran %41–68, yani yazı-tura düzeyinde.
* **Ana model kararsız.** Ardışık blokların katsayı vektörleri arası Spearman korelasyonu M1'de medyan
  0,73 (en düşük 0,02), 11 özellikli M0'da 0,96. 2024 sonrası M1, birbiriyle ρ = 0,92 ilişkili
  `tk_h0_L2`'ye büyük negatif, `tk_h0_toplam`'a büyük pozitif ağırlık veriyor: iki benzer serinin
  farkına yaslanan, gürültüye uyan bir yapı. Takens H0 özellikleri USD/TRY oynaklığıyla da ρ ≈ 0,8–0,9 ilişkili.
* **İç doğrulama yanıltıcı.** Ayar seçimindeki iç AUC ile aynı bloğun test AUC'si arasındaki Spearman
  korelasyonu M1'de −0,84 (18 blok; protokol sonrası tanı, bloklar bağımsız değil): eğitimin son
  döneminde iyi çalışan ayar, sonraki dönemde kötü çalışıyor. Rejim değişiminin tipik izi.

Ayrıntılar: [`reports/06_aciklanabilirlik.md`](reports/06_aciklanabilirlik.md).

## Klasör yapısı

```
src/bist_tda/
  ayarlar.py          tüm sabitler (tarihler, ufuk, eşik, endeks listesi, vakalar)
  ham_depo.py         ham yanıt deposu + manifest
  kaynaklar/          isyatirim, yahoo, cboe, cds: indir() ağ, coz() saf fonksiyon
  temizlik.py         hafta sonu, tamamlanmamış gün, ölçek hatası, olağandışı hareket raporu
  hizalama.py         ortak takvim, makro gecikme kuralı, log getiri
  hedef.py            ileri dip/uç getirisi, etiket, epizotlar
  veri_seti.py        1. adımın boru hattı ve kalite raporu
  topoloji.py         Rips diyagramları, landscape/entropi/Betti, Wasserstein, Takens, korelasyon uzaklığı
  egrilik.py          Forman–Ricci eğriliği
  ozellikler.py       kayan pencere özellikleri ve diyagram tablosu
  mapper.py           Mapper (1B/2B mercek, tek bağlantılı kümeleme)
  ozellik_raporu.py   2. adım raporu;  gorsel.py  grafikler
  klasik.py           klasik özellikler (oynaklık, momentum, düşüş, VIX, kur, ortalama korelasyon)
  dogrulama.py        walk-forward blokları, arındırma + embargo, iç katlar
  modeller.py         model tanımları ve walk-forward çalıştırıcı
  istatistik.py       AUC, DeLong testi, dairesel blok bootstrap, Holm düzeltmesi
  klasik_deney.py, model_raporu.py   3. adımın deneyi ve raporu
  derin.py            persistence image, PersLay, CNN/LSTM/hibrit modeller, eğitim döngüsü
  derin_deney.py, derin_raporu.py    4. adımın deneyi ve raporu
  kalibrasyon.py      Platt ölçeklemesi, önsel düzeltme, Brier/BSS, güvenilirlik, ECE
  alarm.py            alarm kuralı, olay tanımı, öncülük, kapsama, kaydırma testi
  final_deney.py, final_raporu.py   5. adımın hesapları ve raporu
  aciklama.py         blok modellerinin yeniden üretimi, doğrusal SHAP, TreeSHAP, kararlılık, kayma
  aciklama_raporu.py  6. adımın raporu
scripts/01_veri_hazirla.py, 02_topolojik_ozellikler.py, 03_klasik_modeller.py, 04_derin_ogrenme.py, 05_final.py,
        06_aciklanabilirlik.py
tests/                sentetik veriyle tanım ve sızıntı testleri
```

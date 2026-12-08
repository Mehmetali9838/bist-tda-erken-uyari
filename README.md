# Borsa İstanbul için Topolojik Erken Uyarı Sistemi

**Soru:** Sektör getirilerinin "şekli" (persistent homology, korelasyon ağı topolojisi, Takens gömmesi),
BIST100'de önümüzdeki 20 işlem günü içinde %10'dan fazla düşüşü önceden haber verir mi?

**Cevap:** Sızıntısız bir walk-forward testte, hayır. Klasik ve topolojik özelliklerle 9 model
(lojistik regresyon, Elastic Net, XGBoost, persistence image + CNN, PersLay, LSTM, hibrit)
2018–2026 arasındaki 2.214 test gününde rastlantıdan ayrılamadı. Proje bunu ve nedenini gösteriyor.

Sonraki dört adım aynı kilitli protokolle başka soruları sınadı: haber verisi (7), konformal VaR ve
rejim modeli (8), klasik grafik formasyonları (9) ve grafik görüntüsünden derin öğrenme (10).
Kısa cevap: risk ölçümünde konformal yöntem kapsamayı tutturuyor; getiri tahmininde ise hiçbir yöntem
basit bir kısa vadeli tersine dönüş etkisinin ötesine geçmiyor.

![Özet](reports/figures/ozet.png)

> Yatırım tavsiyesi değildir.

## Ne buldum

* **Sinyal yok.** 9 modelin ROC-AUC'si 0,45–0,61; %95 blok bootstrap aralıklarının hepsi 0,5'i
  içeriyor. Kalibre olasılıklar "her gün taban oranı söyle" tahmininden iyi değil (Brier beceri
  skoru ≤ 0). Alarm kuralı kriz öncesi pencereleri rastlantıdan anlamlı fazla kapsamıyor.
* **Topoloji karar veriyor ama genellemiyor.** Model kararlarının (SHAP) ~%75'i topolojik
  özelliklerden geliyor. En güçlüsü (getiri bulutunun H1 kalıcı entropisi) eğitimde AUC 0,80, testte 0,58.
* **Neden: ilişkiler kayıyor.** Eğitimde öğrenilen özellik–kriz yönlerinin 2018'de yalnız %27'si
  korundu; sonraki yıllarda oran yazı-tura düzeyinde. Elastic Net'in katsayıları bloklar arasında
  kararsız; ayar seçimindeki iç doğrulama başarısı testteki başarıyla ters ilişkili (ρ = −0,84).
* **Daha karmaşık model daha iyi değil.** Derin modeller basit lojistik regresyonu geçemedi; hibrit
  model kendi yalnız-LSTM ablasyonundan anlamlı biçimde kötü.
* **Haber ve derin dizi modelleri de değiştirmedi (7. adım).** GDELT haber özellikleri ne kriz
  tahminini ne oynaklık tahminini iyileştirdi; oynaklıkta en iyisi basit HAR modeli.
* **Konformal VaR kapsamayı tutturuyor, kaybı değil (8. adım).** Uyarlanabilir konformal yöntem 24
  endeksin hepsinde %1 ve %5 aşım oranını tutturdu, ama %1'de kantil kaybı filtrelenmiş tarihsel
  simülasyondan anlamlı biçimde kötü. Topolojik gösterge Markov rejim modeline katkı vermedi.
* **Grafik formasyonları ve CNN: sinyal küçük ve bilinen (9.–10. adım).** 77 payda on klasik formasyonun
  30 hipotezinden yalnız ikisi (ters omuz-baş-omuz ve üçgen dip, 1 gün, ~10 baz puan) Holm sonrası
  anlamlı. Grafik görüntüsü CNN'i payları rastlantıdan biraz iyi sıralıyor (IC +0,019) ama basit 7
  özellikli lojistik modeli geçemiyor; öğrendiği desen kısa vadeli tersine dönüş. Formasyon göstergeleri
  eklemek tahmini kötüleştiriyor.
* **Naif istatistik yanıltırdı.** Klasik modellerde DeLong testi üç AUC farkını p < 0,01 ile
  "anlamlı" buluyor. Örtüşen 20 günlük etiketlerin bağımlılığı blok bootstrap ile hesaba katılınca
  üçü de kayboluyor.

## Nasıl güvenilir kılındı

* **Sızıntı yok:** t günü kapanışında yalnızca o an bilinen veri kullanılır (VIX ve kur bir gün
  gecikmeli). Eğitim ile test arasında 30 gün boşluk var (20 gün etiket ufku + 10 gün embargo).
  Ayar seçimi yalnız eğitim içinde yapılır. Bunların her biri sentetik veriyle testlerde doğrulanır.
* **Sonuçtan önce kilit:** Her modelleme adımının protokolü (`src/bist_tda/ayarlar.py`) sonuçlar
  görülmeden sabitlendi; ardından tek çalıştırma yapıldı ve sonuca bakıp ayar değiştirilmedi.
  4.–10. adımlarda kilit ayrı bir commit'tir ve git geçmişinde sonucundan önce gelir. 3. adımda
  protokol ve sonuç aynı commit'e girdi; o adım için kilidin git kanıtı yok.

  | Adım | Protokol commit'i | Sonuç commit'i |
  |---|---|---|
  | 3. Klasik modeller | — (sonuçla aynı commit) | `cfd62ca` |
  | 4. Derin öğrenme | `c38c754` | `d236ef4` |
  | 5. Kalibrasyon, alarm, vakalar | `385c75d` | `172999e` |
  | 6. Açıklanabilirlik | `f4404f7` | `0900e4f` |
  | 7. Haber + LSTM/Transformer | `f7cf0f1` | `96c283a` |
  | 8. Konformal VaR, Markov rejimi | `3b9bc8b` | `44e994d` |
  | 9. Grafik formasyonları | `517c8c5` | `59a6a40` |
  | 9b. Hassas fiyatla duyarlılık (sonradan, açıkça işaretli) | — | `03549e6` |
  | 10. Grafik görüntüsü CNN'i | `e0ae007` | `c843e9b` |

* **Yeniden üretilebilirlik:** Ham veri yanıtları SHA-256 özetleriyle saklanır. 6. adımda 54 blok
  modeli yeniden eğitildi ve 3. adımın tahminleri bit bit aynı çıktı.
* **Hazır kütüphane yerine açık formül:** giotto-tda ve giotto-deep bu yığınla kurulamadığı için
  landscape normları, PersLay ve SHAP sıfırdan yazıldı. Hepsi bağımsız uygulamalara (persim, xgboost)
  ya da tanım gereği sağlanması gereken eşitliklere karşı test edildi.

## Raporlar

| Adım | İçerik | Rapor |
|---|---|---|
| 1 | Veri, temizlik, hedef değişken | [`01_veri_kalitesi.md`](reports/01_veri_kalitesi.md) |
| 2 | Persistent homology, korelasyon ağı, Takens, topolojik hız, Forman–Ricci, Mapper | [`02_topolojik_ozellikler.md`](reports/02_topolojik_ozellikler.md) |
| 3 | Baz model, Elastic Net, XGBoost, DeLong ve blok bootstrap | [`03_klasik_modeller.md`](reports/03_klasik_modeller.md) |
| 4 | Persistence image + CNN, PersLay, LSTM, hibrit | [`04_derin_ogrenme.md`](reports/04_derin_ogrenme.md) |
| 5 | Kalibrasyon, alarm kuralı, olay ve vaka analizleri, final tablo | [`05_final.md`](reports/05_final.md) |
| 6 | Katsayılar, SHAP, kayma tanısı | [`06_aciklanabilirlik.md`](reports/06_aciklanabilirlik.md) |
| 7 | GDELT haber özellikleri, LSTM/Transformer, kriz ve oynaklık | [`07_haber.md`](reports/07_haber.md) |
| 8 | Konformal VaR (24 endeks), topolojik Markov rejimi | [`08_risk_rejim.md`](reports/08_risk_rejim.md) |
| 9 | Lo–Mamaysky–Wang formasyonları, 77 pay | [`09_formasyon.md`](reports/09_formasyon.md), [`09b_formasyon_hassas.md`](reports/09b_formasyon_hassas.md) |
| 10 | Grafik görüntüsü CNN'i, lojistik karşılaştırma | [`10_cnn.md`](reports/10_cnn.md) |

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
uv run python scripts/07_ozet_gorseli.py              # README özet görseli
uv run python scripts/08_haber_indir.py               # 7. adım: GDELT Türkiye satırları (uzun sürer, kaldığı yerden devam eder)
uv run python scripts/09_haber_deneyi.py              # 7. adım: haber deneyi (~20 dk)
uv run python scripts/10_risk_rejim.py                # 8. adım: konformal VaR ve Markov rejimi
uv run python scripts/11_hisse_indir.py               # 9.–10. adım: 77 payın günlük verisi
uv run python scripts/12_formasyon.py                 # 9. adım: formasyon testi
uv run python scripts/14_formasyon_duyarlilik.py      # 9b: hassas toplam getiri fiyatıyla tekrar
uv run python scripts/13_cnn.py                       # 10. adım: CNN (CPU'da ~2 saat)
uv run pytest                                         # çevrim dışı testler
```

Ara veriler `data/processed/*.parquet` altına, raporlar ve grafikler `reports/` altına yazılır.

## Veri kaynakları

| Seri | Kaynak | Not |
|---|---|---|
| 24 BIST endeksi (XU100, XU030, 4 ana grup, 18 sektör) | İş Yatırım grafik verisi uç noktası | Yahoo'da tam geçmişi olan BIST endeksi yalnızca 4 tane. Resmî olmayan uç nokta; Yahoo ile ortak 3.461 günde göreli fark medyanı 5·10⁻⁷. |
| USD/TRY | Yahoo Finance grafik API'si (`USDTRY=X`) | Doğrudan `requests` ile; ham JSON saklanır. |
| VIX | Cboe resmî günlük geçmiş dosyası | |
| 77 BIST payı (9.–10. adım) | İş Yatırım `HisseTekil` uç noktası | Resmî olmayan uç nokta. Düzeltilmiş kapanış 4 ondalığa yuvarlandığı için 10. adımda OHLC ve toplam getiri endeksi ham alanlardan yeniden kuruldu. Evren bugün işlem gören paylar (hayatta kalma yanlılığı). |
| Haber (7. adım) | GDELT 1.0 günlük olay dosyaları | Türkiye ile ilgili satırlar; günlük haber hacmi, ton, Goldstein ölçeği gibi özellikler. |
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
(59 özellik; bunlardan ortalama korelasyon `ag_ort_kor` modellerde klasik özellik sayılır, kalan
58'i topolojik). Diyagramlar 4. adım için ayrıca saklanır.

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
walk-forward blokları; protokol sonuçlardan önce commit'lendi (`c38c754`).

**Sonuç:** Derin modeller basit modelleri geçemedi (ROC-AUC D1 0,46, D2 0,46, D3a 0,55, D3 0,45).
Hibrit, yalnız-LSTM ablasyonundan anlamlı biçimde kötü (ΔAUC −0,10, blok bootstrap p = 0,004).
Topolojik kollu modellerde erken durdurma çoğu blokta 1.–2. epoğu seçti: eğitim döneminden
doğrulama dönemine taşınan bir örüntü öğrenilemedi. Ayrıntılar:
[`reports/04_derin_ogrenme.md`](reports/04_derin_ogrenme.md).

## Kalibrasyon, alarm kuralı ve vaka analizleri (5. adım)

Hiçbir model yeniden eğitilmedi; 3. ve 4. adımın örneklem dışı test tahminleri kullanıldı. Protokol
sonuçlardan önce commit'lendi (`385c75d`).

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
φ_j = β_j (z_j − z̄_j), XGBoost'ta kendi kesin TreeSHAP'ı. Protokol commit'i `f4404f7`.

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

## Haber verisi (7. adım)

GDELT olay kayıtlarından Türkiye'nin haber payı, ton, Goldstein ölçeği, çatışma ve protesto payları
(5 günlük pencere, iki gün yayın gecikmesi payıyla); 3. ve 4. adımın kriz
modellerine (Elastic Net, LSTM) ve yeni bir Transformer'a eklendi, ayrıca 20 günlük oynaklık tahmini
için HAR, Ridge, LSTM ve Transformer karşılaştırıldı.

**Sonuç:** Haber hiçbir karşılaştırmada anlamlı katkı vermedi (Holm p ≥ 0,27). Oynaklıkta en iyi model
basit HAR; derin dizi modelleri ondan %10–24 daha büyük hata yaptı. Ayrıntılar:
[`reports/07_haber.md`](reports/07_haber.md).

## Konformal VaR ve topolojik rejim (8. adım)

* **VaR:** tarihsel simülasyon, GJR-GARCH-t, filtrelenmiş tarihsel simülasyon (FHS) ve uyarlanabilir
  konformal çıkarımla (ACI) düzeltilmiş FHS; Kupiec ve Christoffersen testleri, pinball kaybı.
* **Rejim:** iki durumlu Markov modeli; geçiş olasılıkları sabit, oynaklığa ya da topolojik bir göstergeye bağlı.

**Sonuç:** ACI, XU100'de ve 24 endeksin hepsinde aşım oranını tutturan tek yöntem; ama %1'de kantil
kaybı FHS'den anlamlı biçimde kötü (Holm p = 0,016): kapsamayı tutturmanın bedeli
daha kötü kantil tahmini. Topolojik geçişli rejim modeli log skorda ve kriz ayrımında katkı vermedi. Ayrıntılar:
[`reports/08_risk_rejim.md`](reports/08_risk_rejim.md).

## Klasik grafik formasyonları (9. adım)

Lo, Mamaysky ve Wang'ın (2000) on formasyonu (omuz-baş-omuz, genişleyen/üçgen/dikdörtgen tepe ve dip,
ikili tepe ve dip). Bunlar herkese açık, matematiksel olarak tanımlı formasyonlardır; bankaların kendi
iç katalogları yayımlanmadığı için akademik tanımlar kullanıldı. 38 günlük pencerede çekirdek
düzeltme, uç noktalar, kurallar; yalnız o güne kadarki veri. Sonuç ölçüsü oynaklığa göre ölçeklenmiş,
piyasa ortalamasından arındırılmış 1/5/20 günlük getiri; tarih düzeyinde blok bootstrap, 30 hipotezde Holm.

**Sonuç:** 46.828 sinyalde 2/30 hipotez anlamlı: ters omuz-baş-omuz (+9,5 baz puan) ve üçgen dip
(+12,3 baz puan), ikisi de 1 gün ve teknik analizin beklediği yönde. Etkiler işlem maliyetini
karşılamayacak kadar küçük ve kısa vadeli tersine dönüşle karışıyor olabilir. Hassas toplam getiri
fiyatıyla tekrar (9b, sonuçtan sonra yapılan duyarlılık analizi) aynı sonucu verdi. Ayrıntılar:
[`reports/09_formasyon.md`](reports/09_formasyon.md).

## Grafik görüntüsünden derin öğrenme (10. adım)

Jiang, Kelly ve Xiu (2023) tarzı: son 20 günün 64 × 60 siyah-beyaz grafiği (fiyat çubukları, 20 günlük
ortalama, hacim), 3 evrişim bloklu CNN, 3 tohumlu topluluk. Hedef: 5 günlük getirinin o günün kesitsel
medyanını aşması. Eğitim 2005–2012, doğrulama 2013–2014, test Şubat 2015 sonrası (213 bin görüntü).
Karşılaştırma: 7 fiyat özellikli lojistik model (L1) ve L1 + 10 formasyon göstergesi (L2).

**Sonuç:** CNN'in günlük sıralama korelasyonu (IC) +0,019, sıfırdan anlamlı ve iki alt dönemde de
pozitif. Ama L1'i geçemiyor (fark −0,009, p = 0,14). Ortalama görüntüler CNN'in kısa vadeli tersine
dönüşü öğrendiğini gösteriyor: son günlerde düşen, hacmi azalan paylar göreli olarak toparlanıyor.
Formasyon göstergeleri IC'yi küçük ama anlamlı biçimde düşürüyor. AUC ≈ 0,51; ekonomik büyüklük yok.
Ayrıntılar: [`reports/10_cnn.md`](reports/10_cnn.md).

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
  haber_depo.py, haber_ozellik.py, derin_haber.py, haber_deney.py, haber_raporu.py   7. adım
  risk.py, rejim.py, risk_raporu.py   8. adım: VaR yöntemleri, kapsama testleri, Markov rejim modeli
  formasyon.py, formasyon_deney.py    9. adım: çekirdek düzeltme, formasyon kuralları, bootstrap
  goruntu.py, cnn_deney.py            10. adım: grafik görüntüleri, CNN, lojistik karşılaştırma, IC
scripts/01_veri_hazirla.py … 14_formasyon_duyarlilik.py   adım betikleri; 07_ozet_gorseli.py README görseli
tests/                sentetik veriyle tanım ve sızıntı testleri
```

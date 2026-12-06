# 3. Adım: Klasik Modeller

Oluşturulma (UTC): 2026-12-06T10:14:18+00:00.

## Protokol (sonuçlar görülmeden önce `ayarlar.py`'de sabitlendi)

* Örneklem: 2015-01-02 → 2026-12-04 (2991 işlem günü). Hedef `y`: 20 işlem günü içinde XU100 kapanışı < −%10.
* Walk-forward, genişleyen pencere: ilk test günü 2018-01-02; her 126 işlem gününde yeniden eğitim (18 blok).
* Eğitim ile test arası 30 gün: 20 gün arındırma (etiket ufku) + 10 gün embargo. İlk blokta eğitim 2015-01-02 → 2017-11-17.
* Ayar seçimi yalnız eğitim içinde: 3 ileriye doğru kat (eğitimin son yarısı), aynı boşlukla; ölçüt ROC-AUC.
* Elastic Net ızgarası C ∈ [0.01, 0.03, 0.1, 0.3], l1_ratio ∈ [0.2, 0.5, 0.8]; XGBoost {'max_depth': [2, 3], 'min_child_weight': [5, 20]} + {'n_estimators': 300, 'learning_rate': 0.05, 'subsample': 0.8, 'colsample_bytree': 0.8}.
* Sınıf dengesizliği: lojistik modellerde `class_weight='balanced'`, XGBoost'ta `scale_pos_weight = n_negatif / n_pozitif` (her eğitim bloğunda).
* Lojistik modellerde özellikler, eğitim bloğunda öğrenilen sıra tabanlı normal dönüşümden geçer (QuantileTransformer); XGBoost ham değerleri kullanır.
* Özellik kümeleri: klasik 11, topolojik 58.
* Önceden belirlenen karşılaştırmalar: M1 > M0?, M1 > M1a?, M2 > M1?, M1a > M0?. DeLong testi + dairesel blok bootstrap (blok 60 gün, 2000 tekrar).

## Test dönemi

2214 etiketli test günü, 258 pozitif (taban oran 0,117), 21 kriz epizodu. Son 20 günün etiketi henüz yok; bu günler metriklere girmez ama tahmin edilir.

## Sonuçlar (havuzlanmış test tahminleri)

| Model | Açıklama | ROC-AUC (± DeLong SE) | PR-AUC | Brier |
|---|---|---:|---:|---:|
| M0 | Baz lojistik regresyon (klasik) | 0,550 (± 0,020) | 0,212 | 0,366 |
| M1 | Elastic Net (klasik + topolojik) | 0,577 (± 0,021) | 0,174 | 0,302 |
| M1a | Elastic Net (yalnız klasik) | 0,521 (± 0,020) | 0,194 | 0,320 |
| M1b | Elastic Net (yalnız topolojik) | 0,613 (± 0,020) | 0,177 | 0,295 |
| M2 | XGBoost (klasik + topolojik) | 0,500 (± 0,019) | 0,121 | 0,180 |

PR-AUC'nin rastgele tahmindeki değeri taban orandır. Brier skoru, sınıf ağırlıkları olasılıkları yukarı ittiği için bu aşamada kalibrasyon ölçüsü olarak yorumlanmamalı; kalibrasyon 5. adımın konusu.

![ROC ve PR](figures/03_roc_pr.png)

## AUC karşılaştırmaları

DeLong testi gözlemlerin bağımsız olduğunu varsayar; örtüşen etiketler yüzünden p-değerleri fazla iyimserdir. Blok bootstrap bu bağımlılığı blok içinde korur; karar için ona bakın.

| Karşılaştırma | ΔAUC | DeLong z | DeLong p | Blok bootstrap %95 aralık | Bootstrap p |
|---|---:|---:|---:|---|---:|
| M1 − M0 | 0,027 | 1,19 | 0,234 | [-0,120; 0,171] | 0,769 |
| M1 − M1a | 0,056 | 2,71 | 0,007 | [-0,065; 0,188] | 0,452 |
| M2 − M1 | -0,077 | -3,76 | < 0,001 | [-0,200; 0,033] | 0,193 |
| M1a − M0 | -0,029 | -2,94 | 0,003 | [-0,091; 0,025] | 0,392 |

## Tanı: yıllara göre ROC-AUC (protokol sonrası eklendi, karar için kullanılmaz)

Havuzlanmış AUC'nin yıllar arasında ne kadar oynadığını gösterir. Bir yılda az sayıda kriz epizodu olduğu için tek tek değerler çok gürültülüdür.

| Yıl | Gün | Pozitif | Epizot | M0 | M1 | M1a | M1b | M2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 251 | 16 | 3 | 0,336 | 0,196 | 0,375 | 0,152 | 0,352 |
| 2019 | 249 | 31 | 2 | 0,414 | 0,909 | 0,487 | 0,911 | 0,342 |
| 2020 | 252 | 46 | 2 | 0,619 | 0,422 | 0,511 | 0,458 | 0,458 |
| 2021 | 249 | 21 | 2 | 0,750 | 0,486 | 0,790 | 0,473 | 0,709 |
| 2022 | 252 | 13 | 3 | 0,840 | 0,813 | 0,860 | 0,705 | 0,559 |
| 2023 | 248 | 47 | 3 | 0,511 | 0,699 | 0,489 | 0,678 | 0,506 |
| 2024 | 250 | 25 | 2 | 0,475 | 0,606 | 0,464 | 0,650 | 0,576 |
| 2025 | 251 | 14 | 2 | 0,866 | 0,762 | 0,893 | 0,498 | 0,845 |
| 2026 | 212 | 45 | 3 | 0,462 | 0,504 | 0,351 | 0,628 | 0,362 |

## Kriz olasılıkları zaman içinde

![Olasılıklar](figures/03_olasiliklar.png)

## Bloklarda seçilen ayarlar

* **M1**: C=0,01, l1_ratio=0,8 ×4; C=0,03, l1_ratio=0,8 ×4; C=0,1, l1_ratio=0,8 ×3; C=0,3, l1_ratio=0,2 ×3; C=0,1, l1_ratio=0,2 ×2; C=0,3, l1_ratio=0,8 ×1; C=0,3, l1_ratio=0,5 ×1. İç doğrulama AUC medyanı 0,696.
* **M1a**: C=0,01, l1_ratio=0,5 ×5; C=0,3, l1_ratio=0,2 ×4; C=0,03, l1_ratio=0,8 ×3; C=0,3, l1_ratio=0,8 ×2; C=0,01, l1_ratio=0,2 ×1; C=0,01, l1_ratio=0,8 ×1; C=0,03, l1_ratio=0,5 ×1; C=0,1, l1_ratio=0,8 ×1. İç doğrulama AUC medyanı 0,678.
* **M1b**: C=0,01, l1_ratio=0,8 ×6; C=0,03, l1_ratio=0,8 ×3; C=0,1, l1_ratio=0,8 ×3; C=0,01, l1_ratio=0,5 ×2; C=0,3, l1_ratio=0,2 ×2; C=0,3, l1_ratio=0,5 ×1; C=0,1, l1_ratio=0,5 ×1. İç doğrulama AUC medyanı 0,653.
* **M2**: max_depth=3, min_child_weight=20 ×8; max_depth=2, min_child_weight=5 ×5; max_depth=2, min_child_weight=20 ×3; max_depth=3, min_child_weight=5 ×2. İç doğrulama AUC medyanı 0,642.

## Ana model (M1): son eğitimdeki katsayılar

Son blok (eğitim 2869 gün, 265 kriz günü), C=0,3, l1_ratio=0,2; 66/69 katsayı sıfırdan farklı (saga yakınsadı: evet). Katsayılar normal-nicelik ölçeğinde: özellik 1 standart sapma artınca log-odds değişimi. Pozitif = kriz olasılığını artırır. Ayrıntılı yorum (SHAP) 6. adımda.

| Özellik | Tür | Katsayı |
|---|---|---:|
| `nb_ham_h1_entropi` | topolojik | 1,874 |
| `tk_h0_L2` | topolojik | -1,773 |
| `nb_ham_h1_sayi` | topolojik | -1,490 |
| `tk_h0_toplam` | topolojik | 1,349 |
| `xu100_ov60` | klasik | -1,272 |
| `forman_yogunluk` | topolojik | -1,187 |
| `ag_h1_maks` | topolojik | 0,964 |
| `xu100_ov20` | klasik | 0,938 |
| `nb_ham_h1_maks` | topolojik | 0,927 |
| `nb_std_h0_L1` | topolojik | -0,871 |
| `usdtry_ov20` | klasik | -0,830 |
| `tk_h1_toplam` | topolojik | -0,803 |
| `nb_ham_h0_L2` | topolojik | 0,753 |
| `nb_std_h1_maks` | topolojik | -0,684 |
| `nb_ham_h1_L1` | topolojik | -0,586 |
| `usdtry_mom20` | klasik | 0,570 |
| `ag_h1_toplam` | topolojik | -0,568 |
| `tk_h1_entropi` | topolojik | 0,558 |
| `nb_ham_h1_betti_maks` | topolojik | 0,553 |
| `tk_h0_maks` | topolojik | 0,552 |

## Son gün (2026-12-04) için model çıktıları

Bu tarihin etiketi 20 işlem günü sonra belli olacak. Olasılıklar sınıf ağırlıklı modellerden geldiği için kalibre değildir; aynı modelin geçmiş dağılımına göre sıralaması daha anlamlıdır. Yatırım tavsiyesi değildir.

| Model | Olasılık | Test dönemindeki yüzdelik sırası |
|---|---:|---:|
| M0 | 0,428 | %31 |
| M1 | 0,066 | %12 |
| M1a | 0,438 | %29 |
| M1b | 0,874 | %92 |
| M2 | 0,010 | %18 |

## Süreler

M0 0 sn, M1 77 sn, M1a 5 sn, M1b 33 sn, M2 19 sn.

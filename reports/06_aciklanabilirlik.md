# 6. Adım: Katsayılar, SHAP ve Kayma Tanısı

Oluşturulma (UTC): 2026-12-06T22:03:47+00:00.

## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)

* Açıklanan modeller: M0 (Baz lojistik regresyon (klasik)), M1 (Elastic Net (klasik + topolojik)), M2 (XGBoost (klasik + topolojik)). Her bloğun modeli 3. adımın walk-forward'ı aynen yeniden çalıştırılarak üretildi.
* Lojistik modellerde SHAP kapalı formdur: φ_j = β_j · (z_j − z̄_j), z = eğitimde öğrenilen sıra-normal dönüşüm, z̄ = eğitim ortalaması. XGBoost'ta kesin TreeSHAP. Birim: log-odds. Her blok kendi modeliyle, kendi test günlerinde açıklanır.
* Katsayılar karşılaştırılabilir: dönüşüm her özelliği eğitimde standart normale çevirir.
* Kararlılık: seçilme sıklığı (β ≠ 0 blok payı), işaret tutarlılığı |Σ sign β| / #{β ≠ 0} (1 = hep aynı yön), ardışık blokların katsayı vektörleri arası Spearman korelasyonu.
* Kayma tanısı: tek değişkenli ROC-AUC, ilk eğitim döneminde ve her test yılında. İlk eğitimde |AUC − 0,5| ≥ 0,05 olan özelliklerin her yıl yönünü koruma oranı (rastgele: %50).
* Isı haritalarında ilk 20 özellik gösterilir.

## Yeniden üretim

| Model | En büyük mutlak tahmin farkı |
|---|---:|
| M0 | 0.0e+00 |
| M1 | 0.0e+00 |
| M2 | 0.0e+00 |

Açıklanan modeller 3.–5. adımlarda değerlendirilen modellerin kendisidir.

## Ayar seçimi: iç doğrulama ile test karşılaştırması

İç AUC, ayar seçiminde eğitim içindeki ileriye doğru katların ortalamasıdır; test AUC aynı bloğun örneklem dışı sonucudur (pozitifi olmayan bloklarda tanımsız).

| Blok | Test başı | M1: C | M1: l1 | M1: β ≠ 0 | M1: iç AUC | M1: test AUC | M2: derinlik | M2: min_child_weight | M2: iç AUC | M2: test AUC |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 2018-01-02 | 0,1 | 0,2 | 69 | 0,866 | 0,272 | 2 | 5 | 0,732 | 0,240 |
| 1 | 2018-07-02 | 0,01 | 0,8 | 2 | 0,908 | 0,186 | 2 | 5 | 0,408 | 0,305 |
| 2 | 2019-01-03 | 0,1 | 0,8 | 32 | 0,677 | 0,872 | 2 | 5 | 0,581 | 0,484 |
| 3 | 2019-07-05 | 0,1 | 0,8 | 32 | 0,734 | 0,762 | 2 | 5 | 0,454 | 0,371 |
| 4 | 2020-01-08 | 0,1 | 0,8 | 33 | 0,744 | 0,374 | 2 | 5 | 0,460 | 0,537 |
| 5 | 2020-07-09 | 0,01 | 0,8 | 6 | 0,670 | 0,812 | 3 | 20 | 0,502 | 0,863 |
| 6 | 2021-01-08 | 0,01 | 0,8 | 8 | 0,713 | 0,252 | 3 | 20 | 0,512 | 0,564 |
| 7 | 2021-07-09 | 0,01 | 0,8 | 12 | 0,637 | 0,949 | 3 | 20 | 0,525 | 0,845 |
| 8 | 2022-01-12 | 0,03 | 0,8 | 23 | 0,646 | 0,848 | 3 | 20 | 0,682 | 0,904 |
| 9 | 2022-07-18 | 0,03 | 0,8 | 25 | 0,689 | 0,655 | 3 | 20 | 0,666 | 0,205 |
| 10 | 2023-01-11 | 0,3 | 0,8 | 51 | 0,741 | 0,747 | 3 | 20 | 0,655 | 0,576 |
| 11 | 2023-07-21 | 0,03 | 0,8 | 24 | 0,700 | 0,676 | 3 | 20 | 0,679 | 0,480 |
| 12 | 2024-01-17 | 0,03 | 0,8 | 22 | 0,654 | 0,788 | 3 | 20 | 0,640 | 0,742 |
| 13 | 2024-07-24 | 0,3 | 0,2 | 67 | 0,693 | 0,572 | 2 | 20 | 0,645 | 0,687 |
| 14 | 2025-01-21 | 0,3 | 0,5 | 60 | 0,659 | 0,841 | 2 | 20 | 0,606 | 0,965 |
| 15 | 2025-07-28 | 0,1 | 0,2 | 61 | 0,708 | 0,506 | 3 | 5 | 0,762 | 0,418 |
| 16 | 2026-01-22 | 0,3 | 0,2 | 65 | 0,765 | 0,535 | 2 | 20 | 0,726 | 0,705 |
| 17 | 2026-07-29 | 0,3 | 0,2 | 66 | 0,648 | 0,820 | 3 | 5 | 0,663 | 0,724 |

M1: iç AUC ortalaması 0,714, test AUC ortalaması 0,637; bloklar arasında iç ve test AUC'nin Spearman korelasyonu -0,84 (18 blok).

M2: iç AUC ortalaması 0,606, test AUC ortalaması 0,590; bloklar arasında iç ve test AUC'nin Spearman korelasyonu -0,06 (18 blok).

## Katsayılar ve kararlılık

* M0: ardışık blokların katsayı vektörleri arası Spearman korelasyonu medyan 0,96, en düşük 0,80 (17 çift).
* M1: ardışık blokların katsayı vektörleri arası Spearman korelasyonu medyan 0,73, en düşük 0,02 (17 çift).

![M1 katsayıları](figures/06_m1_katsayilar.png)

| Özellik | Aile | Seçilme | İşaret tutarlılığı | Ortalama β | Tek değişkenli AUC: ilk eğitim | Tek değişkenli AUC: test |
|---|---|---:|---:|---:|---:|---:|
| `nb_ham_h1_entropi` | Nokta bulutu (ham) | %100 | 1,00 | 0,993 | 0,800 | 0,578 |
| `xu100_ov60` | Klasik | %56 | 1,00 | -0,562 | 0,578 | 0,394 |
| `nb_std_h1_maks` | Nokta bulutu (z-skor) | %94 | 1,00 | -0,521 | 0,376 | 0,446 |
| `xu100_ov20` | Klasik | %94 | 1,00 | 0,502 | 0,680 | 0,538 |
| `usdtry_mom20` | Klasik | %89 | 1,00 | 0,495 | 0,423 | 0,555 |
| `tk_h0_L2` | Takens (USD/TRY) | %61 | 0,82 | -0,483 | 0,541 | 0,387 |
| `tk_h0_toplam` | Takens (USD/TRY) | %61 | 0,64 | 0,348 | 0,581 | 0,377 |
| `forman_yogunluk` | Forman–Ricci | %78 | 1,00 | -0,374 | 0,473 | 0,421 |
| `usdtry_ov20` | Klasik | %78 | 0,71 | -0,275 | 0,631 | 0,357 |
| `nb_ham_h1_sayi` | Nokta bulutu (ham) | %39 | 0,71 | -0,298 | 0,771 | 0,553 |
| `nb_std_h0_entropi` | Nokta bulutu (z-skor) | %78 | 1,00 | 0,333 | 0,628 | 0,504 |
| `nb_std_h0_L1` | Nokta bulutu (z-skor) | %56 | 1,00 | -0,330 | 0,419 | 0,584 |
| `xu100_mom60` | Klasik | %78 | 1,00 | 0,323 | 0,628 | 0,540 |
| `nb_ham_h1_betti_maks` | Nokta bulutu (ham) | %89 | 0,75 | 0,288 | 0,734 | 0,605 |
| `ag_h1_maks` | Korelasyon ağı | %78 | 1,00 | 0,297 | 0,581 | 0,603 |
| `nb_ham_h0_L2` | Nokta bulutu (ham) | %39 | 1,00 | 0,273 | 0,530 | 0,483 |
| `nb_ham_h1_maks` | Nokta bulutu (ham) | %50 | 1,00 | 0,214 | 0,527 | 0,484 |
| `nb_std_h1_sayi` | Nokta bulutu (z-skor) | %56 | 1,00 | -0,213 | 0,622 | 0,519 |
| `tk_h0_maks` | Takens (USD/TRY) | %56 | 0,80 | 0,165 | 0,533 | 0,401 |
| `tk_h1_toplam` | Takens (USD/TRY) | %72 | 0,54 | -0,186 | 0,510 | 0,387 |

M0 (baz, L2 cezalı, yalnız klasik) katsayıları:

| Özellik | Ortalama β | En küçük | En büyük | İşaret tutarlılığı |
|---|---:|---:|---:|---:|
| `xu100_ov20` | 1,122 | 0,560 | 1,732 | 1,00 |
| `usdtry_ov20` | -0,568 | -0,918 | 0,221 | 0,67 |
| `usdtry_mom20` | 0,572 | -0,131 | 0,853 | 0,89 |
| `xu100_ov60` | -0,410 | -1,129 | 0,781 | 0,67 |
| `xu100_mom60` | 0,519 | 0,226 | 1,166 | 1,00 |
| `ag_ort_kor` | -0,417 | -0,842 | -0,112 | 1,00 |
| `xu100_mom250` | -0,009 | -0,579 | 0,645 | 0,11 |
| `vix` | 0,177 | -0,119 | 0,837 | 0,56 |
| `xu100_mom20` | 0,166 | -0,054 | 0,548 | 0,56 |
| `vix_deg20` | -0,177 | -0,513 | 0,009 | 0,67 |
| `xu100_dusus250` | -0,062 | -0,216 | 0,028 | 0,67 |

## SHAP: hangi özellik aileleri karar veriyor?

Pay = ailenin özelliklerinin |φ| toplamı / tüm özelliklerin |φ| toplamı (test günleri üzerinden, blok başına; tabloda blokların ortalaması). M0 yalnız klasik özellik kullanır.

![Aile payları](figures/06_aile_paylari.png)

| Aile | Özellik sayısı | M1 payı | M2 payı |
|---|---:|---:|---:|
| Klasik | 11 | %22 | %27 |
| Nokta bulutu (ham) | 12 | %25 | %20 |
| Nokta bulutu (z-skor) | 12 | %13 | %15 |
| Korelasyon ağı | 12 | %10 | %15 |
| Takens (USD/TRY) | 12 | %26 | %15 |
| Forman–Ricci | 2 | %2 | %1 |
| Topolojik hız | 8 | %3 | %5 |

## M2 (XGBoost) SHAP önemleri

![M2 SHAP](figures/06_m2_shap.png)

## Kayma tanısı: eğitimde öğrenilen yön testte korunuyor mu?

![Tek değişkenli AUC](figures/06_tek_auc.png)

İlk eğitimde |AUC − 0,5| ≥ 0,05 olan 37 özellik için her test yılında yönünü koruyanların payı (rastgele yön: %50):

| Yıl | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Yön korunan | %27 | %57 | %46 | %59 | %65 | %68 | %43 | %43 | %41 |

Not: aynı aileden özellikler birbirine çok bağımlıdır (2. adımda 36 çift |ρ_s| > 0,95), bu yüzden oranlar bağımsız özelliklerden hesaplanmış gibi okunmamalıdır.

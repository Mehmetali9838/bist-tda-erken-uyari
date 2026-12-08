# 8. adım: Konformal VaR ve topolojik Markov rejimi

Test: 2018-01-02 → 2026-12-04 (2234 gün), 18 blok. Protokol `ayarlar.py` 8. adım bölümünde, sonuçlardan önce kilitlendi. Aralıklar %95 dairesel blok bootstrap (60 gün, 2000 tekrar).

## A. Bir gün sonrası VaR (XU100)

### α = %1

`isabet` aşım oranı (hedef α); `p_uc` Kupiec, `p_cc` Christoffersen koşullu kapsama (p < 0,05: model reddedilir); `pinball` küçük olan iyi.

| model | etiket | isabet | lr_uc | p_uc | p_ind | p_cc | ardisik_asim | pinball |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | Tarihsel simülasyon (250 gün) | 0.0148 | 4.4800 | 0.0343 | 0.0122 | 0.0046 | 3 | 0.0736 |
| V1 | GJR-GARCH(1,1)-t | 0.0170 | 9.1629 | 0.0025 | 0.2514 | 0.0053 | 0 | 0.0690 |
| V2 | Filtrelenmiş tarihsel simülasyon | 0.0143 | 3.7211 | 0.0537 | 0.3347 | 0.0977 | 0 | 0.0672 |
| V3 | Uyarlanabilir konformal FHS (ACI) | 0.0098 | 0.0053 | 0.9422 | 0.5082 | 0.8013 | 0 | 0.0762 |

### α = %5

`isabet` aşım oranı (hedef α); `p_uc` Kupiec, `p_cc` Christoffersen koşullu kapsama (p < 0,05: model reddedilir); `pinball` küçük olan iyi.

| model | etiket | isabet | lr_uc | p_uc | p_ind | p_cc | ardisik_asim | pinball |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| V0 | Tarihsel simülasyon (250 gün) | 0.0568 | 2.1166 | 0.1457 | 0.0024 | 0.0034 | 16 | 0.2063 |
| V1 | GJR-GARCH(1,1)-t | 0.0613 | 5.6438 | 0.0175 | 0.5680 | 0.0505 | 10 | 0.2017 |
| V2 | Filtrelenmiş tarihsel simülasyon | 0.0546 | 0.9719 | 0.3242 | 0.3611 | 0.4054 | 9 | 0.2011 |
| V3 | Uyarlanabilir konformal FHS (ACI) | 0.0506 | 0.0159 | 0.8998 | 0.5842 | 0.8541 | 7 | 0.2029 |

Önceden belirlenen karşılaştırmalar (ΔPinball = L_B − L_A; pozitif: A daha iyi; Holm 4 test):

| karsilastirma | fark | alt | ust | p | p_holm |
| --- | --- | --- | --- | --- | --- |
| V3 vs V2 (α=0.01) | -0.00899 | -0.01508 | -0.00309 | 0.00400 | 0.01600 |
| V3 vs V1 (α=0.01) | -0.00723 | -0.01330 | -0.00126 | 0.01700 | 0.05100 |
| V3 vs V2 (α=0.05) | -0.00177 | -0.00439 | 0.00076 | 0.16600 | 0.33200 |
| V3 vs V1 (α=0.05) | -0.00120 | -0.00448 | 0.00194 | 0.42100 | 0.42100 |

Tanı — 24 endeksin tümü (ortak günlerde ortalama kayıp, test edilmedi):

| alfa | karsilastirma | fark | alt | ust | Kupiec geçen V0 | Kupiec geçen V1 | Kupiec geçen V2 | Kupiec geçen V3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.01000 | V3 vs V2 (havuz) | -0.00649 | -0.00916 | -0.00404 | 7/24 | 6/24 | 18/24 | 24/24 |
| 0.01000 | V3 vs V1 (havuz) | -0.00512 | -0.00818 | -0.00212 | 7/24 | 6/24 | 18/24 | 24/24 |
| 0.05000 | V3 vs V2 (havuz) | -0.00175 | -0.00343 | -0.00003 | 15/24 | 6/24 | 15/24 | 24/24 |
| 0.05000 | V3 vs V1 (havuz) | -0.00092 | -0.00307 | 0.00142 | 15/24 | 6/24 | 15/24 | 24/24 |

Yıllara göre aşım oranı, α = %1 (tanı):

| yil | V0 | V1 | V2 | V3 |
| --- | --- | --- | --- | --- |
| 2018 | 0.0359 | 0.0040 | 0.0040 | 0.0080 |
| 2019 | 0.0120 | 0.0120 | 0.0120 | 0.0120 |
| 2020 | 0.0198 | 0.0357 | 0.0357 | 0.0159 |
| 2021 | 0.0120 | 0.0201 | 0.0161 | 0.0120 |
| 2022 | 0.0040 | 0.0317 | 0.0238 | 0.0079 |
| 2023 | 0.0161 | 0.0242 | 0.0161 | 0.0081 |
| 2024 | 0.0040 | 0.0040 | 0.0040 | 0.0040 |
| 2025 | 0.0120 | 0.0080 | 0.0080 | 0.0080 |
| 2026 | 0.0172 | 0.0129 | 0.0086 | 0.0129 |

![VaR](figures/08_var.png)

## C. Markov rejim modeli (XU100)

`log_skor`: bir gün sonrası öngörü yoğunluğunun ortalama log değeri (büyük olan iyi). `auc_kriz`: filtrelenmiş P(gergin)'in 3. adımın kriz etiketine göre ROC-AUC'si.

| model | etiket | log_skor | auc_kriz | auc_alt | auc_ust | ort_gergin_olasilik |
| --- | --- | --- | --- | --- | --- | --- |
| R0 | Markov, sabit geçiş | -1.8551 | 0.5116 | 0.4315 | 0.5906 | 0.1726 |
| R1 | Markov, geçiş ← 20 günlük oynaklık | -1.8566 | 0.5070 | 0.4281 | 0.5828 | 0.2022 |
| R2 | Markov, geçiş ← topolojik gösterge | -1.8581 | 0.5022 | 0.4186 | 0.5782 | 0.2024 |
| GARCH | GJR-GARCH-t (başvuru) | -1.8456 | — | — | — | — |

Önceden belirlenen karşılaştırmalar (Holm 3 test):

| karsilastirma | fark | alt | ust | p | p_holm |
| --- | --- | --- | --- | --- | --- |
| ΔLS R2 − R0 | -0.0030 | -0.0089 | 0.0027 | 0.3310 | 0.9930 |
| ΔLS R2 − R1 | -0.0015 | -0.0084 | 0.0057 | 0.7130 | 1.0000 |
| ΔAUC R2 − R1 | -0.0048 | -0.0706 | 0.0568 | 0.8940 | 1.0000 |

Blok başına: R2'nin seçtiği topolojik özellik, |ρ| (eğitimde), gergin rejimde kalma olasılığının ortak değişkene duyarlılığı `b_gergin` (pozitif: gösterge yükselince gergin rejim kalıcılaşır):

| blok | test_bas | R2_ozellik | R2_rho | R1_b_gergin | R2_b_gergin | R0_sigma_sakin | R0_sigma_gergin |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 2018-01-02 | nb_ham_h0_toplam | 0.489 | 3.538 | 0.536 | 1.143 | 2.641 |
| 1 | 2018-07-02 | nb_std_h0_toplam | 0.420 | 3.644 | -1.924 | 1.152 | 2.656 |
| 2 | 2019-01-03 | nb_ham_h0_toplam | 0.415 | 2.029 | 0.467 | 1.160 | 2.500 |
| 3 | 2019-07-05 | nb_std_h1_L2 | 0.383 | 2.321 | -0.523 | 1.152 | 2.485 |
| 4 | 2020-01-08 | nb_ham_h0_toplam | 0.355 | 2.576 | 0.415 | 1.159 | 2.486 |
| 5 | 2020-07-09 | nb_std_h1_L2 | 0.333 | 1.478 | -2.251 | 1.166 | 2.655 |
| 6 | 2021-01-08 | nb_std_h1_maks | 0.354 | 1.565 | -0.541 | 1.153 | 2.579 |
| 7 | 2021-07-09 | nb_std_h1_maks | 0.326 | 1.241 | -0.551 | 1.144 | 2.652 |
| 8 | 2022-01-12 | nb_std_h1_maks | 0.312 | 1.204 | -0.521 | 1.127 | 2.617 |
| 9 | 2022-07-18 | nb_std_h1_maks | 0.320 | 0.973 | -0.437 | 1.152 | 2.898 |
| 10 | 2023-01-11 | nb_ham_h0_toplam | 0.338 | 1.006 | -0.223 | 1.152 | 2.888 |
| 11 | 2023-07-21 | nb_ham_h0_toplam | 0.401 | 0.802 | 0.046 | 1.168 | 3.008 |
| 12 | 2024-01-17 | nb_ham_h0_toplam | 0.438 | 0.638 | 0.119 | 1.165 | 2.864 |
| 13 | 2024-07-24 | nb_ham_h0_toplam | 0.430 | 0.499 | 0.116 | 1.170 | 2.829 |
| 14 | 2025-01-21 | nb_ham_h0_toplam | 0.422 | 0.481 | 0.153 | 1.185 | 2.855 |
| 15 | 2025-07-28 | nb_ham_h0_toplam | 0.412 | 0.458 | 0.094 | 1.195 | 2.955 |
| 16 | 2026-01-22 | nb_ham_h0_toplam | 0.388 | 0.520 | 0.129 | 1.193 | 2.947 |
| 17 | 2026-07-29 | nb_ham_h0_toplam | 0.395 | 0.500 | 0.040 | 1.198 | 2.938 |

![Rejim](figures/08_rejim.png)

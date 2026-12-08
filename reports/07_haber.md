# 7. adım: Haber verisi (GDELT) ve derin dizi modelleri

Test: 2018-01-02 → 2026-12-04, 18 blok; kriz değerlendirmesi 2214 gün (258 pozitif), oynaklık 2214 gün. Süre 18 dk.
Protokol `ayarlar.py` 7. adım bölümünde, sonuçlardan önce kilitlendi. Aralıklar %95 dairesel blok bootstrap (60 gün, 2000 tekrar); Holm düzeltmesi her hedefin 4 karşılaştırması içinde.

## Kriz (20 gün içinde XU100 < −%10)

| model | etiket | auc | alt | ust |
| --- | --- | --- | --- | --- |
| M1a | Elastic Net, klasik (3. adım) | 0.521 | 0.418 | 0.645 |
| KH | Elastic Net, klasik + haber | 0.527 | 0.434 | 0.626 |
| D3a | LSTM, klasik (4. adım) | 0.549 | 0.446 | 0.660 |
| KS | LSTM, klasik + haber | 0.521 | 0.425 | 0.623 |
| KTa | Transformer, klasik | 0.535 | 0.445 | 0.636 |
| KT | Transformer, klasik + haber | 0.564 | 0.457 | 0.681 |

Önceden belirlenen karşılaştırmalar (ΔAUC = A − B):

| karsilastirma | fark | alt | ust | p | p_holm |
| --- | --- | --- | --- | --- | --- |
| KH − M1a | 0.006 | -0.077 | 0.088 | 0.937 | 1.000 |
| KS − D3a | -0.027 | -0.157 | 0.095 | 0.697 | 1.000 |
| KT − KTa | 0.029 | -0.073 | 0.134 | 0.634 | 1.000 |
| KT − M1a | 0.043 | -0.088 | 0.178 | 0.590 | 1.000 |

## Oynaklık (gelecek 20 günün log gerçekleşen oynaklığı)

`r2_har` = 1 − MSE / MSE(HAR): HAR'a göre iyileşme payı.

| model | etiket | mse | mae | r2_har | korelasyon |
| --- | --- | --- | --- | --- | --- |
| O0 | HAR (OLS) | 0.1206 | 0.2693 | 0.0000 | 0.2737 |
| OHa | Ridge, HAR + klasik | 0.1229 | 0.2693 | -0.0184 | 0.2929 |
| OH | Ridge, HAR + klasik + haber | 0.1238 | 0.2704 | -0.0260 | 0.2665 |
| OSa | LSTM, HAR + klasik | 0.1328 | 0.2874 | -0.1006 | 0.1592 |
| OS | LSTM, HAR + klasik + haber | 0.1395 | 0.2965 | -0.1560 | 0.1326 |
| OTa | Transformer, HAR + klasik | 0.1491 | 0.3031 | -0.2355 | 0.1256 |
| OT | Transformer, HAR + klasik + haber | 0.1376 | 0.2938 | -0.1405 | 0.2109 |

Önceden belirlenen karşılaştırmalar (ΔMSE = MSE_B − MSE_A; pozitif: A daha iyi):

| karsilastirma | fark | alt | ust | p | p_holm |
| --- | --- | --- | --- | --- | --- |
| OH vs OHa | -0.0009 | -0.0063 | 0.0044 | 0.7640 | 0.8820 |
| OS vs OSa | -0.0067 | -0.0138 | 0.0006 | 0.0690 | 0.2760 |
| OT vs OTa | 0.0115 | -0.0131 | 0.0352 | 0.3380 | 0.8820 |
| OT vs O0 | -0.0169 | -0.0504 | 0.0107 | 0.2940 | 0.8820 |

## Yıllara göre (tanı, test edilmedi)

| yil | AUC M1a | AUC KH | AUC D3a | AUC KS | AUC KTa | AUC KT | MSE O0 | MSE OHa | MSE OH | MSE OSa | MSE OS | MSE OTa | MSE OT |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2018 | 0.375 | 0.310 | 0.296 | 0.211 | 0.474 | 0.260 | 0.057 | 0.052 | 0.067 | 0.065 | 0.076 | 0.059 | 0.061 |
| 2019 | 0.487 | 0.623 | 0.541 | 0.506 | 0.440 | 0.267 | 0.078 | 0.071 | 0.071 | 0.094 | 0.077 | 0.083 | 0.075 |
| 2020 | 0.511 | 0.635 | 0.491 | 0.593 | 0.425 | 0.750 | 0.218 | 0.208 | 0.196 | 0.172 | 0.184 | 0.194 | 0.192 |
| 2021 | 0.790 | 0.607 | 0.666 | 0.587 | 0.701 | 0.668 | 0.174 | 0.214 | 0.222 | 0.233 | 0.231 | 0.253 | 0.236 |
| 2022 | 0.860 | 0.690 | 0.762 | 0.721 | 0.892 | 0.823 | 0.139 | 0.148 | 0.135 | 0.135 | 0.159 | 0.135 | 0.091 |
| 2023 | 0.489 | 0.464 | 0.506 | 0.481 | 0.445 | 0.515 | 0.140 | 0.157 | 0.161 | 0.173 | 0.176 | 0.191 | 0.153 |
| 2024 | 0.464 | 0.445 | 0.655 | 0.640 | 0.536 | 0.550 | 0.049 | 0.044 | 0.045 | 0.081 | 0.109 | 0.121 | 0.183 |
| 2025 | 0.893 | 0.781 | 0.632 | 0.811 | 0.810 | 0.794 | 0.146 | 0.133 | 0.149 | 0.161 | 0.168 | 0.205 | 0.172 |
| 2026 | 0.351 | 0.358 | 0.260 | 0.337 | 0.292 | 0.284 | 0.078 | 0.070 | 0.059 | 0.071 | 0.064 | 0.093 | 0.064 |

## Derin modellerin eğitimi

| model | medyan epok | parametre |
| --- | --- | --- |
| KS | 2.000 | 2833 |
| KT | 2.000 | 5889 |
| KTa | 2.000 | 5649 |
| OS | 2.500 | 3025 |
| OSa | 3.000 | 2065 |
| OT | 2.000 | 5937 |
| OTa | 3.000 | 5697 |

Ridge alfa seçimleri (blok sayısı): {'OHa': {1000.0: 18}, 'OH': {1000.0: 18}}

## Transformer dikkat profili

Dikkat havuzlamasının test günleri üzerinden ortalama ağırlığı. Tanıdır: modelin hangi gecikmedeki günün temsilini öne çıkardığını gösterir, o günün nedensel etkisini değil.

![Dikkat](figures/07_dikkat.png)

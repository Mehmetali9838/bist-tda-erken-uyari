# 9b. Duyarlılık: 9. adım, hassas toplam getiri kapanışıyla

Kaynağın yuvarlanmış düzeltilmiş kapanışı yerine ham fiyatlardan kurulan toplam getiri endeksi (kaynaklar.isyatirim_hisse.coz_ohlc). Kurallar 9. adımla aynı. Sorun 9. adım sonuçlarından sonra bulunduğu için bu bir duyarlılık analizidir; ana sonuç 09_formasyon.md'dir.

Protokol `src/bist_tda/ayarlar.py` (9. adım bölümü) içinde sonuçlardan önce kilitlendi; bu rapor tek çalıştırmanın çıktısıdır (1.1 dk).

## Veri ve yöntem

* 77 BIST payı, İş Yatırım düzeltilmiş kapanış; sinyal günleri 03.01.2005 – 07.12.2026. Evren bugün işlem gören paylardır (hayatta kalma yanlılığı: borsadan çıkmış paylar yok).
* Tespit: Lo, Mamaysky ve Wang (2000). 38 günlük pencerede Gauss çekirdekli Nadaraya–Watson düzeltme (bant = 0,3 × birini-dışarıda-bırak CV), uç noktalar, on formasyon kuralı; formasyon son 3 günde tamamlanmış olmalı. Yalnız T'ye kadarki veri kullanılır.
* Sonuç: z = log(P_{T+h}/P_T) / (σ_T √h), σ_T son 250 günün std'si; fazla getiri e = z − (o günün kesit ortalaması). H0: sinyalden sonra E[e] = 0.
* Çıkarım: işlem günleri üzerinde dairesel blok bootstrap (60 gün, 2000 tekrar); 30 hipotezde Holm düzeltmesi.

## Ana sonuç

Holm sonrası %5 düzeyinde anlamlı: **2 / 30** hipotez.
* Ters omuz-baş-omuz, 1 gün: ē = +0.038 σ, fazla getiri +9.9 baz puan, n = 8827 (TA yönüyle uyumlu).
* Üçgen dip, 1 gün: ē = +0.043 σ, fazla getiri +12.4 baz puan, n = 3797 (TA yönüyle uyumlu).

## Tablo

| Formasyon | Ufuk | Sinyal | ē (σ) | %95 aralık | Fazla getiri (bp) | TA yönü | İşaret uyumu | p | p (Holm) |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| Omuz-baş-omuz | 1 | 8857 | −0.016 | [−0.034, +0.000] | −4.6 | − | 0.55 | 0.060 | 1.000 |
| Ters omuz-baş-omuz | 1 | 8827 | +0.038 | [+0.024, +0.054] | +9.9 | + | 0.46 | 0.000 | 0.000 |
| Genişleyen tepe | 1 | 2634 | −0.005 | [−0.037, +0.026] | −0.7 | − | 0.54 | 0.757 | 1.000 |
| Genişleyen dip | 1 | 2275 | −0.024 | [−0.056, +0.010] | −7.4 | + | 0.42 | 0.138 | 1.000 |
| Üçgen tepe | 1 | 3397 | −0.012 | [−0.035, +0.012] | −3.0 | − | 0.54 | 0.349 | 1.000 |
| Üçgen dip | 1 | 3797 | +0.043 | [+0.020, +0.070] | +12.4 | + | 0.45 | 0.000 | 0.000 |
| Dikdörtgen tepe | 1 | 4787 | −0.005 | [−0.026, +0.016] | −0.8 | − | 0.54 | 0.637 | 1.000 |
| Dikdörtgen dip | 1 | 4810 | +0.014 | [−0.006, +0.036] | +3.9 | + | 0.45 | 0.188 | 1.000 |
| İkili tepe | 1 | 4689 | +0.009 | [−0.013, +0.030] | +0.8 | − | 0.55 | 0.434 | 1.000 |
| İkili dip | 1 | 4894 | −0.006 | [−0.026, +0.013] | −2.5 | + | 0.46 | 0.559 | 1.000 |
| Omuz-baş-omuz | 5 | 8856 | −0.010 | [−0.025, +0.005] | −4.3 | − | 0.54 | 0.221 | 1.000 |
| Ters omuz-baş-omuz | 5 | 8813 | +0.018 | [+0.003, +0.033] | +10.7 | + | 0.47 | 0.018 | 0.504 |
| Genişleyen tepe | 5 | 2633 | −0.002 | [−0.029, +0.026] | −0.9 | − | 0.54 | 0.871 | 1.000 |
| Genişleyen dip | 5 | 2272 | −0.002 | [−0.036, +0.033] | −4.0 | + | 0.46 | 0.855 | 1.000 |
| Üçgen tepe | 5 | 3389 | +0.007 | [−0.018, +0.033] | +3.5 | − | 0.53 | 0.580 | 1.000 |
| Üçgen dip | 5 | 3797 | +0.029 | [−0.000, +0.056] | +17.2 | + | 0.46 | 0.052 | 1.000 |
| Dikdörtgen tepe | 5 | 4786 | +0.010 | [−0.015, +0.033] | +1.6 | − | 0.53 | 0.422 | 1.000 |
| Dikdörtgen dip | 5 | 4806 | +0.017 | [−0.006, +0.040] | +6.6 | + | 0.46 | 0.143 | 1.000 |
| İkili tepe | 5 | 4685 | +0.002 | [−0.018, +0.025] | +1.5 | − | 0.54 | 0.829 | 1.000 |
| İkili dip | 5 | 4894 | −0.012 | [−0.036, +0.011] | −8.4 | + | 0.45 | 0.357 | 1.000 |
| Omuz-baş-omuz | 20 | 8839 | −0.014 | [−0.031, +0.004] | −14.1 | − | 0.55 | 0.134 | 1.000 |
| Ters omuz-baş-omuz | 20 | 8808 | +0.003 | [−0.014, +0.020] | +8.4 | + | 0.47 | 0.759 | 1.000 |
| Genişleyen tepe | 20 | 2630 | −0.013 | [−0.045, +0.021] | −22.0 | − | 0.55 | 0.411 | 1.000 |
| Genişleyen dip | 20 | 2271 | −0.002 | [−0.038, +0.034] | −7.9 | + | 0.47 | 0.887 | 1.000 |
| Üçgen tepe | 20 | 3376 | −0.008 | [−0.036, +0.021] | −3.1 | − | 0.53 | 0.606 | 1.000 |
| Üçgen dip | 20 | 3789 | −0.002 | [−0.034, +0.028] | −4.6 | + | 0.46 | 0.872 | 1.000 |
| Dikdörtgen tepe | 20 | 4784 | −0.007 | [−0.034, +0.022] | −17.9 | − | 0.54 | 0.660 | 1.000 |
| Dikdörtgen dip | 20 | 4805 | −0.013 | [−0.036, +0.013] | −16.6 | + | 0.45 | 0.340 | 1.000 |
| İkili tepe | 20 | 4672 | +0.007 | [−0.018, +0.033] | +12.4 | − | 0.53 | 0.570 | 1.000 |
| İkili dip | 20 | 4894 | +0.009 | [−0.021, +0.041] | +10.3 | + | 0.46 | 0.547 | 1.000 |

## Tanılar (aileye girmez)

### LMW tarzı Kolmogorov–Smirnov (1 gün, sinyal z'leri ve tüm pay-günler)

Bağımsızlık varsayar; aynı günlerdeki sinyaller bağımlı olduğu için p küçük çıkmaya yatkındır.

| Formasyon | n | KS | p (bağımsızlık varsayımıyla) |
|---|---:|---:|---:|
| Omuz-baş-omuz | 8857 | 0.035 | 7.96e-10 |
| Ters omuz-baş-omuz | 8827 | 0.038 | 5.71e-11 |
| Genişleyen tepe | 2634 | 0.024 | 0.0954 |
| Genişleyen dip | 2275 | 0.050 | 1.97e-05 |
| Üçgen tepe | 3397 | 0.025 | 0.0298 |
| Üçgen dip | 3797 | 0.040 | 9.01e-06 |
| Dikdörtgen tepe | 4787 | 0.048 | 9.28e-10 |
| Dikdörtgen dip | 4810 | 0.052 | 1.31e-11 |
| İkili tepe | 4689 | 0.030 | 0.000371 |
| İkili dip | 4894 | 0.023 | 0.0132 |

### Alt dönemler (ē, σ)

| Formasyon | Ufuk | 2005–2015 | 2016–son |
|---|---:|---:|---:|
| Genişleyen dip | 1 | −0.021 | −0.026 |
| Genişleyen dip | 5 | −0.007 | +0.000 |
| Genişleyen dip | 20 | +0.026 | −0.019 |
| Genişleyen tepe | 1 | +0.001 | −0.008 |
| Genişleyen tepe | 5 | −0.026 | +0.011 |
| Genişleyen tepe | 20 | −0.026 | −0.006 |
| İkili dip | 1 | −0.000 | −0.011 |
| İkili dip | 5 | −0.011 | −0.012 |
| İkili dip | 20 | +0.016 | +0.004 |
| İkili tepe | 1 | −0.000 | +0.016 |
| İkili tepe | 5 | +0.008 | −0.003 |
| İkili tepe | 20 | +0.004 | +0.010 |
| Omuz-baş-omuz | 1 | −0.023 | −0.011 |
| Omuz-baş-omuz | 5 | −0.022 | +0.000 |
| Omuz-baş-omuz | 20 | −0.020 | −0.008 |
| Ters omuz-baş-omuz | 1 | +0.034 | +0.041 |
| Ters omuz-baş-omuz | 5 | +0.002 | +0.030 |
| Ters omuz-baş-omuz | 20 | −0.020 | +0.020 |
| Dikdörtgen dip | 1 | −0.003 | +0.030 |
| Dikdörtgen dip | 5 | −0.004 | +0.036 |
| Dikdörtgen dip | 20 | −0.030 | +0.003 |
| Dikdörtgen tepe | 1 | −0.002 | −0.008 |
| Dikdörtgen tepe | 5 | −0.011 | +0.030 |
| Dikdörtgen tepe | 20 | −0.021 | +0.008 |
| Üçgen dip | 1 | +0.046 | +0.042 |
| Üçgen dip | 5 | +0.033 | +0.026 |
| Üçgen dip | 20 | −0.003 | −0.002 |
| Üçgen tepe | 1 | −0.004 | −0.017 |
| Üçgen tepe | 5 | −0.004 | +0.015 |
| Üçgen tepe | 20 | −0.031 | +0.010 |

### Yıllara göre sinyal sayısı

| Yıl | BBOT | BTOP | DBOT | DTOP | HS | IHS | RBOT | RTOP | TBOT | TTOP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2005 | 44 | 73 | 140 | 124 | 284 | 263 | 154 | 143 | 134 | 98 |
| 2006 | 70 | 78 | 159 | 138 | 268 | 235 | 117 | 101 | 104 | 119 |
| 2007 | 74 | 84 | 253 | 214 | 316 | 310 | 206 | 203 | 126 | 115 |
| 2008 | 94 | 61 | 112 | 123 | 226 | 211 | 111 | 102 | 121 | 168 |
| 2009 | 39 | 66 | 133 | 148 | 267 | 258 | 155 | 145 | 173 | 89 |
| 2010 | 53 | 116 | 204 | 233 | 344 | 392 | 228 | 247 | 152 | 105 |
| 2011 | 92 | 68 | 229 | 176 | 386 | 380 | 218 | 223 | 170 | 195 |
| 2012 | 77 | 100 | 255 | 324 | 460 | 447 | 356 | 389 | 164 | 110 |
| 2013 | 97 | 97 | 236 | 195 | 410 | 387 | 247 | 237 | 157 | 148 |
| 2014 | 89 | 122 | 316 | 271 | 517 | 520 | 317 | 306 | 171 | 149 |
| 2015 | 121 | 102 | 310 | 257 | 511 | 488 | 262 | 304 | 167 | 169 |
| 2016 | 112 | 131 | 242 | 342 | 533 | 516 | 351 | 334 | 198 | 168 |
| 2017 | 110 | 161 | 315 | 296 | 604 | 579 | 483 | 471 | 202 | 149 |
| 2018 | 179 | 143 | 263 | 250 | 483 | 508 | 267 | 260 | 156 | 216 |
| 2019 | 144 | 129 | 241 | 250 | 453 | 428 | 214 | 218 | 180 | 125 |
| 2020 | 121 | 145 | 180 | 157 | 417 | 435 | 217 | 207 | 299 | 194 |
| 2021 | 145 | 148 | 275 | 253 | 436 | 467 | 260 | 252 | 193 | 217 |
| 2022 | 97 | 165 | 188 | 172 | 386 | 378 | 138 | 128 | 245 | 172 |
| 2023 | 150 | 146 | 192 | 148 | 325 | 332 | 63 | 76 | 230 | 190 |
| 2024 | 133 | 221 | 196 | 227 | 405 | 451 | 149 | 138 | 204 | 178 |
| 2025 | 141 | 167 | 270 | 272 | 517 | 516 | 203 | 183 | 185 | 193 |
| 2026 | 138 | 142 | 277 | 192 | 439 | 466 | 180 | 187 | 151 | 210 |

Toplam sinyal (2005 sonrası): 49796.

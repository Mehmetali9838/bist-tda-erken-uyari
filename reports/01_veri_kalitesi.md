# 1. Adım: Veri Kalitesi Raporu

Oluşturulma (UTC): 2026-12-06T09:28:26+00:00. Ham veri başlangıcı 2013-01-01, modelleme örneklemi 2015-01-01 sonrası. Hedef ufku 20 işlem günü, eşik −%10.

## Kaynaklar ve ham dosyalar

| Ham dosya | Çekilme (UTC) | Bayt | SHA-256 (ilk 12) |
|---|---|---:|---|
| `cboe/VIX_History.csv` | 2026-12-06T09:27:27+00:00 | 475,624 | `768a06929407` |
| `isyatirim/XBANK.json` | 2026-12-06T09:23:34+00:00 | 90,665 | `4a4fc0e415e9` |
| `isyatirim/XELKT.json` | 2026-12-06T09:23:43+00:00 | 83,865 | `459caa48f165` |
| `isyatirim/XFINK.json` | 2026-12-06T09:23:36+00:00 | 88,349 | `ee5ffc6da612` |
| `isyatirim/XGIDA.json` | 2026-12-06T09:23:38+00:00 | 90,696 | `0080e2a1c828` |
| `isyatirim/XGMYO.json` | 2026-12-06T09:23:37+00:00 | 87,803 | `457d8595ed5c` |
| `isyatirim/XHOLD.json` | 2026-12-06T09:23:35+00:00 | 88,282 | `1c67038ced34` |
| `isyatirim/XILTM.json` | 2026-12-06T09:23:44+00:00 | 87,491 | `f7268669de58` |
| `isyatirim/XINSA.json` | 2026-12-06T09:23:45+00:00 | 88,436 | `e0dcb8c7ca6e` |
| `isyatirim/XKAGT.json` | 2026-12-06T09:23:42+00:00 | 88,278 | `6e6ca36954e1` |
| `isyatirim/XKMYA.json` | 2026-12-06T09:23:39+00:00 | 89,414 | `01d2ce5e9fee` |
| `isyatirim/XMANA.json` | 2026-12-06T09:23:39+00:00 | 90,317 | `0924339fc333` |
| `isyatirim/XMESY.json` | 2026-12-06T09:23:40+00:00 | 90,295 | `3d0e7860efb2` |
| `isyatirim/XSGRT.json` | 2026-12-06T09:23:36+00:00 | 91,118 | `baeb6d8fcf5f` |
| `isyatirim/XTAST.json` | 2026-12-06T09:23:41+00:00 | 88,690 | `2e31d96f055c` |
| `isyatirim/XTCRT.json` | 2026-12-06T09:23:46+00:00 | 90,555 | `206402a58ed1` |
| `isyatirim/XTEKS.json` | 2026-12-06T09:23:42+00:00 | 87,699 | `146e05fd3655` |
| `isyatirim/XTRZM.json` | 2026-12-06T09:23:45+00:00 | 85,237 | `a96d276177e0` |
| `isyatirim/XU030.json` | 2026-12-06T09:23:31+00:00 | 89,611 | `f218ce6960aa` |
| `isyatirim/XU100.json` | 2026-12-06T09:23:30+00:00 | 89,096 | `14063afaa38a` |
| `isyatirim/XUHIZ.json` | 2026-12-06T09:23:33+00:00 | 88,264 | `489b7b86fcaa` |
| `isyatirim/XULAS.json` | 2026-12-06T09:23:47+00:00 | 90,036 | `046bf969b2d8` |
| `isyatirim/XUMAL.json` | 2026-12-06T09:23:31+00:00 | 90,082 | `0fbf2cedee4e` |
| `isyatirim/XUSIN.json` | 2026-12-06T09:23:32+00:00 | 89,948 | `95917f9e0c32` |
| `isyatirim/XUTEK.json` | 2026-12-06T09:23:34+00:00 | 89,560 | `bd97eae853d5` |
| `yahoo/USDTRY_X.json` | 2026-12-06T09:27:27+00:00 | 380,884 | `a6ec2a76e44d` |
| `yahoo/XU100.IS.json` | 2026-12-06T09:27:28+00:00 | 371,461 | `2bdc2c66d5ab` |

## Seriler

| Seri | Kaynak | İlk | Son | Satır | Hafta sonu atılan | Tamamlanmamış gün atılan | \|log getiri\| > %15 |
|---|---|---|---|---:|---|---|---|
| XU100 | İş Yatırım | 2013-01-01 | 2026-12-04 | 3493 | — | — | — |
| XU030 | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | — | — | — |
| XUMAL | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28, 2016-11-05 | — | — |
| XUSIN | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XUHIZ | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XUTEK | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | 2017-11-16 (-0.15) |
| XBANK | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XHOLD | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XSGRT | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XFINK | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | 2018-05-02 (-0.19), 2018-05-03 (-0.16), 2018-05-25 (-0.18), 2018-05-29 (-0.17) … (+2) |
| XGMYO | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XGIDA | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XKMYA | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | — | — | — |
| XMANA | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XMESY | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XTAST | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XTEKS | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28, 2016-11-05 | — | — |
| XKAGT | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XELKT | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XILTM | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28, 2016-11-05 | — | — |
| XINSA | İş Yatırım | 2013-02-04 | 2026-12-04 | 3470 | 2015-11-28 | — | — |
| XTRZM | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | 2020-03-12 (-0.16) |
| XTCRT | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | 2015-11-28 | — | — |
| XULAS | İş Yatırım | 2013-01-01 | 2026-12-04 | 3494 | — | — | 2013-06-03 (-0.15) |
| USDTRY | Yahoo Finance | 2013-01-01 | 2026-12-04 | 3625 | — | — | 2018-08-13 (+0.21), 2021-12-21 (-0.21) |
| VIX | Cboe | 2013-01-02 | 2026-12-04 | 3537 | — | — | 2013-02-20 (+0.18), 2013-02-25 (+0.29), 2013-03-18 (+0.17), 2013-04-15 (+0.36) … (+192) |

Ölçek hatası denetimi: BIST endekslerinde |log getiri| > 0.4 olan gün yok (olsaydı işlem hatayla dururdu).

## Ortak BIST işlem takvimi

3469 işlem günü, 2013-02-04 → 2026-12-04. Bir günde herhangi bir endeksin değeri yoksa o gün TÜM seriler için atılır (ileri doldurma sahte sıfır getiri üretirdi).

| Atılan gün | Değeri olmayan seriler |
|---|---|
| 2013-01-01 | XINSA |
| 2013-01-02 | XINSA |
| 2013-01-03 | XINSA |
| 2013-01-04 | XINSA |
| 2013-01-07 | XINSA |
| 2013-01-08 | XINSA |
| 2013-01-09 | XINSA |
| 2013-01-10 | XINSA |
| 2013-01-11 | XINSA |
| 2013-01-14 | XINSA |
| 2013-01-15 | XINSA |
| 2013-01-16 | XINSA |
| 2013-01-17 | XINSA |
| 2013-01-18 | XINSA |
| 2013-01-21 | XINSA |
| 2013-01-22 | XINSA |
| 2013-01-23 | XINSA |
| 2013-01-24 | XINSA |
| 2013-01-25 | XINSA |
| 2013-01-28 | XINSA |
| 2013-01-29 | XINSA |
| 2013-01-30 | XINSA |
| 2013-01-31 | XINSA |
| 2013-02-01 | XINSA |
| 2023-02-08 | XU100 |

## Çapraz kontrol: İş Yatırım XU100 ↔ Yahoo XU100.IS

Ortak 3461 günde göreli fark: medyan 4.9e-07, %99'luk 3.6e-05, en büyük 6.0e-04 (2013-05-06).

* Yalnız Yahoo'da olan günler (1): 2023-02-08
* Yalnız İş Yatırım'da olan günler (8): 2017-12-25, 2018-12-25, 2019-12-25, 2020-12-25, 2021-04-02, 2023-12-25, 2024-12-25, 2025-12-25

## Makro seriler ve bilgi kümesi kuralı

d tarihli makro gözlem en erken d+1 günü BIST kapanışında kullanılır (VIX, Yahoo kur çubuğu ve CDS, BIST'in 18:00 kapanışından sonra oluşur).

| Seri | Gecikme (gün) | NaN gün | Ortalama bayatlık (takvim günü) | En büyük bayatlık |
|---|---:|---:|---:|---:|
| USDTRY | 1 | 0 | 1.41 | 5 |
| VIX | 1 | 0 | 1.45 | 4 |

## Hedef değişken (2015-01-01 sonrası)

Epizot: aralarında en fazla 20 işlem günü olan pozitif günlerin kümesi (kaba bağımsız kriz sayısı). Son 20 günün geleceği bilinmediği için etiketsizdir (NaN), 0 sayılmaz.

| Tanım | Sütun | Etiketli gün | Pozitif | Oran | Epizot |
|---|---|---:|---:|---:|---:|
| TL · 20 gün içindeki en düşük kapanış < −%10 (**ana hedef**) | `y` | 2971 | 299 | %10,1 | 28 |
| TL · 20. günün kapanışı < −%10 | `y_uc_tl` | 2971 | 114 | %3,8 | 20 |
| USD · 20 gün içindeki en düşük kapanış < −%10 | `y_dip_usd` | 2971 | 645 | %21,7 | 35 |
| USD · 20. günün kapanışı < −%10 | `y_uc_usd` | 2971 | 375 | %12,6 | 32 |

### Ana hedefin epizotları

| Başlangıç | Bitiş | Pozitif gün |
|---|---|---:|
| 2015-02-13 | 2015-02-26 | 9 |
| 2015-05-14 | 2015-05-21 | 5 |
| 2015-07-31 | 2015-08-11 | 2 |
| 2015-11-02 | 2015-11-23 | 11 |
| 2016-04-18 | 2016-04-29 | 9 |
| 2016-07-12 | 2016-07-15 | 4 |
| 2017-11-06 | 2017-11-06 | 1 |
| 2018-04-03 | 2018-04-20 | 9 |
| 2018-05-28 | 2018-05-30 | 3 |
| 2018-07-31 | 2018-08-09 | 4 |
| 2019-02-27 | 2019-05-06 | 29 |
| 2019-09-27 | 2019-09-30 | 2 |
| 2020-01-31 | 2020-03-13 | 31 |
| 2020-07-06 | 2020-07-28 | 15 |
| 2021-02-22 | 2021-03-19 | 13 |
| 2021-12-09 | 2021-12-20 | 8 |
| 2022-06-07 | 2022-06-07 | 1 |
| 2022-09-09 | 2022-09-12 | 2 |
| 2022-12-19 | 2023-04-25 | 45 |
| 2023-09-29 | 2023-10-12 | 9 |
| 2023-11-27 | 2023-12-04 | 3 |
| 2024-07-11 | 2024-08-01 | 14 |
| 2024-09-05 | 2024-09-30 | 11 |
| 2025-03-05 | 2025-03-18 | 10 |
| 2025-08-26 | 2025-09-25 | 4 |
| 2026-02-12 | 2026-02-18 | 5 |
| 2026-05-06 | 2026-05-14 | 6 |
| 2026-08-26 | 2026-10-15 | 34 |

## Vaka pencereleri

"İlk y=1": o günden itibaren 20 işlem günü içinde %10'dan fazla düşüş yaşanan ilk gün. Alarm öncülüğü 5. adımda bu tarihe göre ölçülecek.

| Vaka | Pencere | y=1 gün sayısı | İlk y=1 | En derin ileri dip (gün) |
|---|---|---:|---|---|
| 2018 kur krizi | 2018-07-01 → 2018-09-30 | 4 | 2018-07-31 | −%10,4 (2018-08-01) |
| COVID-19 | 2020-01-01 → 2020-04-15 | 31 | 2020-01-31 | −%28,2 (2020-02-19) |
| Aralık 2021 kur şoku | 2021-11-01 → 2022-01-15 | 8 | 2021-12-09 | −%20,8 (2021-12-16) |
| Eylül 2026 fon krizi | 2026-08-15 → 2026-10-31 | 34 | 2026-08-26 | −%17,6 (2026-09-09) |

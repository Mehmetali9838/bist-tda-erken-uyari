# 4. Adım: Derin Öğrenme

Oluşturulma (UTC): 2026-12-06T10:29:20+00:00. Toplam süre 4.3 dk.

## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)

* 3. adımla aynı walk-forward blokları, aynı 30 günlük boşluk, aynı test günleri.
* Diyagramlar: `nb_std` ailesi (z-skorlu beş sektörlü nokta bulutu), H0 ve H1. Ölçekler her blokta yalnız eğitim günlerinden (%99'luk değerler).
* D1: 2 kanallı 20×20 persistence image + iki katmanlı CNN. D2: PersLay (H0 ve H1 için 16 öğrenilebilir Gauss merkezi, 10×10 öğrenilebilir ağırlık ızgarası). D3a: son 60 günün klasik özellikleri üzerinde LSTM (16 gizli birim). D3: hibrit, PersLay kolu + LSTM kolu birleşip sigmoid.
* Parametre sayıları: D1 1.337, D2 905, D3a 1.873, D3 2.650.
* Eğitim: ağırlıklı ikili çapraz entropi (pos_weight = n_neg/n_poz), AdamW (öğrenme oranı 0.001, ağırlık çürümesi 0.001), yığın 64, dropout 0.3. Erken durdurma: eğitimin son %20'si (30 gün boşluklu), sabır 8, en fazla 60 epok; sonra tüm eğitim verisiyle bulunan epok sayısı kadar yeniden eğitim. 3 tohumun ortalaması.
* Önceden belirlenen karşılaştırmalar: D3 > D3a?, D3 > M1?, D2 > M1b?, D2 > D1?.

## Sonuçlar (havuzlanmış test tahminleri, 3. adım modelleriyle birlikte)

2214 test günü, 258 pozitif (taban oran 0,117), 21 epizot.

| Model | Açıklama | ROC-AUC (± DeLong SE) | PR-AUC | Brier |
|---|---|---:|---:|---:|
| M0 | Baz lojistik regresyon (klasik) | 0,550 (± 0,020) | 0,212 | 0,366 |
| M1 | Elastic Net (klasik + topolojik) | 0,577 (± 0,021) | 0,174 | 0,302 |
| M1a | Elastic Net (yalnız klasik) | 0,521 (± 0,020) | 0,194 | 0,320 |
| M1b | Elastic Net (yalnız topolojik) | 0,613 (± 0,020) | 0,177 | 0,295 |
| M2 | XGBoost (klasik + topolojik) | 0,500 (± 0,019) | 0,121 | 0,180 |
| D1 | Persistence image + CNN | 0,459 (± 0,019) | 0,105 | 0,255 |
| D2 | PersLay | 0,456 (± 0,021) | 0,127 | 0,245 |
| D3a | LSTM (yalnız klasik dizi) | 0,549 (± 0,018) | 0,122 | 0,268 |
| D3 | Hibrit: PersLay + LSTM | 0,445 (± 0,018) | 0,098 | 0,273 |

## Önceden belirlenen karşılaştırmalar

| Karşılaştırma | ΔAUC | DeLong p | Blok bootstrap %95 aralık | Bootstrap p |
|---|---:|---:|---|---:|
| D3 − D3a | -0,104 | < 0,001 | [-0,182; -0,033] | 0,004 |
| D3 − M1 | -0,132 | < 0,001 | [-0,247; -0,013] | 0,032 |
| D2 − M1b | -0,157 | < 0,001 | [-0,293; -0,026] | 0,019 |
| D2 − D1 | -0,004 | 0,903 | [-0,225; 0,211] | 0,943 |

![ROC ve PR](figures/04_roc_pr.png)

## Tanı: yıllara göre ROC-AUC (protokol sonrası, karar için kullanılmaz)

| Yıl | Pozitif | M1 | M1b | D1 | D2 | D3a | D3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 16 | 0,196 | 0,152 | 0,369 | 0,262 | 0,296 | 0,266 |
| 2019 | 31 | 0,909 | 0,911 | 0,288 | 0,410 | 0,541 | 0,445 |
| 2020 | 46 | 0,422 | 0,458 | 0,658 | 0,272 | 0,491 | 0,360 |
| 2021 | 21 | 0,486 | 0,473 | 0,503 | 0,591 | 0,666 | 0,578 |
| 2022 | 13 | 0,813 | 0,705 | 0,392 | 0,235 | 0,762 | 0,584 |
| 2023 | 47 | 0,699 | 0,678 | 0,349 | 0,370 | 0,506 | 0,389 |
| 2024 | 25 | 0,606 | 0,650 | 0,311 | 0,540 | 0,655 | 0,469 |
| 2025 | 14 | 0,762 | 0,498 | 0,423 | 0,499 | 0,632 | 0,599 |
| 2026 | 45 | 0,504 | 0,628 | 0,531 | 0,770 | 0,260 | 0,244 |

## Kriz olasılıkları zaman içinde

![Olasılıklar](figures/04_olasiliklar.png)

## Eğitim davranışı

| Model | Medyan en iyi epok | Erken durdurmada en fazla epoğa ulaşan koşu |
|---|---:|---:|
| D1 | 2 | %2 |
| D2 | 1 | %0 |
| D3a | 5 | %0 |
| D3 | 1 | %0 |

En iyi epok çok küçükse model doğrulama kaybını eğitimin başında en aza indiriyor, yani eğitim verisinden genellenebilir bir örüntü öğrenemiyor demektir.

## Son gün (2026-12-04) için model çıktıları

Kalibre değil (sınıf ağırlıklı kayıp); yatırım tavsiyesi değildir.

| Model | Olasılık | Test dönemindeki yüzdelik sırası |
|---|---:|---:|
| D1 | 0,501 | %22 |
| D2 | 0,481 | %44 |
| D3a | 0,402 | %25 |
| D3 | 0,413 | %15 |

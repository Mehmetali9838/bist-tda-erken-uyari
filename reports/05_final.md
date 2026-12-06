# 5. Adım: Kalibrasyon, Alarm Kuralı ve Vaka Analizleri

Oluşturulma (UTC): 2026-12-06T21:55:41+00:00.

## Protokol (sonuçlardan önce `ayarlar.py`'de sabitlendi ve commit'lendi)

* Hiçbir model yeniden eğitilmedi: 3. ve 4. adımın kaydedilmiş walk-forward test tahminleri kullanıldı.
* **Kalibrasyon:** Platt ölçeklemesi p = σ(a + b·logit s), b ≥ 0. k. bloğun (a, b)'si önceki blokların yalnız egitim_son(k)'ya kadarki test günlerinden (örneklem dışı skor + gerçekleşmiş etiket). Küme < 250 gün ya da < 20 pozitifse önsel düzeltme logit p = logit s + log(π/(1−π)), π = bloğun eğitim taban oranı.
* **Referans (iklim) tahmini:** her test günü için bloğun eğitim taban oranı. Brier beceri skoru BSS = 1 − Brier/Brier_iklim; BSS > 0 ise model "her gün taban oranı söyle"den iyidir.
* **Alarm kuralı:** a_t = 1{s_t > q_0,80(s_(t−250), …, s_(t−1))}; eşik modelin kendi geçmiş skorlarından, en az 60 gün. Alarm sıklığı ≈ %20.
* **Olay:** her kriz epizodunun ilk günü t0; E = XU100'ün P_t0'a göre ilk kez %10'dan fazla düştüğü gün. Uyarı penceresi W = E'den önceki 20 işlem günü. Öncülük = E − W'deki ilk alarm. Ana ölçüt kapsama (W günlerinde alarmın açık olduğu pay); rastlantı karşılaştırması alarm serisinin en az 60 günlük tüm dairesel kaydırmalarıyla, 9 model için Holm düzeltmesi.
* **AUC aralığı:** dairesel blok bootstrap (blok 60, 2000 tekrar), H0: AUC = 0,5, Holm düzeltmesi.

## Final tablo

2214 etiketli test günü (2018-01-02 – 2026-11-06), 258 pozitif (taban oran 0,117); 21 olay, alarmın tanımlı olduğu 21 olay üzerinde olay ölçütleri.

### Ayırt etme ve olasılık kalitesi

| Model | Açıklama | ROC-AUC [%95 blok bootstrap] | Holm p (AUC = 0,5) | PR-AUC | Brier ham → kalibre | BSS (kalibre) | ECE ham → kalibre |
|---|---|---|---:|---:|---|---:|---|
| M0 | Baz lojistik regresyon (klasik) | 0,550 [0,459; 0,660] | 1,000 | 0,212 | 0,366 → 0,109 | -0,046 | 0,455 → 0,061 |
| M1 | Elastic Net (klasik + topolojik) | 0,577 [0,453; 0,699] | 1,000 | 0,174 | 0,302 → 0,105 | -0,002 | 0,384 → 0,051 |
| M2 | XGBoost (klasik + topolojik) | 0,500 [0,394; 0,622] | 1,000 | 0,121 | 0,180 → 0,107 | -0,019 | 0,195 → 0,089 |
| D1 | Persistence image + CNN | 0,459 [0,329; 0,589] | 1,000 | 0,105 | 0,255 → 0,108 | -0,036 | 0,390 → 0,072 |
| D2 | PersLay | 0,456 [0,343; 0,597] | 1,000 | 0,127 | 0,245 → 0,106 | -0,010 | 0,362 → 0,079 |
| D3 | Hibrit: PersLay + LSTM | 0,445 [0,358; 0,535] | 1,000 | 0,098 | 0,273 → 0,105 | -0,004 | 0,384 → 0,072 |
| *Ablasyonlar* | | | | | | | |
| M1a | Elastic Net (yalnız klasik) | 0,521 [0,422; 0,642] | 1,000 | 0,194 | 0,320 → 0,105 | -0,007 | 0,423 → 0,066 |
| M1b | Elastic Net (yalnız topolojik) | 0,613 [0,467; 0,730] | 1,000 | 0,177 | 0,295 → 0,105 | -0,006 | 0,394 → 0,063 |
| D3a | LSTM (yalnız klasik dizi) | 0,549 [0,446; 0,657] | 1,000 | 0,122 | 0,268 → 0,106 | -0,010 | 0,380 → 0,068 |

İklim tahmininin Brier skoru: 0,105. PR-AUC'nin rastgele düzeyi taban orandır (0,117).

### Alarm kuralı: gün ve olay düzeyi

NSR = yanlış alarm oranı / yakalama oranı (Kaminsky ve Reinhart 1999): rastgele alarm için 1, küçük olması iyi. Kaldıraç = alarm günlerinde kriz oranı / taban oran. Kapsama: uyarı penceresinin alarmlı payı (olay ortalaması); parantez içinde aynı alarm serisinin kaydırılmış hâllerinin ortalaması.

| Model | Alarm oranı | TPR | FPR | NSR | Kaldıraç | Yakalanan olay | Medyan öncülük | Kapsama (rastlantı) | Holm p |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| M0 | %21 | %24 | %21 | 0,86 | 1,14 | 11/21 | 20 gün | %33 (%20) | 0,115 |
| M1 | %23 | %29 | %22 | 0,77 | 1,26 | 12/21 | 20 gün | %30 (%22) | 0,241 |
| M2 | %27 | %21 | %27 | 1,33 | 0,77 | 15/21 | 18 gün | %29 (%26) | 1,000 |
| D1 | %29 | %20 | %31 | 1,55 | 0,67 | 11/21 | 19 gün | %28 (%28) | 1,000 |
| D2 | %25 | %22 | %25 | 1,13 | 0,90 | 14/21 | 19 gün | %28 (%24) | 1,000 |
| D3 | %25 | %15 | %27 | 1,78 | 0,59 | 10/21 | 20 gün | %25 (%25) | 1,000 |
| *Ablasyonlar* | | | | | | | | | |
| M1a | %21 | %22 | %21 | 0,92 | 1,07 | 10/21 | 20 gün | %26 (%20) | 0,873 |
| M1b | %24 | %34 | %23 | 0,67 | 1,42 | 11/21 | 20 gün | %28 (%24) | 1,000 |
| D3a | %29 | %33 | %28 | 0,87 | 1,13 | 12/21 | 20 gün | %41 (%28) | 0,115 |

"Yakalanan olay" tek başına anlamlı değildir: alarmlar bağımsız olsaydı %20 alarm oranıyla 20 günlük pencerede en az bir alarm olasılığı ≈ %99 olurdu. Kalıcı (kümelenen) alarmlarda bu oran düşer; karşılaştırma bu yüzden kaydırma testiyle yapılır.

## Kalibrasyon

Sınıf ağırlıklı eğitim, ham skoru bir sıralama skoruna çevirir (etkin önsel 1/2): ham Brier yüksektir. Platt eğimi b ≈ 0 ise geçmiş örneklem dışı skorlar etiketle ilişkisizdi ve tahmin taban orana çekilir.

| Model | Platt blokları | Önsel blokları | Medyan eğim b | b = 0 olan Platt blokları |
|---|---:|---:|---:|---:|
| M0 | 15 | 3 | 0,15 | 3 |
| M1 | 15 | 3 | 0,06 | 1 |
| M2 | 15 | 3 | 0,00 | 8 |
| D1 | 15 | 3 | 8,65 | 0 |
| D2 | 15 | 3 | 0,00 | 15 |
| D3 | 15 | 3 | 0,00 | 15 |
| M1a | 15 | 3 | 0,17 | 3 |
| M1b | 15 | 3 | 0,03 | 5 |
| D3a | 15 | 3 | 0,24 | 3 |

![Güvenilirlik](figures/05_guvenilirlik.png)

## Vaka analizleri

Hücre: öncülük (W'deki ilk alarmdan E'ye işlem günü) ve parantez içinde kapsama.

| Vaka | t0 (ilk y=1) | E (−%10 gerçekleşti) | 60 gün dip | M0 | M1 | M2 | D1 | D2 | D3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 kur krizi | 2018-07-31 | 2018-08-16 | %-10,1 | 18 gün (%85) | kaçırdı (%0) | kaçırdı (%0) | 20 gün (%100) | 19 gün (%10) | 20 gün (%55) |
| COVID-19 | 2020-01-31 | 2020-02-28 | %-29,3 | 20 gün (%35) | 18 gün (%5) | 20 gün (%5) | kaçırdı (%0) | kaçırdı (%0) | kaçırdı (%0) |
| Aralık 2021 kur şoku | 2021-12-09 | 2021-12-22 | %-11,2 | 20 gün (%100) | kaçırdı (%0) | 20 gün (%50) | kaçırdı (%0) | kaçırdı (%0) | kaçırdı (%0) |
| Eylül 2026 fon krizi | 2026-08-26 | 2026-09-16 | %-26,4 | kaçırdı (%0) | 17 gün (%5) | kaçırdı (%0) | kaçırdı (%0) | 20 gün (%100) | kaçırdı (%0) |

![Vakalar](figures/05_vakalar.png)

## Olay listesi

| t0 | E | 60 gün dip | Alarm tanımlı | M0 | M1 | M2 | D1 | D2 | D3 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 2018-04-03 | 2018-05-03 | %-18,8 | evet | — | — | — | — | — | — |
| 2018-05-28 | 2018-06-12 | %-18,2 | evet | — | — | — | — | — | — |
| 2018-07-31 | 2018-08-16 | %-10,1 | evet | 18 | — | — | 20 | 19 | 20 |
| 2019-02-27 | 2019-03-27 | %-19,7 | evet | — | 19 | 8 | 20 | — | — |
| 2019-09-27 | 2019-10-14 | %-10,6 | evet | 11 | — | 18 | 19 | 20 | 20 |
| 2020-01-31 | 2020-02-28 | %-29,3 | evet | 20 | 18 | 20 | — | — | — |
| 2020-07-06 | 2020-08-06 | %-12,7 | evet | 20 | 20 | 20 | — | 5 | 5 |
| 2021-02-22 | 2021-03-22 | %-14,2 | evet | — | — | 2 | — | 15 | 19 |
| 2021-12-09 | 2021-12-22 | %-11,2 | evet | 20 | — | 20 | — | — | — |
| 2022-06-07 | 2022-07-05 | %-10,5 | evet | 20 | 20 | 20 | 14 | 15 | 20 |
| 2022-09-09 | 2022-09-29 | %-10,6 | evet | 12 | 13 | 17 | — | — | — |
| 2022-12-19 | 2023-01-11 | %-16,4 | evet | 20 | 20 | 2 | 19 | 2 | 2 |
| 2023-09-29 | 2023-10-25 | %-10,9 | evet | — | — | — | 10 | 20 | 20 |
| 2023-11-27 | 2023-12-25 | %-10,4 | evet | — | — | 19 | 20 | 20 | 20 |
| 2024-07-11 | 2024-08-05 | %-19,3 | evet | — | 20 | 19 | 12 | 10 | 20 |
| 2024-09-05 | 2024-10-03 | %-13,3 | evet | — | 20 | 18 | — | 20 | — |
| 2025-03-05 | 2025-03-21 | %-11,6 | evet | 20 | 20 | 16 | 20 | 19 | — |
| 2025-08-26 | 2025-09-12 | %-11,5 | evet | 7 | 2 | 9 | 2 | 18 | 20 |
| 2026-02-12 | 2026-03-09 | %-11,0 | evet | 20 | 20 | 20 | 20 | 20 | — |
| 2026-05-06 | 2026-05-21 | %-11,8 | evet | — | — | — | — | — | — |
| 2026-08-26 | 2026-09-16 | %-26,4 | evet | — | 17 | — | — | 20 | — |

Hücre: öncülük (gün); — : uyarı penceresinde alarm yok.

## Tanı: yıllara göre ROC-AUC (protokol sonrası, karar için kullanılmaz)

| Yıl | Pozitif | M0 | M1 | M2 | D1 | D2 | D3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018 | 16 | 0,336 | 0,196 | 0,352 | 0,369 | 0,262 | 0,266 |
| 2019 | 31 | 0,414 | 0,909 | 0,342 | 0,288 | 0,410 | 0,445 |
| 2020 | 46 | 0,619 | 0,422 | 0,458 | 0,658 | 0,272 | 0,360 |
| 2021 | 21 | 0,750 | 0,486 | 0,709 | 0,503 | 0,591 | 0,578 |
| 2022 | 13 | 0,840 | 0,813 | 0,559 | 0,392 | 0,235 | 0,584 |
| 2023 | 47 | 0,511 | 0,699 | 0,506 | 0,349 | 0,370 | 0,389 |
| 2024 | 25 | 0,475 | 0,606 | 0,576 | 0,311 | 0,540 | 0,469 |
| 2025 | 14 | 0,866 | 0,762 | 0,845 | 0,423 | 0,499 | 0,599 |
| 2026 | 45 | 0,462 | 0,504 | 0,362 | 0,531 | 0,770 | 0,244 |

## Son gün (2026-12-04)

Yatırım tavsiyesi değildir.

| Model | Kalibre olasılık | Alarm | Skorun son 250 gündeki yüzdelik sırası |
|---|---:|---|---:|
| M0 | 0,095 | kapalı | %1 |
| M1 | 0,093 | kapalı | %11 |
| M2 | 0,102 | kapalı | %8 |
| D1 | 0,106 | kapalı | %43 |
| D2 | 0,106 | kapalı | %28 |
| D3 | 0,106 | kapalı | %8 |

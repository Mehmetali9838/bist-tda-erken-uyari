# 2. Adım: Topolojik Özellikler

Oluşturulma (UTC): 2026-12-06T09:57:16+00:00. 3419 gün için hesaplandı (2013-04-15 → 2026-12-04); tablolar 2015-01-01 sonrasını (2991 gün) özetler.

## Parametreler

* Pencere: t dahil son 50 işlem günü (yalnızca t'de bilinen getiriler).
* (a) Nokta bulutu: XBANK, XHOLD, XUSIN, XUHIZ, XUTEK → R^5'te 50 nokta. Ham ve pencere içi z-skorlu iki sürüm.
* (b) Korelasyon ağı: 19 sektör, D = sqrt(2(1−ρ)).
* (c) Takens: USD/TRY getirisi (1 gün gecikmeli), m = 3, τ = 1 → R^3'te 48 nokta.
* (d) Topolojik hız: W2, L∞ zemin metriği, t ile t−1 diyagramları.
* (e) Forman–Ricci eşiği θ = 0,564 (2013–2014 kayan pencere korelasyonlarının medyanı; analiz örnekleminden önce sabitlendi).
* Diyagram tablosu: 689,076 çubuk (`data/processed/diyagramlar.parquet`), 4. adımdaki persistence image ve PersLay için.

## Zaman serileri

![Zaman serileri](figures/02_zaman_serileri.png)

## Özellik sözlüğü ve oynaklıkla ilişki

ρ_s(σ): özelliğin, aynı 50 günlük penceredeki XU100 gerçekleşen oynaklığıyla Spearman korelasyonu. |ρ_s| 1'e yakınsa özellik büyük ölçüde oynaklığın başka bir ölçüsüdür; 3. adımda asıl soru, oynaklığın ÜSTÜNE bilgi katıp katmadığıdır.

| Özellik | Açıklama | Medyan | %5 | %95 | ρ_s(σ) |
|---|---|---:|---:|---:|---:|
| `nb_ham_h0_toplam` | Nokta bulutu, ham getiriler, H0: toplam kalıcılık Σℓ (= ∫β) | 0,768 | 0,511 | 1,12 | 0,81 |
| `nb_ham_h0_maks` | Nokta bulutu, ham getiriler, H0: en uzun ömür | 0,0478 | 0,0262 | 0,0994 | 0,67 |
| `nb_ham_h0_L1` | Nokta bulutu, ham getiriler, H0: landscape L1 normu | 0,00381 | 0,00165 | 0,00948 | 0,83 |
| `nb_ham_h0_L2` | Nokta bulutu, ham getiriler, H0: landscape L2 normu | 0,00592 | 0,00302 | 0,0139 | 0,81 |
| `nb_ham_h0_entropi` | Nokta bulutu, ham getiriler, H0: kalıcı entropi | 3,79 | 3,65 | 3,84 | -0,41 |
| `nb_ham_h1_toplam` | Nokta bulutu, ham getiriler, H1: toplam kalıcılık Σℓ (= ∫β) | 0,0207 | 0,0102 | 0,0382 | 0,27 |
| `nb_ham_h1_maks` | Nokta bulutu, ham getiriler, H1: en uzun ömür | 0,00451 | 0,00236 | 0,00876 | 0,43 |
| `nb_ham_h1_L1` | Nokta bulutu, ham getiriler, H1: landscape L1 normu | 1,39e-05 | 4,38e-06 | 4,57e-05 | 0,41 |
| `nb_ham_h1_L2` | Nokta bulutu, ham getiriler, H1: landscape L2 normu | 0,000125 | 5,28e-05 | 0,000324 | 0,44 |
| `nb_ham_h1_entropi` | Nokta bulutu, ham getiriler, H1: kalıcı entropi | 2,2 | 1,67 | 2,61 | -0,32 |
| `nb_ham_h1_sayi` | Nokta bulutu, ham getiriler, H1: çubuk sayısı | 12 | 8 | 18 | -0,35 |
| `nb_ham_h1_betti_maks` | Nokta bulutu, ham getiriler, H1: Betti eğrisinin tepesi | 4 | 2 | 7 | -0,21 |
| `nb_std_h0_toplam` | Nokta bulutu, pencere içi z-skoru, H0: toplam kalıcılık Σℓ (= ∫β) | 47,2 | 38,3 | 56,3 | -0,64 |
| `nb_std_h0_maks` | Nokta bulutu, pencere içi z-skoru, H0: en uzun ömür | 2,84 | 1,94 | 5,33 | 0,14 |
| `nb_std_h0_L1` | Nokta bulutu, pencere içi z-skoru, H0: landscape L1 normu | 14,6 | 10,1 | 19,9 | -0,39 |
| `nb_std_h0_L2` | Nokta bulutu, pencere içi z-skoru, H0: landscape L2 normu | 2,8 | 1,97 | 4,11 | -0,13 |
| `nb_std_h0_entropi` | Nokta bulutu, pencere içi z-skoru, H0: kalıcı entropi | 3,79 | 3,66 | 3,84 | -0,43 |
| `nb_std_h1_toplam` | Nokta bulutu, pencere içi z-skoru, H1: toplam kalıcılık Σℓ (= ∫β) | 1,33 | 0,62 | 2,4 | -0,42 |
| `nb_std_h1_maks` | Nokta bulutu, pencere içi z-skoru, H1: en uzun ömür | 0,278 | 0,148 | 0,501 | -0,24 |
| `nb_std_h1_L1` | Nokta bulutu, pencere içi z-skoru, H1: landscape L1 normu | 0,057 | 0,0174 | 0,146 | -0,38 |
| `nb_std_h1_L2` | Nokta bulutu, pencere içi z-skoru, H1: landscape L2 normu | 0,0634 | 0,0262 | 0,128 | -0,33 |
| `nb_std_h1_entropi` | Nokta bulutu, pencere içi z-skoru, H1: kalıcı entropi | 2,25 | 1,67 | 2,63 | -0,35 |
| `nb_std_h1_sayi` | Nokta bulutu, pencere içi z-skoru, H1: çubuk sayısı | 13 | 8 | 18 | -0,31 |
| `nb_std_h1_betti_maks` | Nokta bulutu, pencere içi z-skoru, H1: Betti eğrisinin tepesi | 5 | 2 | 8 | -0,21 |
| `ag_h0_toplam` | Korelasyon ağı, H0: toplam kalıcılık Σℓ (= ∫β) | 14,2 | 9,99 | 17,2 | -0,77 |
| `ag_h0_maks` | Korelasyon ağı, H0: en uzun ömür | 1,07 | 0,821 | 1,24 | -0,55 |
| `ag_h0_L1` | Korelasyon ağı, H0: landscape L1 normu | 2,88 | 1,47 | 4,21 | -0,77 |
| `ag_h0_L2` | Korelasyon ağı, H0: landscape L2 normu | 0,896 | 0,549 | 1,18 | -0,77 |
| `ag_h0_entropi` | Korelasyon ağı, H0: kalıcı entropi | 2,88 | 2,86 | 2,88 | -0,5 |
| `ag_h1_toplam` | Korelasyon ağı, H1: toplam kalıcılık Σℓ (= ∫β) | 0,0426 | 0 | 0,173 | -0,18 |
| `ag_h1_maks` | Korelasyon ağı, H1: en uzun ömür | 0,028 | 0 | 0,0778 | -0,17 |
| `ag_h1_L1` | Korelasyon ağı, H1: landscape L1 normu | 0,000263 | 0 | 0,00235 | -0,18 |
| `ag_h1_L2` | Korelasyon ağı, H1: landscape L2 normu | 0,00149 | 0 | 0,00741 | -0,17 |
| `ag_h1_entropi` | Korelasyon ağı, H1: kalıcı entropi | 0,621 | 0 | 1,51 | -0,14 |
| `ag_h1_sayi` | Korelasyon ağı, H1: çubuk sayısı | 2 | 0 | 6 | -0,15 |
| `ag_h1_betti_maks` | Korelasyon ağı, H1: Betti eğrisinin tepesi | 1 | 0 | 3 | -0,11 |
| `tk_h0_toplam` | USD/TRY Takens gömmesi, H0: toplam kalıcılık Σℓ (= ∫β) | 0,229 | 0,0283 | 0,62 | -0,086 |
| `tk_h0_maks` | USD/TRY Takens gömmesi, H0: en uzun ömür | 0,0134 | 0,00209 | 0,0759 | 0,072 |
| `tk_h0_L1` | USD/TRY Takens gömmesi, H0: landscape L1 normu | 0,000417 | 6,11e-06 | 0,00534 | 0,026 |
| `tk_h0_L2` | USD/TRY Takens gömmesi, H0: landscape L2 normu | 0,0011 | 4,9e-05 | 0,0104 | 0,059 |
| `tk_h0_entropi` | USD/TRY Takens gömmesi, H0: kalıcı entropi | 3,66 | 3,14 | 3,77 | -0,47 |
| `tk_h1_toplam` | USD/TRY Takens gömmesi, H1: toplam kalıcılık Σℓ (= ∫β) | 0,00737 | 0,000594 | 0,0207 | -0,32 |
| `tk_h1_maks` | USD/TRY Takens gömmesi, H1: en uzun ömür | 0,00191 | 0,000174 | 0,00572 | -0,26 |
| `tk_h1_L1` | USD/TRY Takens gömmesi, H1: landscape L1 normu | 2,3e-06 | 1,73e-08 | 1,6e-05 | -0,28 |
| `tk_h1_L2` | USD/TRY Takens gömmesi, H1: landscape L2 normu | 3,34e-05 | 8,59e-07 | 0,000148 | -0,27 |
| `tk_h1_entropi` | USD/TRY Takens gömmesi, H1: kalıcı entropi | 2 | 1,2 | 2,45 | -0,37 |
| `tk_h1_sayi` | USD/TRY Takens gömmesi, H1: çubuk sayısı | 10 | 5 | 16 | -0,39 |
| `tk_h1_betti_maks` | USD/TRY Takens gömmesi, H1: Betti eğrisinin tepesi | 4 | 2 | 7 | -0,37 |
| `ag_ort_kor` | Ortalama ikili korelasyon (topolojik olmayan karşılaştırma) | 0,488 | 0,309 | 0,702 | 0,73 |
| `forman_ort` | Ortalama Forman–Ricci kenar eğriliği (eşik ağı) | -15,4 | -27,9 | -3,43 | -0,74 |
| `forman_yogunluk` | Eşik ağının kenar yoğunluğu | 0,374 | 0,0643 | 0,842 | 0,75 |
| `hiz_nb_ham_h0` | Topolojik hız: Nokta bulutu, ham getiriler, H0; bir önceki güne W2 uzaklığı | 0,00289 | 0,000902 | 0,0138 | 0,22 |
| `hiz_nb_ham_h1` | Topolojik hız: Nokta bulutu, ham getiriler, H1; bir önceki güne W2 uzaklığı | 0,00115 | 0 | 0,00336 | 0,15 |
| `hiz_nb_std_h0` | Topolojik hız: Nokta bulutu, pencere içi z-skoru, H0; bir önceki güne W2 uzaklığı | 0,181 | 0,0698 | 0,765 | -0,17 |
| `hiz_nb_std_h1` | Topolojik hız: Nokta bulutu, pencere içi z-skoru, H1; bir önceki güne W2 uzaklığı | 0,102 | 0,0268 | 0,229 | -0,27 |
| `hiz_ag_h0` | Topolojik hız: Korelasyon ağı, H0; bir önceki güne W2 uzaklığı | 0,0573 | 0,0275 | 0,149 | -0,25 |
| `hiz_ag_h1` | Topolojik hız: Korelasyon ağı, H1; bir önceki güne W2 uzaklığı | 0,0139 | 0 | 0,0421 | -0,24 |
| `hiz_tk_h0` | Topolojik hız: USD/TRY Takens gömmesi, H0; bir önceki güne W2 uzaklığı | 0,00113 | 0,000114 | 0,00921 | -0,082 |
| `hiz_tk_h1` | Topolojik hız: USD/TRY Takens gömmesi, H1; bir önceki güne W2 uzaklığı | 0,000257 | 0 | 0,00183 | -0,25 |

Aile bazında |ρ_s(σ)| medyanı: Nokta bulutu, ham getiriler 0,41, Nokta bulutu, pencere içi z-skoru 0,32, Korelasyon ağı 0,24, USD/TRY Takens gömmesi 0,26.

## Artıklık: en yüksek korelasyonlu özellik çiftleri

|ρ_s| > 0,95 olan çift sayısı: 36. 3. adımda Elastic Net bu artıklığı kendisi yönetir; yorumlanabilirlik için her aileden temsilci seçmek gerekebilir.

| Özellik 1 | Özellik 2 | \|ρ_s\| |
|---|---|---:|
| `ag_h0_toplam` | `ag_h0_L1` | 0,999 |
| `ag_h0_L1` | `ag_h0_L2` | 0,999 |
| `ag_h1_L1` | `ag_h1_L2` | 0,997 |
| `ag_h0_toplam` | `ag_h0_L2` | 0,997 |
| `forman_ort` | `forman_yogunluk` | 0,997 |
| `tk_h1_L1` | `tk_h1_L2` | 0,996 |
| `ag_h1_maks` | `ag_h1_L2` | 0,994 |
| `tk_h0_L1` | `tk_h0_L2` | 0,993 |
| `tk_h1_maks` | `tk_h1_L2` | 0,989 |
| `ag_h0_L2` | `ag_ort_kor` | 0,989 |
| `ag_h0_L1` | `ag_ort_kor` | 0,988 |
| `ag_h0_toplam` | `ag_ort_kor` | 0,986 |

## Eksik değerler

Tüm özelliklerde tanım gereği yalnızca ilk gün topolojik hız eksiktir (önceki diyagram yok).

## Mapper: rejim görselleştirmesi (tahmine girmez)

Girdi: 2991 gün × 9 özellik (`nb_ham_h0_L1`, `nb_ham_h1_L1`, `nb_std_h1_L1`, `nb_std_h1_entropi`, `ag_h0_toplam`, `ag_h1_toplam`, `tk_h1_L1`, `hiz_nb_ham_h1`, `forman_ort`); her sütun sıra tabanlı normal nicelere çevrildi. Mercek: ilk temel bileşen (varyansın %36'si). Örtü: 15 aralık, %60 örtüşme. Kümeleme: tek bağlantılı, ε = 1,27 (5. en yakın komşu uzaklığının 70. yüzdeliği).

Sonuç: 117 düğüm, 101 kenar, 18 bağlı bileşen (ana bileşen 78 düğüm; küçükler alt şeritte), 16 dallanma noktası (derece ≥ 3); günlerin %95'i en az bir düğümde.

![Mapper](figures/02_mapper.png)

Mapper ayarları yalnızca okunaklılık için seçildi (`ozellik_raporu.MAPPER_*`); grafik hiçbir model kararına girdi olmuyor.

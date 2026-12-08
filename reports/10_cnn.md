# 10. adım: grafik görüntüsünden derin öğrenme (CNN) BIST'te getiri sıralar mı?

Protokol `src/bist_tda/ayarlar.py` (10. adım) içinde sonuçlardan önce kilitlendi; tek çalıştırma (1.7 saat).

## Kurulum

* 77 BIST payı, hassas OHLC ve toplam getiri endeksi (ham İş Yatırım alanlarından).
* Görüntü: son 20 işlem günü, 64 × 60 siyah-beyaz (ağırlıklı ortalama fiyat / yüksek–düşük / kapanış, 20 günlük ortalama, hacim). Jiang, Kelly ve Xiu (2023) tarzı.
* Hedef: önümüzdeki 5 günün getirisi o günün kesitsel medyanını aşar mı (piyasa etkisi arındırılmış).
* Örnek: eğitim 102.542, doğrulama 32.715, test 213.432 görüntü (test 2015-02-01 sonrası).
* CNN: 3 evrişim bloğu (16/32/64), 3 tohumlu topluluk; en iyi turlar: 3, 4, 3.
* Ölçüt: günlük kesitsel Spearman korelasyonu (IC) skor ile gerçekleşen 5 günlük getiri arasında.

## Ana sonuç (Holm, 3 hipotez)

| Hipotez | Ortalama fark | %95 aralık | p | p (Holm) |
|---|---:|---|---:|---:|
| H1: IC(CNN) ≠ 0 | +0.0188 | [+0.0105, +0.0265] | 0.000 | 0.000 |
| H2: IC(CNN) − IC(L1) ≠ 0 | −0.0087 | [−0.0204, +0.0030] | 0.142 | 0.142 |
| H3: IC(L2) − IC(L1) ≠ 0 | −0.0041 | [−0.0065, −0.0020] | 0.000 | 0.000 |

## Modeller (test dönemi)

| Model | Ortalama IC | IC > 0 gün oranı | AUC | İsabet | Üst − alt dilim (bp/5 gün) | %95 aralık | IC 2015–2020 | IC 2021–son |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| CNN (grafik görüntüsü) | +0.0188 | 0.557 | 0.5092 | 0.5054 | +10.9 | [−7.5, +27.8] | +0.0201 | +0.0174 |
| L1 lojistik (fiyat özellikleri) | +0.0275 | 0.564 | 0.5094 | 0.5095 | −8.8 | [−38.9, +17.7] | +0.0426 | +0.0123 |
| L2 = L1 + 10 formasyon | +0.0233 | 0.539 | 0.5082 | 0.5079 | −14.3 | [−45.3, +12.6] | +0.0345 | +0.0121 |

Dilim farkı: her gün en yüksek skorlu %10 ile en düşük %10'un ortalama 5 günlük getiri farkı; işlem maliyeti, açığa satış kısıtı ve fiyat etkisi yok, sepetler örtüşür. Gerçekleştirilebilir getiri değildir.

## Ne öğrendi?

![Ortalama görüntüler](figures/10_cnn_ortalama.png)

### L2 katsayıları (standartlaştırılmış, eğitim dönemi)

| Özellik | Katsayı |
|---|---:|
| r1 | −0.018 |
| r5 | −0.062 |
| r20 | +0.024 |
| sigma20 | −0.009 |
| hacim_orani | +0.013 |
| ma_sapma | −0.099 |
| aralik_yeri | +0.086 |
| HS | −0.002 |
| IHS | +0.015 |
| BTOP | +0.000 |
| BBOT | +0.009 |
| TTOP | −0.003 |
| TBOT | +0.003 |
| RTOP | −0.012 |
| RBOT | −0.012 |
| DTOP | −0.017 |
| DBOT | −0.004 |

### Eğitim eğrileri

| Tohum | Tur | Eğitim kaybı | Doğrulama kaybı | Süre (sn) |
|---:|---:|---:|---:|---:|
| 20261206 | 1 | 0.83200 | 0.71252 | 338 |
| 20261206 | 2 | 0.75818 | 0.70984 | 321 |
| 20261206 | 3 | 0.73082 | 0.69545 | 322 |
| 20261206 | 4 | 0.71718 | 0.69710 | 314 |
| 20261206 | 5 | 0.70947 | 0.69600 | 303 |
| 20261207 | 1 | 0.83931 | 0.70757 | 320 |
| 20261207 | 2 | 0.76267 | 0.70390 | 320 |
| 20261207 | 3 | 0.73612 | 0.70588 | 342 |
| 20261207 | 4 | 0.71757 | 0.69903 | 321 |
| 20261207 | 5 | 0.71092 | 0.70858 | 318 |
| 20261207 | 6 | 0.70400 | 0.69990 | 320 |
| 20261208 | 1 | 0.83943 | 0.71428 | 317 |
| 20261208 | 2 | 0.76245 | 0.69923 | 325 |
| 20261208 | 3 | 0.73186 | 0.69636 | 319 |
| 20261208 | 4 | 0.71764 | 0.70218 | 319 |
| 20261208 | 5 | 0.70845 | 0.71437 | 318 |

Rastgele tahminin kaybı log 2 = 0,69315.
## Yorum (sonuçlar görüldükten sonra yazıldı)

* **CNN bir şey öğrendi ama yeni bir şey değil.** IC +0,019 sıfırdan anlamlı biçimde farklı (H1) ve iki alt dönemde de pozitif. Ancak basit 7 özellikli lojistik modelden (L1) daha iyi değil (H2, p = 0,14; nokta tahmini CNN aleyhine).
* **Öğrendiği desen kısa vadeli tersine dönüş.** Ortalama görüntülerde "yükseliş beklenen" grafikler dönemin ortasında yüksek seyredip son günlerde düşmüş ve hacmi azalmış paylar; "düşüş beklenen"ler tersi. L2 katsayıları da aynı yönde (r5 ve 20 günlük ortalamadan sapma negatif).
* **Formasyonlar tahmin gücü katmıyor.** 10 formasyon göstergesini eklemek test IC'sini küçük ama anlamlı biçimde düşürdü (H3). 9. adımdaki 1 günlük IHS/TBOT etkisi 5 günlük kesitsel sıralamaya taşınmıyor.
* **Ekonomik büyüklük yok.** AUC ≈ 0,51; üst − alt dilim farkı (maliyetsiz) CNN için +10,9 bp / 5 gün ve aralığı sıfırı içeriyor; L1 ve L2'de ise uç dilimler ters yönde. Doğrulama kaybı hiçbir tohumda log 2'nin altına inmedi.
* Sınırlar: 77 paylık güncel liste (hayatta kalma yanlılığı), yalnız CPU'da küçük ağ ve 3 tohum, tek ufuk (5 gün). Jiang, Kelly ve Xiu ABD'de binlerce payla çok daha güçlü sonuç buldu; BIST'te bu ölçekte o sonuç tekrarlanmadı.

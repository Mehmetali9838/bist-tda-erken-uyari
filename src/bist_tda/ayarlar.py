"""Proje ayarları: tüm sabitlerin tek doğruluk kaynağı.

Bir eşiği ya da tarihi değiştirmek istediğimizde yalnızca bu dosyaya dokunuruz; diğer modüller
değerleri buradan okur. Böylece "hangi deney hangi ayarla koştu?" sorusu tek yerden cevaplanır.
"""

from __future__ import annotations

from pathlib import Path

# --- Klasörler -------------------------------------------------------------------------------
KOK = Path(__file__).resolve().parents[2]
VERI = KOK / "data"
HAM = VERI / "raw"            # kaynaktan geldiği gibi saklanan anlık görüntüler (snapshot)
ISLENMIS = VERI / "processed"  # temizlenmiş, hizalanmış tablolar (parquet)
RAPOR = KOK / "reports"

# --- Zaman aralığı ---------------------------------------------------------------------------
# Ham veriyi 2013'ten çekiyoruz: 2015'teki ilk gözlem için bile 50-250 günlük kayan pencerelerin
# (volatilite, persistent homology) dolu olması gerekir. Modelleme örneklemi 2015'te başlar.
HAM_BASLANGIC = "2013-01-01"
ANALIZ_BASLANGIC = "2015-01-01"

BIST_TZ = "Europe/Istanbul"
# BIST pay piyasası 18:00'de kapanır, kapanış seansıyla son fiyat ~18:10'da kesinleşir.
# Bu saatten önce çekilen "bugün" satırı seans içi değerdir ve atılır.
BIST_KAPANIS_KESIN = "18:30"

# --- Hedef değişken --------------------------------------------------------------------------
UFUK = 20      # işlem günü
ESIK = -0.10   # basit getiri; "%10'dan FAZLA düşüş" → getiri < -0.10 (eşitlik dahil değil)

# --- BIST endeksleri (kaynak: İş Yatırım grafik verisi) ------------------------------------------
ANA_ENDEKSLER = {
    "XU100": "BIST 100",
    "XU030": "BIST 30",
}
# Dört ana grup. Dikkat: ana gruplar alt sektörleri İÇERİR (ör. XUMAL ⊃ XBANK, XHOLD).
# Aynı nokta bulutuna hem ana grubu hem alt sektörünü koymak korelasyonu yapay şişirir;
# hangi kümeyi kullanacağımıza 2. adımda (persistent homology) karar vereceğiz.
ANA_GRUPLAR = {
    "XUMAL": "Mali",
    "XUSIN": "Sınai",
    "XUHIZ": "Hizmetler",
    "XUTEK": "Teknoloji",
}
SEKTORLER = {
    "XBANK": "Banka",
    "XHOLD": "Holding ve Yatırım",
    "XSGRT": "Sigorta",
    "XFINK": "Finansal Kiralama Faktoring",
    "XGMYO": "Gayrimenkul Yatırım Ortaklığı",
    "XGIDA": "Gıda İçecek",
    "XKMYA": "Kimya Petrol Plastik",
    "XMANA": "Metal Ana",
    "XMESY": "Metal Eşya Makina",
    "XTAST": "Taş Toprak",
    "XTEKS": "Tekstil Deri",
    "XKAGT": "Orman Kağıt Basım",
    "XELKT": "Elektrik",
    "XILTM": "İletişim",
    "XINSA": "İnşaat",
    "XTRZM": "Turizm",
    "XTCRT": "Ticaret",
    "XULAS": "Ulaştırma",
}
BIST_ENDEKSLERI = {**ANA_ENDEKSLER, **ANA_GRUPLAR, **SEKTORLER}
HEDEF_ENDEKS = "XU100"

# --- Makro seriler ---------------------------------------------------------------------------
USDTRY_YAHOO = "USDTRY=X"
CDS_DOSYASI = HAM / "manual" / "turkiye_cds_5y.csv"   # Investing.com'dan elle indirilir (isteğe bağlı)

# Makro bir gözlemin BIST takviminde en fazla kaç takvim günü "bayat" kullanılabileceği.
# Hafta sonu + ABD tatili = 4 gün olağan; daha uzun boşluk veri eksikliğidir → NaN.
MAKRO_AZAMI_BAYATLIK_GUN = 7

# --- Veri kalitesi eşikleri -------------------------------------------------------------------
# Bir endeksin günlük log getirisi |r| > 0.40 olamaz (BIST'te devre kesiciler var); böyle bir sıçrama
# ölçek/birim hatasıdır (ör. İş Yatırım verisinde 2010'un ikinci yarısındaki 100 kat hata).
# Bu durumda veri SESSİZCE DÜZELTİLMEZ; işlem hatayla durur.
OLCEK_HATASI_ESIGI = 0.40
# Rapora "olağandışı hareket" olarak yazılan eşik (hata değil, gözle kontrol için).
BUYUK_HAREKET_ESIGI = 0.15

# --- 2. adım: topolojik özellikler --------------------------------------------------------------
PENCERE = 50  # işlem günü; Gidea ve Katz (2018) ile aynı

# (a) Çok varlıklı nokta bulutu: proje tanımındaki beş sektör. Birbirini İÇERMEZLER: banka ve
# holding XUMAL'ın iki ayrı alt sektörü, diğer üçü ayrı ana gruplar. Her gün R^5'te bir nokta.
NOKTA_BULUTU_ENDEKSLERI = ["XBANK", "XHOLD", "XUSIN", "XUHIZ", "XUTEK"]

# (b) Korelasyon ağı: yaprak sektörler (bir hisse yalnızca birinde) + teknoloji ana grubu.
# Ağın düğümleri bunlar; 5 düğümlü bir ağda H1 neredeyse hiç oluşmayacağı için daha geniş küme.
AG_ENDEKSLERI = [*SEKTORLER, "XUTEK"]

# (c) USD/TRY için Takens gömmesi: getiriler beyaz gürültüye yakın, belirgin bir zaman ölçeği
# yok → gecikme τ=1; döngü (H1) oluşabilmesi için en küçük anlamlı boyut m=3. Önceden sabitlendi,
# veriye bakılarak ayarlanmadı.
TAKENS_BOYUT = 3
TAKENS_GECIKME = 1

# (d) Topolojik hız: ardışık günlerin diyagramları arasındaki p-Wasserstein uzaklığı.
WASSERSTEIN_P = 2

# --- 3. adım: klasik modeller ve walk-forward protokolü ---------------------------------------------
# Bu bloktaki her şey sonuçlar görülmeden ÖNCE sabitlendi; sonuçlara bakıp değiştirilmez.
TEST_BASLANGIC = "2018-01-01"   # ilk eğitim 2015–2017 (7 kriz epizodu); test 2018 → bugün
YENIDEN_EGITIM = 126            # işlem günü (~6 ay): her test bloğundan önce yeniden eğitim
EMBARGO = 10                    # arındırmaya (UFUK=20) EK güvenlik payı → eğitim ile test arası 30 gün
IC_KAT = 3                      # ayar seçimi için eğitim içi ileriye doğru kat sayısı
EN_C = [0.01, 0.03, 0.1, 0.3]   # Elastic Net ters düzenlileştirme gücü
EN_L1 = [0.2, 0.5, 0.8]         # L1 payı (0 = Ridge, 1 = Lasso)
XGB_IZGARA = {"max_depth": [2, 3], "min_child_weight": [5, 20]}
XGB_SABIT = {"n_estimators": 300, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8}
SECIM_OLCUTU = "ROC-AUC"        # iç doğrulamada ayar seçimi
BLOK_UZUNLUGU = 60              # blok bootstrap blok boyu (≈ 3 × ufuk; örtüşen etiketler bağımlı)
BOOTSTRAP_TEKRAR = 2000
TOHUM = 20261206
# Önceden belirlenen karşılaştırmalar (A, B): "A, B'den daha iyi mi?"
KARSILASTIRMALAR = [("M1", "M0"), ("M1", "M1a"), ("M2", "M1"), ("M1a", "M0")]

# --- 4. adım: derin öğrenme protokolü ---------------------------------------------------------------
# 3. adımla AYNI walk-forward blokları ve boşluk. Mimariler küçük ve sabit; ayar ızgarası yok.
# Sonuçlar görülmeden önce sabitlendi ve commit'lendi.
DL_DIYAGRAM_AILESI = "nb_std"   # z-skorlu nokta bulutu: ölçekten bağımsız, koordinat aralığı zamanla
                                # kararlı; oynaklık bilgisi hibrit modelde dizi kolundan gelir
DL_DIZI_UZUNLUGU = 60           # dizi kolu: t dahil son 60 günün klasik özellikleri
PI_COZUNURLUK = 20              # persistence image 20×20 (doğum × ömür)
PI_SIGMA_HUCRE = 1.0            # Gauss çekirdeği genişliği, hücre cinsinden
PERSLAY_MERKEZ = 16             # her homoloji boyutu için öğrenilebilir Gauss merkezi sayısı
PERSLAY_IZGARA = 10             # öğrenilebilir ağırlık fonksiyonu: 10×10 parçalı sabit ızgara
LSTM_GIZLI = 16
DROPOUT = 0.3
OGRENME_ORANI = 1e-3
AGIRLIK_CURUMESI = 1e-3         # AdamW weight decay
YIGIN = 64
EN_FAZLA_EPOK = 60
SABIR = 8                       # erken durdurma: doğrulama kaybı 8 epok iyileşmezse dur
ERKEN_DURDURMA_PAYI = 0.2       # eğitim bloğunun son %20'si (boşluklu) erken durdurma doğrulaması
DL_TOHUMLAR = (0, 1, 2)         # tohum ortalaması: küçük veride ağırlık başlatma varyansını azaltır
DL_KARSILASTIRMALAR = [("D3", "D3a"), ("D3", "M1"), ("D2", "M1b"), ("D2", "D1")]

# --- 5. adım: kalibrasyon, alarm kuralı, olay ve vaka analizleri ------------------------------------
# Hiçbir model yeniden eğitilmez; 3. ve 4. adımın kaydedilmiş test tahminleri kullanılır. Bu bloktaki
# her şey sonuçlar görülmeden önce sabitlendi ve commit'lendi.
#
# Kalibrasyon (ana yöntem): Platt ölçeklemesi p = σ(a + b·logit s), b ≥ 0. k. blok için (a, b),
# önceki blokların egitim_son(k)'ya kadarki TEST günlerinde (örneklem dışı skor + gerçekleşmiş etiket)
# en çok olabilirlikle bulunur. Bu küme küçükse yedek: önsel düzeltme logit p = logit s + log(π/(1−π)),
# π = bloğun eğitim taban oranı (sınıf ağırlıklı eğitimin etkin önseli 1/2'dir).
KALIBRASYON_EN_AZ_GUN = 250
KALIBRASYON_EN_AZ_POZITIF = 20
GUVENILIRLIK_KUTU = 10          # güvenilirlik diyagramı ve ECE: eşit sayılı 10 kutu
# Brier beceri skoru referansı ("iklim" tahmini): her test günü için bloğun eğitim taban oranı.
#
# Alarm kuralı: a_t = 1{ s_t > q_0.80(s_{t−250}, …, s_{t−1}) }. s = modelin HAM test skoru; eşik
# modelin kendi geçmiş örneklem dışı skorlarından (yalnız t'den önce). En az 60 geçmiş gün yoksa alarm
# tanımsız. Oransal kuraldır: alarm sıklığı ≈ %20, mutlak olasılık düzeyinden bağımsız.
ALARM_YUZDELIK = 0.80
ALARM_PENCERE = 250
ALARM_EN_AZ = 60
#
# Olay: test dönemindeki her kriz epizodunun (hedef.epizotlar, boşluk = UFUK) ilk günü t0;
# gerçekleşme günü E = t0'dan sonra XU100'ün P_t0'a göre ilk kez %10'dan fazla düştüğü gün.
# Uyarı penceresi W = E'den önceki UFUK (20) işlem günü. Öncülük = E − W'deki ilk alarm günü (1–20).
# Olay düzeyi ana ölçüt: W günlerinde alarmın açık olduğu payın olaylar üzerinden ortalaması (kapsama).
# Rastlantı karşılaştırması: alarm serisinin dairesel kaydırmaları (kalıcılığı korur); en az 60 günlük
# tüm kaymalar üzerinden kesin p-değeri. 9 model için Holm düzeltmesi.
KAYDIRMA_EN_AZ = 60
# Vaka olayı: gerçekleşme günü E vaka penceresine düşen ilk olay.
#
# Final tablo sırası (proje tanımındaki merdiven) ve ablasyonlar.
FINAL_SIRA = ["M0", "M1", "M2", "D1", "D2", "D3"]
ABLASYON_SIRA = ["M1a", "M1b", "D3a"]
# Tek model ROC-AUC için %95 aralık: dairesel blok bootstrap (BLOK_UZUNLUGU, BOOTSTRAP_TEKRAR),
# H0: AUC = 0,5; Holm düzeltmesi.

# --- 6. adım: açıklanabilirlik ("neden çalışmadı?") --------------------------------------------------
# Betimleyici adım: hipotez testi yok, ama neyin raporlanacağı sonuçlardan önce sabitlendi.
# Blok modelleri 3. adımın walk-forward'ı aynen yeniden çalıştırılarak üretilir; test tahminleri
# kaydedilenlerle YENIDEN_URETIM_TOLERANS içinde aynı değilse işlem durur.
ACIKLAMA_MODELLERI = ["M0", "M1", "M2"]   # baz, ana model, ağaç modeli
YENIDEN_URETIM_TOLERANS = 1e-9
ACIKLAMA_EN_COK = 20             # ısı haritalarında gösterilen özellik sayısı (blok ortalaması |·| sırasıyla)
# SHAP (log-odds birimi), her bloğun kendi modeliyle o bloğun test günlerinde:
# * lojistik: φ_j = β_j · (z_j − z̄_j), z = eğitimde öğrenilen dönüşüm, z̄ = eğitim ortalaması
#   (bağımsız özellik varsayımlı doğrusal SHAP; kapalı form).
# * XGBoost: kesin TreeSHAP (xgboost pred_contribs).
# Özellik aileleri (önek → ad); klasik özellikler tek aile.
OZELLIK_AILELERI = {"nb_ham": "Nokta bulutu (ham)", "nb_std": "Nokta bulutu (z-skor)", "ag": "Korelasyon ağı",
                    "tk": "Takens (USD/TRY)", "forman": "Forman–Ricci", "hiz": "Topolojik hız"}
# Kararlılık: ardışık blokların katsayı vektörleri arası Spearman korelasyonu, seçilme sıklığı
# (β ≠ 0 blok payı) ve işaret tutarlılığı |Σ sign β| / #{β ≠ 0}.
# Kayma tanısı: her özelliğin y ile tek değişkenli ROC-AUC'si, ilk eğitim döneminde ve her test yılında.
# İlk eğitimde |AUC − 0,5| ≥ KAYMA_ESIK olan özellikler için her test yılında "yön korunma oranı":
# (AUC_yıl − 0,5) işareti ilk eğitimdekiyle aynı olanların payı. Yön rastgele olsaydı ≈ %50.
KAYMA_ESIK = 0.05

# --- 7. adım: haber verisi (GDELT) ------------------------------------------------------------------
HABER_BASLANGIC = "2013-04-01"   # GDELT 1.0'ın 58 sütunlu günlük olay dosyalarının ilk günü
# Bilgi kümesi kuralı: D günü dosyası, D'den en az HABER_GECIKME_GUN takvim günü sonraki ilk BIST
# kapanışında kullanılabilir. Dosya ertesi sabah (ABD Doğu ~06:00 = TSİ ~14:00) yayınlanır, yani
# D+1'in 18:00 kapanışında büyük olasılıkla vardır; ama geçmişte yayın saati garanti olmadığı için
# bir gün daha güvenlik payı bırakılır.
HABER_GECIKME_GUN = 2
#
# Haber özellikleri (Türkiye satırları; m = NumMentions ağırlığı). t günü için HABER_PENCERE işlem
# gününde kullanılabilir olan dosyaların TOPLAMLARINDAN oran (oranların ortalaması değil):
#   hb_pay       Σm_TR / Σm_dünya                         (ilgi; GDELT kapsamı zamanla değiştiği için oran)
#   hb_ton       Σ m·AvgTone / Σ m                        (haber tonu)
#   hb_goldstein Σ m·Goldstein / Σ m                      (−10 çatışma … +10 işbirliği)
#   hb_q2..hb_q4 QuadClass payları: 2 fiilî işbirliği, 3 sözlü çatışma, 4 fiilî çatışma (1 dışarıda: toplam 1)
#   hb_protesto (CAMEO kök 14), hb_tehdit (13), hb_iliski (16: ilişkileri azaltma, yaptırım/ambargo),
#   hb_zorlama (17), hb_siddet (18–20) payları
#   hb_z_*       pay, ton, goldstein, q4 için şok: (x_t − ort) / std, son HABER_Z_PENCERE günün t HARİÇ değerleri
# Pencerede hiç dosya yoksa (GDELT boşluğu) önceki günün değeri taşınır (yalnız geçmiş bilgi).
HABER_PENCERE = 5
HABER_Z_PENCERE = 250
HABER_KOK_KODLARI = {"hb_protesto": ("14",), "hb_tehdit": ("13",), "hb_iliski": ("16",),
                     "hb_zorlama": ("17",), "hb_siddet": ("18", "19", "20")}
#
# İki hedef, 3. adımla AYNI walk-forward blokları ve 30 günlük boşluk:
# * Kriz: y (20 gün içinde XU100 < −%10).
# * Oynaklık: v_t = log √( (1/20) Σ_{k=1..20} r²_{t+k} ), r = XU100 günlük log getirisi.
#   Günlük veride tek günlük r² çok gürültülü olduğu için HAR girdileri 5/20/60 günlük geçmiş
#   gerçekleşen oynaklığın aynı log biçimidir (Corsi 2009'un gün/hafta/ay yapısının günlük-veri uyarlaması).
OYNAKLIK_HAR = (5, 20, 60)
OYNAKLIK_EPS = 1e-12
#
# Modeller (hepsi aynı test günlerinde):
#   Kriz:     M1a (3. adım, Elastic Net, klasik)  ·  KH  Elastic Net, klasik + haber (aynı ızgara)
#             D3a (4. adım, LSTM, klasik dizi)    ·  KS  LSTM, klasik + haber dizisi
#             KTa Transformer, klasik dizi        ·  KT  Transformer, klasik + haber dizisi
#   Oynaklık: O0  HAR (OLS)
#             OHa Ridge, HAR + klasik             ·  OH  Ridge, HAR + klasik + haber (alfa iç katlarla)
#             OSa LSTM, HAR + klasik dizisi       ·  OS  LSTM, HAR + klasik + haber dizisi
#             OTa Transformer, HAR + klasik       ·  OT  Transformer, HAR + klasik + haber
# Derin modeller 4. adımın eğitim kurallarıyla (AdamW, erken durdurma, tüm eğitimle yeniden eğitim,
# 3 tohum); kriz için ağırlıklı ikili çapraz entropi, oynaklık için standartlaştırılmış hedefte MSE.
HABER_RIDGE_ALFA = [0.1, 1.0, 10.0, 100.0, 1000.0]
# Transformer: girdiler d=16'ya doğrusal izdüşüm + öğrenilen konum gömmesi, 2 kodlayıcı katmanı
# (2 dikkat başı, ileri besleme 32, dropout DROPOUT), dikkat havuzlaması (öğrenilen sorgu) ve son günün (t) temsili birleştirilir → doğrusal çıkış.
# Havuzlama ağırlıkları "hangi gecikmedeki güne bakıldı" tanısı olarak raporlanır.
TRANSFORMER_D = 16
TRANSFORMER_KATMAN = 2
TRANSFORMER_BAS = 2
TRANSFORMER_FF = 32
#
# Önceden belirlenen karşılaştırmalar (A, B): "A, B'den iyi mi?"
# Kriz: ΔROC-AUC = AUC_A − AUC_B. Oynaklık: ΔMSE = MSE_B − MSE_A (pozitif = A daha iyi).
# Dairesel blok bootstrap (BLOK_UZUNLUGU, BOOTSTRAP_TEKRAR), her hedef içinde 4 karşılaştırmaya Holm.
HABER_KRIZ_KARSILASTIRMA = [("KH", "M1a"), ("KS", "D3a"), ("KT", "KTa"), ("KT", "M1a")]
HABER_OYNAKLIK_KARSILASTIRMA = [("OH", "OHa"), ("OS", "OSa"), ("OT", "OTa"), ("OT", "O0")]

# --- 8. adım: konformal VaR (A) ve topolojik Markov rejimi (C) ----------------------------------------
# Ortak: günlük log getiri (yüzde), test 2018-01-02 → son, YENIDEN_EGITIM günde bir yeniden tahmin;
# parametreler blok başından BOSLUK gün önce biten genişleyen pencereden, test bloğunda sabit;
# filtreler (σ_t, rejim olasılığı) her gün yalnız t'ye kadarki veriyle ilerler.
#
# A. Bir gün sonrası VaR, seviyeler RISK_ALFALAR (sol kuyruk: P(r_{t+1} < VaR_t) = α hedefi).
#   V0 Tarihsel simülasyon: son RISK_HS_PENCERE getirinin α-yüzdeliği.
#   V1 GJR-GARCH(1,1), Student-t: σ²_t = ω + (α₁ + γ·1{ε<0})ε²_{t−1} + βσ²_{t−1};
#      VaR = μ + σ_t·t_ν⁻¹(α)·√((ν−2)/ν).
#   V2 Filtrelenmiş tarihsel simülasyon (FHS): VaR = μ + σ_t·Q̂_α(ẑ), ẑ eğitimdeki standart artıklar.
#   V3 Uyarlanabilir konformal (ACI, Gibbs & Candès 2021) FHS: seviye her gün güncellenir
#        α_{t+1} = α_t + γ(α − e_t),   e_t = 1{r_t < VaR_t},   VaR_t = μ + σ_t·Q̂_{clip(α_t,0,1)}(ẑ);
#      α_t testin ilk günü α'dan başlar, bloklar arasında sürer. Garanti: |ortalama(e) − α| ≤ (1+γ)/(γT).
# Ölçütler: isabet oranı, Kupiec (LR_uc), Christoffersen (LR_cc), pinball kaybı ρ_α(r − q) = (α − 1{r<q})(r − q).
# Ana varlık XU100; ikincil (tanı): RISK_VARLIKLAR'ın tümünde ortalama pinball farkı.
RISK_ALFALAR = (0.01, 0.05)
RISK_HS_PENCERE = 250
ACI_GAMMA = 0.005
RISK_ANA = "XU100"
RISK_VARLIKLAR = ["XU100", "XU030", "XUMAL", "XUSIN", "XUHIZ", "XUTEK", "XBANK", "XHOLD", "XSGRT", "XFINK",
                  "XGMYO", "XGIDA", "XKMYA", "XMANA", "XMESY", "XTAST", "XTEKS", "XKAGT", "XELKT", "XILTM",
                  "XINSA", "XTRZM", "XTCRT", "XULAS"]
# Holm ailesi A: ΔPinball = L_B − L_A (pozitif: A daha iyi), XU100, dairesel blok bootstrap.
RISK_KARSILASTIRMA = [("V3", "V2", 0.01), ("V3", "V1", 0.01), ("V3", "V2", 0.05), ("V3", "V1", 0.05)]
#
# C. İki rejimli Markov değişimli model (Hamilton 1989), XU100 getirisi:
#      r_t | S_t = k ~ N(μ_k, σ²_k),  P(S_t = 0 | S_{t−1} = i, z_{t−1}) = logistik(a_i + b_i·z_{t−1}).
#   R0 sabit geçiş olasılıkları (b = 0).
#   R1 klasik ortak değişken: z = log(xu100_ov20) (20 günlük gerçekleşen oynaklık).
#   R2 topolojik ortak değişken: her blokta topolojik özelliklerden, EĞİTİM günlerinde gelecek 20 günün
#      log oynaklığıyla |Spearman| korelasyonu en büyük olan (seçim yalnız eğitim etiketleriyle).
#   z eğitim ortalaması/std ile standartlaştırılır ve bir gün gecikmeli girer (nedensel).
#   "Gergin" rejim = σ² büyük olan. Kestirim: REJIM_ARAMA rastgele başlangıç, tohum TOHUM.
# Ölçütler: bir gün sonrası öngörü log skoru LS_t = log Σ_j P(S_t=j | F_{t−1}) φ(r_t; μ_j, σ²_j);
#   kriz skoru = P(gergin | F_t) (filtrelenmiş), 3. adımın kriz etiketiyle ROC-AUC (3. adımın test günleri).
#   GARCH-t'nin log skoru başvuru olarak raporlanır (teste girmez).
# Holm ailesi C: ΔLS (R2 − R0), ΔLS (R2 − R1), ΔAUC (R2 − R1).
REJIM_ARAMA = 20
REJIM_KARSILASTIRMA = [("LS", "R2", "R0"), ("LS", "R2", "R1"), ("AUC", "R2", "R1")]

# --- Vaka analizleri -----------------------------------------------------------------------------
VAKALAR = {
    "2018 kur krizi": ("2018-07-01", "2018-09-30"),
    "COVID-19": ("2020-01-01", "2020-04-15"),
    "Aralık 2021 kur şoku": ("2021-11-01", "2022-01-15"),
    "Eylül 2026 fon krizi": ("2026-08-15", "2026-10-31"),
}

# --- 9. adım: klasik grafik formasyonları (Lo, Mamaysky ve Wang 2000) -----------------------------------
# Evren: panel kataloğundaki 79 BIST payı (bugün işlem görenler → hayatta kalma yanlılığı; rapor eder).
FORMASYON_HISSELER = [
    "AEFES", "AGHOL", "AKBNK", "AKSA", "AKSEN", "ALARK", "ALBRK", "ALFAS", "ANSGR", "ARCLK", "ASELS", "ASTOR",
    "BERA", "BIMAS", "BRSAN", "BRYAT", "BTCIM", "CCOLA", "CIMSA", "CWENE", "DOAS", "DOHOL", "ECILC", "EGEEN",
    "EKGYO", "ENJSA", "ENKAI", "EREGL", "EUPWR", "FROTO", "GARAN", "GESAN", "GLYHO", "GUBRF", "HALKB", "HEKTS",
    "ISCTR", "ISDMR", "ISGYO", "ISMEN", "KARSN", "KCHOL", "KONTR", "KORDS", "KOZAA", "KOZAL", "KRDMD", "LOGO",
    "MAVI", "MGROS", "MPARK", "ODAS", "OTKAR", "OYAKC", "PETKM", "PGSUS", "SAHOL", "SASA", "SELEC", "SISE",
    "SKBNK", "SOKM", "TAVHL", "TCELL", "THYAO", "TKFEN", "TKNSA", "TOASO", "TSKB", "TTKOM", "TTRAK", "TUPRS",
    "TURSG", "ULKER", "VAKBN", "VESBE", "VESTL", "YKBNK", "ZOREN"]
# KOZAA ve KOZAL listeden çıkarıldı: İş Yatırım 08.12.2026'da boş yanıt verdi (kodlar artık işlem görmüyor).
FORMASYON_HISSELER = [k for k in FORMASYON_HISSELER if k not in ("KOZAA", "KOZAL")]
FORMASYON_HAM_BASLANGIC = "2003-01-01"   # σ için 250 günlük ön pencere; sinyaller 2005'ten
FORMASYON_BASLANGIC = "2005-01-03"       # 1 Ocak 2005 YTL geçişinden sonra ilk işlem günü
#
# Tespit (her pay, her gün T için yalnız T'ye kadarki veriyle; nedensel):
#   Pencere: son FORMASYON_PENCERE = l + d = 35 + 3 işlem günü kapanışı P_0..P_37 (düzeltilmiş).
#   Çekirdek regresyon (Nadaraya–Watson, Gauss çekirdeği, zaman ekseninde):
#     m̂_h(i) = Σ_j K((i−j)/h) P_j / Σ_j K((i−j)/h),   K(u) = exp(−u²/2).
#   Bant: h_CV = argmin_h (1/n) Σ_i (P_i − m̂_{h,−i}(i))²  (birini dışarıda bırak, FORMASYON_BANT_IZGARA),
#     kullanılan h = FORMASYON_BANT_CARPAN · h_CV (LMW: 0,3; CV bandı göz kararıyla aşırı düzgün).
#   Uç noktalar: 1 ≤ i ≤ n−2 için m̂ tepe (m̂_i > m̂_{i−1}, m̂_i ≥ m̂_{i+1}) ya da dip (simetrik). Değer ve
#     zaman: pencere içinde [i−1, i+1] aralığındaki GERÇEK kapanışın en büyüğü/en küçüğü. Art arda aynı
#     türden iki uç gelirse daha uç olan tutulur (dönüşümlü dizi).
#   Formasyonlar son beş uç E1..E5 (E5 en yeni) ile; E5'in pencere sırası ≥ n − FORMASYON_GECIKME
#   (formasyon son d günde tamamlanmış olmalı). Tolerans: "x'ler ortalamalarının %τ'si içinde" =
#   max |x − x̄| ≤ τ·x̄.
#     HS   E1 tepe, E3 > E1, E3 > E5, {E1,E5} %1,5 içinde, {E2,E4} %1,5 içinde      (omuz-baş-omuz)
#     IHS  E1 dip,  E3 < E1, E3 < E5, aynı toleranslar                               (ters omuz-baş-omuz)
#     BTOP E1 tepe, E1 < E3 < E5, E2 > E4                                            (genişleyen tepe)
#     BBOT E1 dip,  E1 > E3 > E5, E2 < E4                                            (genişleyen dip)
#     TTOP E1 tepe, E1 > E3 > E5, E2 < E4                                            (üçgen tepe)
#     TBOT E1 dip,  E1 < E3 < E5, E2 > E4                                            (üçgen dip)
#     RTOP E1 tepe, {E1,E3,E5} %0,75 içinde, {E2,E4} %0,75 içinde, min tepe > max dip (dikdörtgen tepe)
#     RBOT E1 dip,  {E1,E3,E5} %0,75 içinde, {E2,E4} %0,75 içinde, min tepe > max dip (dikdörtgen dip)
#     DTOP E1 = penceredeki ilk tepe, E_a = sonraki tepelerin en yükseği, {E1,E_a} %1,5 içinde,
#          t_a − t_1 > 22 işlem günü                                                  (ikili tepe)
#     DBOT simetrik (dipler)                                                           (ikili dip)
#     (DTOP/DBOT için de pencerenin son ucu son d günde olmalı.)
#   Tekrar sayma yok: aynı pay ve formasyon için kullanılan uçların tarihleri aynıysa yalnız ilk görülen
#   T sinyaldir.
FORMASYON_PENCERE = 38
FORMASYON_GECIKME = 3
FORMASYON_BANT_IZGARA = [round(0.5 * 1.1 ** k, 4) for k in range(40)]   # 0,5 … ~20,6 gün
FORMASYON_BANT_CARPAN = 0.3
FORMASYON_TOL = 0.015
FORMASYON_TOL_DIKDORTGEN = 0.0075
FORMASYON_IKILI_ARALIK = 22
FORMASYONLAR = ["HS", "IHS", "BTOP", "BBOT", "TTOP", "TBOT", "RTOP", "RBOT", "DTOP", "DBOT"]
# Teknik analizin iddia ettiği yön (yalnız tanı; ana test iki yönlü): −1 düşüş, +1 yükseliş.
FORMASYON_YON = {"HS": -1, "IHS": 1, "BTOP": -1, "BBOT": 1, "TTOP": -1, "TBOT": 1, "RTOP": -1, "RBOT": 1,
                 "DTOP": -1, "DBOT": 1}
#
# Sonuç (her sinyal: pay i, gün T, ufuk h ∈ FORMASYON_UFUKLAR):
#   R = log(P_{T+h} / P_T);  σ_T = son 250 günlük log getirinin std'si (T dahil, en az 250 gözlem);
#   z = R / (σ_T √h);  piyasadan arındırılmış fazla getiri e = z − z̄_T, z̄_T = o gün geçerli z'si olan
#   tüm payların eşit ağırlıklı ortalaması.
# Ana test (formasyon × ufuk = 30 hipotez, tek Holm ailesi): H0: E[e | sinyal] = 0.
#   İstatistik ē = Σ_t S_t / Σ_t N_t (S_t: t günündeki sinyallerin e toplamı, N_t: sayısı).
#   Çıkarım: işlem günleri üzerinde dairesel blok bootstrap (BLOK_UZUNLUGU gün, BOOTSTRAP_TEKRAR, TOHUM);
#   aynı günlerin sinyalleri birlikte örneklenir (kesitsel ve örtüşen ufuk bağımlılığı korunur).
#   İki yönlü yüzdelik p = 2·min(P*(ē* ≤ 0), P*(ē* ≥ 0)). Sinyal sayısı < FORMASYON_EN_AZ olan hipotez
#   aileden çıkar ve "yetersiz" yazılır.
# Tanılar (aileye girmez): LMW tarzı Kolmogorov–Smirnov (h = 1, sinyal z'leri ile tüm pay-günlerin z'leri;
#   bağımsızlık varsayar, yalnız karşılaştırma için), ham fazla getiri (baz puan), TA yönüyle işaret uyumu,
#   2005–2015 / 2016–son alt dönemleri, yıllara göre sinyal sayısı.
FORMASYON_UFUKLAR = [1, 5, 20]
FORMASYON_SIGMA_PENCERE = 250
FORMASYON_EN_AZ = 30
FORMASYON_ALT_DONEM = "2016-01-01"

# --- 10. adım: grafik görüntüsünden derin öğrenme (Jiang, Kelly ve Xiu 2023 tarzı CNN) ------------------
# Veri: FORMASYON_HISSELER, ham İş Yatırım alanlarından hassas OHLC ve toplam getiri endeksi
# (kaynaklar.isyatirim_hisse.coz_ohlc; kaynağın yuvarlanmış düzeltilmiş kapanışı kullanılmaz).
# Görüntü (pay i, gün T; yalnız T'ye kadarki CNN_GUN işlem günü): 64 × 60 siyah-beyaz.
#   Gün d (0 = en eski) sütunları 3d..3d+2. Fiyat alanı satır 0..50, boş satır 51, hacim satır 52..63.
#   Ölçek: pencere içinde lo = min(düşük, MA), hi = max(yüksek, MA); y(p) = round(50·(hi − p)/(hi − lo)).
#   3d: sol çentik = ağırlıklı ortalama fiyat (kaynakta açılış yok; JKX'te açılış),
#   3d+1: yüksek–düşük dikey çubuk, 3d+2: sağ çentik = kapanış.
#   MA: kapanışın CNN_MA günlük ortalaması; orta sütunlardaki noktalar doğrusal ara değerle birleştirilir.
#   Hacim (TL): orta sütunda alttan round(12·v_d / max v) satırlık çubuk.
#   Fiyatlar bölünmeye göre düzeltilmiş ham fiyatlar (pencere içinde ölçek tutarlı).
# Etiket: R = log(TR_{T+5} / TR_T) (payın kendi 5 işlem günü), y = 1{R > o günün kesitsel medyanı}.
# Bölmeler: eğitim 2005-01-03…2012-12-31, doğrulama (yalnız erken durdurma) 2013-01-01…2014-12-31,
#   test CNN_TEST_BAS…son (tek eğitim, yeniden eğitim yok; aradaki boşluk etiket örtüşmesini keser).
# Model (JKX 20 günlük mimarisinin dar sürümü; CPU süresi için kanallar 16/32/64):
#   3 × [Conv 5×3 (dolgu 2,1) → BatchNorm → LeakyReLU(0,01) → MaxPool 2×1] → Dropout 0,5 → doğrusal → logit.
#   Xavier başlangıç, Adam (öğrenme oranı CNN_OGRENME; JKX 1e-5 kullanır, burada ~100 kat az örnek var),
#   yığın 128, ikili çapraz entropi, en çok CNN_TUR tur, doğrulama kaybı CNN_SABIR tur iyileşmezse dur, en
#   iyi tur tutulur. CNN_TOHUM_SAYISI tohum (TOHUM + i), olasılıkların ortalaması (topluluk).
# Karşılaştırma modelleri (aynı eğitim günleri, standartlaştırılmış, lojistik regresyon C = 1):
#   L1 fiyat özellikleri: r1, r5, r20 (TR log getiri), σ20, log(ort. hacim 5 / ort. hacim 20),
#      (C − MA20)/MA20, 20 gün aralığındaki yer (C − min)/(max − min).
#   L2 = L1 + 10 formasyon göstergesi (9. adım tespiti, hassas TR kapanışla; T'de sinyal = 1).
# Test ölçütü: günlük kesitsel bilgi katsayısı IC_t = Spearman(skor, R) (en az CNN_EN_AZ_PAY pay).
# Holm ailesi (3): H1 E[IC_CNN] = 0; H2 E[IC_CNN − IC_L1] = 0; H3 E[IC_L2 − IC_L1] = 0.
#   Günlük seriler üzerinde dairesel blok bootstrap (BLOK_UZUNLUGU, BOOTSTRAP_TEKRAR, TOHUM), iki yönlü.
# Tanılar: AUC ve isabet, en üst − en alt ondalık dilimin ortalama 5 günlük getirisi (baz puan, maliyetsiz,
#   günlük kurulan örtüşen sepetler), alt dönemler 2015–2020 / 2021–son, en üst ve en alt dilimin ortalama
#   görüntüsü, eğitim eğrileri.
CNN_GUN = 20
CNN_MA = 20
CNN_UFUK = 5
CNN_EGITIM = ("2005-01-03", "2012-12-31")
CNN_DOGRULAMA = ("2013-01-01", "2014-12-31")
CNN_TEST_BAS = "2015-02-01"
CNN_KANALLAR = (16, 32, 64)
CNN_OGRENME = 1e-4
CNN_YIGIN = 128
CNN_TUR = 10
CNN_SABIR = 2
CNN_TOHUM_SAYISI = 3
CNN_EN_AZ_PAY = 20
CNN_ALT_DONEM = "2021-01-01"

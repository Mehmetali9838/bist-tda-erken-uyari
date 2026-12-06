r"""6. adım: katsayılar, SHAP ve kayma tanısı ("modeller neden çalışmadı?").

* Blok modelleri: 3. adımın walk-forward'ı aynen yeniden çalıştırılır (deterministik: sabit tohum,
  XGBoost tek iş parçacıklı). Test tahminleri kaydedilenlerle aynı değilse işlem durur; böylece
  açıkladığımız modellerin 3. adımda değerlendirilen modeller olduğu kanıtlanır.

* Lojistik modellerde SHAP (kapalı form). Model f(x) = β₀ + Σ_j β_j z_j(x), z = eğitimde öğrenilen
  sıra-normal dönüşüm. Özellikler bağımsız varsayılıp arka plan dağılımı eğitim verisi alınırsa
  Shapley değeri φ_j(x) = β_j · (z_j(x) − z̄_j) olur (Lundberg ve Lee 2017). Yerel doğruluk:
  Σ_j φ_j + (β₀ + Σ_j β_j z̄_j) = f(x), yani log-odds tam ayrışır.

* XGBoost'ta kesin TreeSHAP (Lundberg vd. 2020): ``pred_contribs=True`` her ağaç yolundan Shapley
  değerlerini polinom zamanda hesaplar; son sütun beklenen çıktıdır (log-odds).

* Katsayılar karşılaştırılabilir: dönüşüm her özelliği eğitimde standart normale çevirdiği için β_j,
  "özellik bir standart sapma (sıra anlamında) arttığında log-odds değişimi"dir.

* Kayma tanısı: her özelliğin y ile tek değişkenli ROC-AUC'si. AUC > 0,5: özellik büyüdükçe kriz
  olasılığı artar. Bir özellik ilk eğitim döneminde 0,5'in bir yanında, test yıllarında öbür yanındaysa
  model eğitimde öğrendiği yönü testte yanlış uygular.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from joblib import Parallel
from scipy.stats import spearmanr

from . import ayarlar
from .dogrulama import Blok, walk_forward_bloklari
from .istatistik import auc
from .klasik_deney import veri
from .modeller import MODELLER, model_verisi, walk_forward

KLASIK_AILE = "Klasik"


def aile(sutun: str, klasik: list[str]) -> str:
    if sutun in klasik:
        return KLASIK_AILE
    for onek, ad in sorted(ayarlar.OZELLIK_AILELERI.items(), key=lambda x: -len(x[0])):
        if sutun.startswith(onek + "_"):
            return ad
    raise ValueError(f"ailesi bilinmeyen özellik: {sutun}")


def lr_beta(model) -> np.ndarray:
    return model.named_steps["lr"].coef_[0].copy()


def lr_shap(model, X_egitim: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    """φ (gün × özellik) ve beklenen değer (log-odds)."""
    d, lr = model.named_steps["donustur"], model.named_steps["lr"]
    z_ort = d.transform(X_egitim).mean(axis=0)
    beta = lr.coef_[0]
    return beta * (d.transform(X) - z_ort), float(lr.intercept_[0] + beta @ z_ort)


def xgb_shap(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from xgboost import DMatrix

    katki = model.get_booster().predict(DMatrix(X), pred_contribs=True)
    return katki[:, :-1], katki[:, -1]


def tek_degiskenli_auc(df: pd.DataFrame, y: pd.Series, bloklar: list[Blok]) -> pd.DataFrame:
    """Özellik × dönem: "İlk eğitim" (ilk bloğun eğitimi) ve test dönemindeki her takvim yılı."""
    donemler = {"İlk eğitim": np.arange(len(df)) <= bloklar[0].egitim_son}
    test = np.arange(len(df)) >= bloklar[0].test_bas
    for yil in sorted(set(df.index.year[test])):
        donemler[str(yil)] = test & (df.index.year == yil)
    sonuc = {}
    for ad, maske in donemler.items():
        m = maske & y.notna().to_numpy()
        yy = y.to_numpy()[m].astype(int)
        sonuc[ad] = {c: auc(yy, df[c].to_numpy()[m]) if 0 < yy.sum() < len(yy) else np.nan for c in df.columns}
    return pd.DataFrame(sonuc)


def kararlilik(beta: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """``beta``: blok × özellik. Özellik başına seçilme sıklığı, işaret tutarlılığı, ortalama β ve
    ortalama |β|; ayrıca ardışık blok çiftleri için Spearman korelasyonu."""
    sifirdan_farkli = beta.abs() > 1e-10
    adet = sifirdan_farkli.sum()
    ozet = pd.DataFrame({
        "secilme": sifirdan_farkli.mean(),
        "isaret_tutarliligi": (np.sign(beta).sum().abs() / adet).where(adet > 0),
        "ort_beta": beta.mean(),
        "ort_mutlak_beta": beta.abs().mean(),
    })
    rho = {}
    for k in range(1, len(beta)):
        a, b = beta.iloc[k - 1].to_numpy(), beta.iloc[k].to_numpy()
        rho[beta.index[k]] = spearmanr(a, b).statistic if a.std() > 0 and b.std() > 0 else np.nan
    return ozet, pd.Series(rho, name="spearman")


@dataclass
class AciklamaSonucu:
    df: pd.DataFrame                       # özellikler (tam takvim)
    y: pd.Series
    kumeler: dict[str, list[str]]
    bloklar: list[Blok]
    tahmin: pd.DataFrame                   # 3. adımda kaydedilen tahminler
    yeniden_uretim: dict[str, float]       # model → en büyük mutlak tahmin farkı
    secimler: dict[str, pd.DataFrame]      # model → blok başına seçilen ayarlar
    katsayilar: dict[str, pd.DataFrame]    # lojistik model → blok × özellik β
    shap: dict[str, pd.DataFrame]          # model → test günleri × [blok, özellikler...]
    tek_auc: pd.DataFrame                  # özellik × dönem

    def blok_tarihi(self, no: int) -> pd.Timestamp:
        return self.df.index[self.bloklar[no].test_bas]


def calistir(kayit: Callable[[str], None] = print) -> AciklamaSonucu:
    df, y, kumeler = veri()
    tahmin = pd.read_parquet(ayarlar.ISLENMIS / "tahminler_klasik.parquet")
    return hesapla(df, y, kumeler, tahmin, walk_forward_bloklari(df.index), kayit)


def hesapla(df: pd.DataFrame, y: pd.Series, kumeler: dict[str, list[str]], tahmin: pd.DataFrame,
            bloklar: list[Blok], kayit: Callable[[str], None] = print, n_jobs: int = -1) -> AciklamaSonucu:
    if not tahmin.index.equals(df.index):
        raise ValueError("kaydedilen tahminlerin takvimi özellik tablosundan farklı")
    yv = y.to_numpy(float)
    tanimlar = {m.ad: m for m in MODELLER}
    fark, secimler, katsayilar, shap = {}, {}, {}, {}
    with Parallel(n_jobs=n_jobs) as paralel:
        for ad in ayarlar.ACIKLAMA_MODELLERI:
            tanim = tanimlar[ad]
            sutunlar = kumeler[tanim.ozellik_kumesi]
            X = model_verisi(df, kumeler, tanim)
            s = walk_forward(tanim, X, yv, bloklar, paralel)
            test = tahmin["blok"].to_numpy() >= 0
            fark[ad] = float(np.max(np.abs(s.olasilik[test] - tahmin[ad].to_numpy()[test])))
            kayit(f"  {ad}: yeniden üretim farkı {fark[ad]:.2e}")
            if fark[ad] > ayarlar.YENIDEN_URETIM_TOLERANS:
                raise RuntimeError(f"{ad}: blok modelleri 3. adımın tahminlerini üretmiyor (fark {fark[ad]:.2e})")
            secimler[ad] = pd.DataFrame(s.secimler).set_index("blok")
            parcalar, betalar = [], {}
            for b, model in zip(bloklar, s.modeller):
                T = slice(b.test_bas, b.test_son + 1)
                if tanim.tur == "xgb":
                    phi, _ = xgb_shap(model, X[T])
                else:
                    phi, _ = lr_shap(model, X[: b.egitim_son + 1], X[T])
                    betalar[b.no] = lr_beta(model)
                parca = pd.DataFrame(phi, index=df.index[T], columns=sutunlar)
                parca.insert(0, "blok", b.no)
                parcalar.append(parca)
            shap[ad] = pd.concat(parcalar)
            if betalar:
                katsayilar[ad] = pd.DataFrame(betalar, index=sutunlar).T.rename_axis("blok")
    tek = tek_degiskenli_auc(df[kumeler["tum"]], y, bloklar)
    return AciklamaSonucu(df, y, kumeler, bloklar, tahmin, fark, secimler, katsayilar, shap, tek)

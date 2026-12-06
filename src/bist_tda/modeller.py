r"""3. adımın modelleri ve walk-forward çalıştırıcısı.

Model merdiveni (hepsi aynı walk-forward protokolüyle):
* M0  Baz lojistik regresyon, klasik özellikler (L2, C=1; ayar yok)
* M1  Elastic Net lojistik regresyon, klasik + topolojik (ANA MODEL)
* M1a Elastic Net, yalnız klasik     ┐ ablasyon: M1 − M1a farkı "topolojinin katkısı"dır;
* M1b Elastic Net, yalnız topolojik  ┘ M1 − M0 farkı ise model sınıfı ile özellikleri karıştırır
* M2  XGBoost, klasik + topolojik

Elastic Net cezası: min_β  −Σ w_i [y_i log p_i + (1−y_i) log(1−p_i)] + (1/C)·[α‖β‖₁ + (1−α)/2 ‖β‖₂²],
α = l1_ratio. L1 kısmı gereksiz özellikleri tam sıfıra iter (seçim), L2 kısmı birbirine çok benzeyen
özellikler arasında ağırlığı paylaştırır. 2. adımda 36 çift |ρ_s| > 0,95 çıktığı için tam bu durumdayız.
w_i: sınıf ağırlığı ("balanced": w = n / (2 n_sınıf)); nadir kriz günleri daha ağır sayılır.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer
from xgboost import XGBClassifier

from . import ayarlar
from .dogrulama import Blok, ic_katlar
from .istatistik import auc


@dataclass(frozen=True)
class ModelTanimi:
    ad: str
    etiket: str
    ozellik_kumesi: str          # "klasik" | "topolojik" | "tum"
    tur: str                     # "lr" | "en" | "xgb"
    izgara: tuple[dict, ...] = ({},)


EN_IZGARA = tuple({"C": c, "l1_ratio": a} for c in ayarlar.EN_C for a in ayarlar.EN_L1)
XGB_IZGARA = tuple({"max_depth": d, "min_child_weight": w}
                   for d in ayarlar.XGB_IZGARA["max_depth"] for w in ayarlar.XGB_IZGARA["min_child_weight"])

MODELLER = (
    ModelTanimi("M0", "Baz lojistik regresyon (klasik)", "klasik", "lr"),
    ModelTanimi("M1", "Elastic Net (klasik + topolojik)", "tum", "en", EN_IZGARA),
    ModelTanimi("M1a", "Elastic Net (yalnız klasik)", "klasik", "en", EN_IZGARA),
    ModelTanimi("M1b", "Elastic Net (yalnız topolojik)", "topolojik", "en", EN_IZGARA),
    ModelTanimi("M2", "XGBoost (klasik + topolojik)", "tum", "xgb", XGB_IZGARA),
)


def lr_hatti(C: float = 1.0, l1_ratio: float = 0.0) -> Pipeline:
    """Sıra tabanlı normal dönüşüm (yalnız eğitimde öğrenilir) + ağırlıklı lojistik regresyon."""
    return Pipeline([
        ("donustur", QuantileTransformer(n_quantiles=200, output_distribution="normal",
                                         random_state=ayarlar.TOHUM)),
        ("lr", LogisticRegression(C=C, l1_ratio=l1_ratio, solver="saga" if l1_ratio > 0 else "lbfgs",
                                  class_weight="balanced", max_iter=5000, random_state=ayarlar.TOHUM)),
    ])


def uret(tanim: ModelTanimi, parametre: dict, y_egitim: np.ndarray):
    if tanim.tur == "lr":
        return lr_hatti()
    if tanim.tur == "en":
        return lr_hatti(**parametre)
    if tanim.tur == "xgb":
        oran = float((y_egitim == 0).sum() / max((y_egitim == 1).sum(), 1))
        return XGBClassifier(**ayarlar.XGB_SABIT, **parametre, scale_pos_weight=oran, tree_method="hist",
                             n_jobs=1, random_state=ayarlar.TOHUM, eval_metric="logloss", verbosity=0)
    raise ValueError(tanim.tur)


def _uyarisiz_fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(X, y)


def _ic_skor(tanim: ModelTanimi, parametre: dict, X: np.ndarray, y: np.ndarray, egitim_son: int,
             dogrulama: slice) -> float:
    ye, yv = y[: egitim_son + 1], y[dogrulama]
    if ye.sum() < 5 or yv.min() == yv.max():
        return np.nan  # eğitimde çok az kriz ya da doğrulamada tek sınıf: bu kat bilgi vermez
    model = _uyarisiz_fit(uret(tanim, parametre, ye), X[: egitim_son + 1], ye)
    return auc(yv, model.predict_proba(X[dogrulama])[:, 1])


@dataclass
class WalkForwardSonucu:
    olasilik: np.ndarray
    secimler: list[dict] = field(default_factory=list)
    son_model: object = None
    modeller: list = field(default_factory=list)   # blok başına eğitilmiş model (6. adım)


def walk_forward(tanim: ModelTanimi, X: np.ndarray, y: np.ndarray, bloklar: list[Blok],
                 paralel: Parallel) -> WalkForwardSonucu:
    """Her blokta: eğitim içi ileriye doğru katlarla ayar seç → tüm eğitimle yeniden eğit →
    test bloğunu tahmin et. ``y``'nin test bloklarındaki değerleri hiçbir adımda okunmaz."""
    sonuc = WalkForwardSonucu(np.full(len(X), np.nan))
    for blok in bloklar:
        Xe, ye = X[: blok.egitim_son + 1], y[: blok.egitim_son + 1]
        if np.isnan(ye).any():
            raise ValueError("eğitim bloğunda etiketsiz gün var: boşluk hesabı hatalı")
        ye = ye.astype(int)
        en_iyi, ic = 0, np.nan
        if len(tanim.izgara) > 1:
            katlar = ic_katlar(len(Xe))
            skor = np.array(paralel(delayed(_ic_skor)(tanim, prm, Xe, ye, es, dv)
                                    for prm in tanim.izgara for es, dv in katlar), dtype=float)
            ortalama = np.full(len(tanim.izgara), np.nan)
            skor = skor.reshape(len(tanim.izgara), len(katlar))
            for k in range(len(tanim.izgara)):
                if np.isfinite(skor[k]).any():
                    ortalama[k] = np.nanmean(skor[k])
            if np.isfinite(ortalama).any():
                en_iyi = int(np.nanargmax(ortalama))
                ic = float(ortalama[en_iyi])
        model = _uyarisiz_fit(uret(tanim, tanim.izgara[en_iyi], ye), Xe, ye)
        test = slice(blok.test_bas, blok.test_son + 1)
        sonuc.olasilik[test] = model.predict_proba(X[test])[:, 1]
        sonuc.secimler.append({"blok": blok.no, **tanim.izgara[en_iyi], "ic_auc": ic,
                               "egitim_n": len(ye), "egitim_kriz": int(ye.sum())})
        sonuc.son_model = model
        sonuc.modeller.append(model)
    return sonuc


def yakinsama_notu(model) -> str:
    """saga'nın son eğitimde yineleme sınırına takılıp takılmadığı."""
    lr = getattr(model, "named_steps", {}).get("lr") if hasattr(model, "named_steps") else None
    if lr is None:
        return ""
    return "evet" if int(np.max(lr.n_iter_)) < lr.max_iter else "HAYIR (yineleme sınırı)"


def model_verisi(df: pd.DataFrame, kumeler: dict[str, list[str]], tanim: ModelTanimi) -> np.ndarray:
    return df[kumeler[tanim.ozellik_kumesi]].to_numpy(float)

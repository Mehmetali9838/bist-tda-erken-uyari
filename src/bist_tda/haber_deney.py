"""7. adımın deneyi: haber özellikleri kriz ve oynaklık tahminine katkı sağlıyor mu?

3. adımla aynı örneklem (2015 → bugün), aynı walk-forward blokları ve 30 günlük boşluk. M1a ve D3a
3. ve 4. adımın kaydedilmiş tahminlerinden okunur (aynı test günleri doğrulanır); diğer modeller burada
eğitilir. Ölçekler ve dönüşümler her blokta yalnız o bloğun eğitim günlerinden öğrenilir.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import ayarlar, derin_haber, klasik_deney
from .dogrulama import BOSLUK, Blok, ic_katlar, walk_forward_bloklari
from .haber_ozellik import HABER
from .klasik import KLASIK, klasik_ozellikler
from .modeller import EN_IZGARA, ModelTanimi, walk_forward

HAR = [f"har_{d}" for d in ayarlar.OYNAKLIK_HAR]

# ad → (hedef, tür, özellik kümesi)
DL_TANIMLARI = {
    "KS": ("kriz", "lstm", "klasik+haber"),
    "KTa": ("kriz", "transformer", "klasik"),
    "KT": ("kriz", "transformer", "klasik+haber"),
    "OSa": ("oynaklik", "lstm", "har+klasik"),
    "OS": ("oynaklik", "lstm", "har+klasik+haber"),
    "OTa": ("oynaklik", "transformer", "har+klasik"),
    "OT": ("oynaklik", "transformer", "har+klasik+haber"),
}
ETIKET = {
    "M1a": "Elastic Net, klasik (3. adım)", "KH": "Elastic Net, klasik + haber",
    "D3a": "LSTM, klasik (4. adım)", "KS": "LSTM, klasik + haber",
    "KTa": "Transformer, klasik", "KT": "Transformer, klasik + haber",
    "O0": "HAR (OLS)", "OHa": "Ridge, HAR + klasik", "OH": "Ridge, HAR + klasik + haber",
    "OSa": "LSTM, HAR + klasik", "OS": "LSTM, HAR + klasik + haber",
    "OTa": "Transformer, HAR + klasik", "OT": "Transformer, HAR + klasik + haber",
}
KRIZ_MODELLERI = ["M1a", "KH", "D3a", "KS", "KTa", "KT"]
OYNAKLIK_MODELLERI = ["O0", "OHa", "OH", "OSa", "OS", "OTa", "OT"]


def log_oynaklik(r: pd.Series, d: int) -> pd.Series:
    """log √( (1/d) Σ_{k=0..d−1} r²_{t−k} ): t dahil geçmiş d günün gerçekleşen oynaklığı."""
    return 0.5 * np.log((r ** 2).rolling(d).mean() + ayarlar.OYNAKLIK_EPS)


def ileri_oynaklik(r: pd.Series, ufuk: int = ayarlar.UFUK) -> pd.Series:
    """v_t = log √( (1/h) Σ_{k=1..h} r²_{t+k} ); son h gün NaN."""
    return log_oynaklik(r, ufuk).shift(-ufuk)


@dataclass
class Veri:
    tarih: pd.DatetimeIndex          # örneklem (3. adımla aynı)
    y: np.ndarray                    # kriz etiketi (NaN: henüz bilinmiyor)
    v: np.ndarray                    # gelecek 20 günün log oynaklığı
    tam: pd.DataFrame                # tam takvim: KLASIK + HAR + HABER
    konum: np.ndarray                # örneklem günlerinin ``tam`` satırı
    kayitli: pd.DataFrame            # M1a, D3a ve blok sütunu (3./4. adım)


def veri() -> Veri:
    p = ayarlar.ISLENMIS
    df, y, _ = klasik_deney.veri()
    getiri = pd.read_parquet(p / "log_getiri.parquet")
    klasik = klasik_ozellikler(pd.read_parquet(p / "bist_kapanis.parquet"), getiri,
                               pd.read_parquet(p / "makro_gecikmeli.parquet"),
                               pd.read_parquet(p / "topolojik_ozellikler.parquet"))
    r = getiri["XU100"]
    har = pd.DataFrame({f"har_{d}": log_oynaklik(r, d) for d in ayarlar.OYNAKLIK_HAR})
    haber = pd.read_parquet(p / "haber_ozellikleri.parquet").reindex(getiri.index)
    tam = pd.concat([klasik, har, haber], axis=1)
    eksik = tam.loc[df.index].isna().sum()
    if eksik.any():
        raise ValueError(f"örneklem günlerinde eksik özellik: {eksik[eksik > 0].to_dict()}")
    v = ileri_oynaklik(r).reindex(df.index)
    kayitli = pd.read_parquet(p / "tahminler_klasik.parquet")[["blok", "M1a"]].join(
        pd.read_parquet(p / "tahminler_derin.parquet")[["D3a"]])
    if not kayitli.index.equals(df.index):
        raise ValueError("kaydedilen tahminlerin takvimi farklı")
    return Veri(df.index, y.to_numpy(float), v.to_numpy(float), tam, tam.index.get_indexer(df.index), kayitli)


def sutunlar(kume: str) -> list[str]:
    parca = {"klasik": KLASIK, "har": HAR, "haber": HABER}
    return [c for k in kume.split("+") for c in parca[k]]


# ---------------------------------------------------------------------------------------------- doğrusal

def ridge_hatti(alfa: float) -> Pipeline:
    return Pipeline([("olcek", StandardScaler()), ("ridge", Ridge(alpha=alfa))])


def walk_forward_ridge(X: np.ndarray, v: np.ndarray, bloklar: list[Blok], alfalar=ayarlar.HABER_RIDGE_ALFA
                       ) -> tuple[np.ndarray, list[dict]]:
    """Her blokta alfa, eğitim içi ileriye doğru katlarda en düşük ortalama MSE ile seçilir."""
    cikti, secim = np.full(len(X), np.nan), []
    for b in bloklar:
        Xe, ve = X[: b.egitim_son + 1], v[: b.egitim_son + 1]
        if np.isnan(ve).any():
            raise ValueError("eğitimde etiketsiz gün")
        skor = []
        for a in alfalar:
            mse = [np.mean((ridge_hatti(a).fit(Xe[: es + 1], ve[: es + 1]).predict(Xe[dv]) - ve[dv]) ** 2)
                   for es, dv in ic_katlar(len(Xe))]
            skor.append(np.mean(mse))
        a = alfalar[int(np.argmin(skor))]
        T = slice(b.test_bas, b.test_son + 1)
        cikti[T] = ridge_hatti(a).fit(Xe, ve).predict(X[T])
        secim.append({"blok": b.no, "alfa": a, "ic_mse": float(min(skor))})
    return cikti, secim


def walk_forward_ols(X: np.ndarray, v: np.ndarray, bloklar: list[Blok]) -> np.ndarray:
    cikti = np.full(len(X), np.nan)
    for b in bloklar:
        T = slice(b.test_bas, b.test_son + 1)
        cikti[T] = LinearRegression().fit(X[: b.egitim_son + 1], v[: b.egitim_son + 1]).predict(X[T])
    return cikti


# ---------------------------------------------------------------------------------------------- derin

def _dl_is(tur: str, gorev: str, X_es: np.ndarray, X_tam: np.ndarray, hedef: np.ndarray, alt: np.ndarray,
           dogrulama: np.ndarray, tam: np.ndarray, test: np.ndarray, tohum: int, en_fazla_epok: int):
    torch.set_num_threads(1)
    torch.manual_seed(tohum)
    model = derin_haber.kur(tur, X_es.shape[2])
    E = derin_haber.egit(model, X_es, hedef, alt, en_fazla_epok, tohum, gorev, dogrulama=dogrulama)
    torch.manual_seed(tohum)
    model = derin_haber.kur(tur, X_tam.shape[2])
    derin_haber.egit(model, X_tam, hedef, tam, max(E, 3), tohum, gorev)
    p, alfa = derin_haber.tahmin(model, X_tam, test, gorev, derin_haber.hedef_olcegi(gorev, hedef, tam))
    return p, alfa, E


def dl_blok(d: Veri, blok: Blok, paralel: Parallel, modeller=tuple(DL_TANIMLARI),
            tohumlar=ayarlar.DL_TOHUMLAR, en_fazla_epok: int = ayarlar.EN_FAZLA_EPOK):
    tam = np.arange(blok.egitim_son + 1)
    dogrulama_bas = int(len(tam) * (1 - ayarlar.ERKEN_DURDURMA_PAYI))
    dogrulama = np.arange(dogrulama_bas, len(tam))
    alt = np.arange(dogrulama_bas - BOSLUK)
    test = np.arange(blok.test_bas, blok.test_son + 1)
    girdiler = {}
    for ad in modeller:
        kume = DL_TANIMLARI[ad][2]
        if kume not in girdiler:
            M = d.tam[sutunlar(kume)].to_numpy(float)
            girdiler[kume] = (derin_haber.diziler(M, d.konum, alt), derin_haber.diziler(M, d.konum, tam))
    isler = []
    for ad in modeller:
        hedef_ad, tur, kume = DL_TANIMLARI[ad]
        hedef, gorev = (d.y, "ikili") if hedef_ad == "kriz" else (d.v, "regresyon")
        if np.isnan(hedef[tam]).any():
            raise ValueError("eğitimde etiketsiz gün")
        for t in tohumlar:
            isler.append((ad, t, delayed(_dl_is)(tur, gorev, *girdiler[kume], hedef, alt, dogrulama, tam, test, t,
                                                 en_fazla_epok)))
    sonuc = paralel(j for *_, j in isler)
    tahmin, alfa, epok = {}, {}, []
    for ad in modeller:
        s = [r for (a, _, _), r in zip(isler, sonuc) if a == ad]
        tahmin[ad] = np.mean([r[0] for r in s], axis=0)
        if s[0][1] is not None:
            alfa[ad] = np.mean([r[1] for r in s], axis=0)        # (test günü, L)
        epok += [{"blok": blok.no, "model": ad, "tohum": t, "epok": r[2]}
                 for (a, t, _), r in zip(isler, sonuc) if a == ad]
    return tahmin, alfa, epok


# ---------------------------------------------------------------------------------------------- çalıştır

@dataclass
class HaberSonucu:
    tahmin: pd.DataFrame                       # tarih × [blok, y, v, tüm modeller]
    epoklar: pd.DataFrame
    alfa: dict[str, np.ndarray]                # Transformer → (test günü, L) havuzlama ağırlıkları
    ridge_secim: dict[str, pd.DataFrame]
    parametreler: dict[str, int]
    sure: float
    bloklar: list[Blok] = field(default_factory=list)


def calistir(kayit: Callable[[str], None] = print, d: Veri | None = None, n_jobs: int = -1,
             tohumlar=ayarlar.DL_TOHUMLAR, en_fazla_epok: int = ayarlar.EN_FAZLA_EPOK) -> HaberSonucu:
    t0 = time.perf_counter()
    d = d or veri()
    bloklar = walk_forward_bloklari(d.tarih)
    for b in bloklar:
        if not (d.kayitli["blok"].iloc[b.test_bas: b.test_son + 1] == b.no).all():
            raise ValueError(f"blok {b.no}: kaydedilen tahminlerin bölünmesi farklı")
    test = (d.kayitli["blok"] >= 0).to_numpy()
    sonuc = pd.DataFrame({"blok": d.kayitli["blok"], "y": d.y, "v": d.v,
                          "M1a": d.kayitli["M1a"], "D3a": d.kayitli["D3a"]}, index=d.tarih)
    ornek = d.tam.iloc[d.konum]

    tanim = ModelTanimi("KH", ETIKET["KH"], "tum", "en", EN_IZGARA)
    with Parallel(n_jobs=n_jobs) as paralel:
        sonuc["KH"] = walk_forward(tanim, ornek[sutunlar("klasik+haber")].to_numpy(float), d.y, bloklar,
                                   paralel).olasilik
        kayit(f"  KH bitti ({time.perf_counter() - t0:.0f} sn)")
        sonuc["O0"] = walk_forward_ols(ornek[HAR].to_numpy(float), d.v, bloklar)
        ridge_secim = {}
        for ad, kume in (("OHa", "har+klasik"), ("OH", "har+klasik+haber")):
            sonuc[ad], s = walk_forward_ridge(ornek[sutunlar(kume)].to_numpy(float), d.v, bloklar)
            ridge_secim[ad] = pd.DataFrame(s)
        kayit(f"  doğrusal oynaklık modelleri bitti ({time.perf_counter() - t0:.0f} sn)")

        for ad in DL_TANIMLARI:
            sonuc[ad] = np.nan
        alfa_parca: dict[str, list] = {}
        epoklar = []
        for b in bloklar:
            tb = time.perf_counter()
            tahmin, alfa, epok = dl_blok(d, b, paralel, tohumlar=tohumlar, en_fazla_epok=en_fazla_epok)
            for ad, p in tahmin.items():
                sonuc.iloc[b.test_bas: b.test_son + 1, sonuc.columns.get_loc(ad)] = p
            for ad, a in alfa.items():
                alfa_parca.setdefault(ad, []).append(a)
            epoklar += epok
            med = pd.DataFrame(epok).groupby("model")["epok"].median().to_dict()
            kayit(f"  blok {b.no + 1:2d}/{len(bloklar)}: {time.perf_counter() - tb:.0f} sn, medyan epok {med}")
    if sonuc.loc[test, [*KRIZ_MODELLERI, *OYNAKLIK_MODELLERI]].isna().any().any():
        raise RuntimeError("test günlerinde tahmini eksik model var")
    F = {k: len(sutunlar(k)) for k in {v[2] for v in DL_TANIMLARI.values()}}
    parametreler = {ad: derin_haber.parametre_sayisi(derin_haber.kur(tur, F[k]))
                    for ad, (_, tur, k) in DL_TANIMLARI.items()}
    sonuc.index.name = "tarih"
    return HaberSonucu(sonuc, pd.DataFrame(epoklar), {ad: np.concatenate(a) for ad, a in alfa_parca.items()},
                       ridge_secim, parametreler, time.perf_counter() - t0, bloklar)

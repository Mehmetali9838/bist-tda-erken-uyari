r"""8. adım C: iki rejimli Markov değişimli model, sabit ya da ortak değişkene bağlı geçiş olasılıklarıyla.

Model (Hamilton 1989; zamanla değişen geçiş olasılıkları Diebold, Lee & Weinbach 1994):
    r_t | S_t = k ~ N(μ_k, σ²_k),   k ∈ {0, 1}
    P(S_t = 0 | S_{t−1} = i) = 1 / (1 + exp(−(a_i + b_i·z_{t−1})))
Hamilton filtresi her gün iki olasılık üretir:
    öngörü    π_{t|t−1} = P(S_t | F_{t−1})     (yalnız dünkü bilgi; log skor bununla)
    filtre    π_{t|t}   ∝ π_{t|t−1} ⊙ φ(r_t; μ, σ²)   (bugünün getirisi de görüldükten sonra; kriz skoru)
Bir gün sonrası öngörü yoğunluğu iki normalin karışımıdır: p(r_t | F_{t−1}) = Σ_k π_{t|t−1,k} φ(r_t; μ_k, σ²_k).

z_{t−1}: TVTP satırı t, S_{t−1} → S_t geçişini yönetir; satıra z'nin bir gün gecikmiş değeri konur.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from . import ayarlar
from .dogrulama import walk_forward_bloklari

REJIM_MODELLERI = {"R0": "Markov, sabit geçiş", "R1": "Markov, geçiş ← 20 günlük oynaklık",
                   "R2": "Markov, geçiş ← topolojik gösterge"}


def gelecek_oynaklik(r: pd.Series, ufuk: int = ayarlar.UFUK) -> pd.Series:
    """v_t = log √((1/h) Σ_{k=1..h} r²_{t+k}); özellik seçiminin etiketi (yalnız eğitim günlerinde okunur)."""
    return (0.5 * np.log((r ** 2).rolling(ufuk).mean() + 1e-12)).shift(-ufuk)


def topolojik_sec(topo: pd.DataFrame, v: pd.Series, egitim: pd.Index) -> tuple[str, float]:
    """Eğitim günlerinde |Spearman(özellik_t, v_t)| en büyük topolojik özellik."""
    en_iyi, en_iyi_rho = None, -1.0
    vv = v.loc[egitim]
    for c in topo.columns:
        x = topo[c].loc[egitim]
        ok = x.notna() & vv.notna()
        if ok.sum() < 250 or x[ok].nunique() < 10:
            continue
        rho = abs(spearmanr(x[ok], vv[ok]).statistic)
        if np.isfinite(rho) and rho > en_iyi_rho:
            en_iyi, en_iyi_rho = c, float(rho)
    if en_iyi is None:
        raise ValueError("seçilebilir topolojik özellik yok")
    return en_iyi, en_iyi_rho


def _model(r: np.ndarray, z: np.ndarray | None) -> MarkovRegression:
    tvtp = None if z is None else np.column_stack([np.ones(len(r)), z])
    return MarkovRegression(r, k_regimes=2, switching_variance=True, exog_tvtp=tvtp)


def kestir(r: np.ndarray, z: np.ndarray | None, tohum: int, arama: int = ayarlar.REJIM_ARAMA) -> np.ndarray:
    np.random.seed(tohum)   # statsmodels rastgele başlangıçları küresel üreteçten çeker
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(_model(r, z).fit(search_reps=arama, disp=False).params)


@dataclass
class RejimFiltresi:
    ongoru: np.ndarray       # (T, 2) π_{t|t−1}
    filtre: np.ndarray       # (T, 2) π_{t|t}
    mu: np.ndarray           # (2,)
    s2: np.ndarray           # (2,)
    gergin: int              # σ² büyük rejimin indeksi


def filtrele(r: np.ndarray, z: np.ndarray | None, params: np.ndarray) -> RejimFiltresi:
    m = _model(r, z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sonuc = m.filter(params)
    ad = m.param_names
    mu = np.array([params[ad.index(f"const[{k}]")] for k in range(2)])
    s2 = np.array([params[ad.index(f"sigma2[{k}]")] for k in range(2)])
    kirp = lambda p: np.clip(np.asarray(p), 0.0, 1.0)   # noqa: E731  (1 + 4e-16 gibi yuvarlama artıkları)
    return RejimFiltresi(kirp(sonuc.predicted_marginal_probabilities), kirp(sonuc.filtered_marginal_probabilities),
                         mu, s2, int(np.argmax(s2)))


def log_skor(r: np.ndarray, f: RejimFiltresi) -> np.ndarray:
    yog = np.exp(-0.5 * (r[:, None] - f.mu[None]) ** 2 / f.s2[None]) / np.sqrt(2 * np.pi * f.s2[None])
    return np.log((f.ongoru * yog).sum(axis=1))


@dataclass
class RejimSonucu:
    tablo: pd.DataFrame                       # test günleri: r, blok, LS_Rk, gergin_Rk
    bloklar: list = field(default_factory=list)   # blok başına seçim ve parametreler


def veri(getiri: pd.DataFrame, topo: pd.DataFrame, klasik_ov: pd.Series | None = None
         ) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """Ortak takvim: tüm ortak değişkenlerin dolu olduğu ilk günden itibaren (üç model aynı örneklemde)."""
    r = getiri[ayarlar.RISK_ANA].dropna() * 100
    ov = np.log(r.rolling(20).std()) if klasik_ov is None else klasik_ov
    topo = topo.reindex(r.index)
    tam = topo.notna().all(axis=1) & ov.notna()
    bas = tam[tam].index[0]
    r = r.loc[bas:]
    return r, topo.loc[bas:], ov.loc[bas:]


def _olcekli_gecikmeli(x: pd.Series, egitim_son: int) -> np.ndarray:
    e = x.iloc[: egitim_son + 1]
    z = ((x - e.mean()) / e.std()).shift(1)
    return z.fillna(0.0).to_numpy(float)       # ilk gün: gecikmeli değer yok → ortalama (0)


def calistir(r: pd.Series, topo: pd.DataFrame, ov: pd.Series, kayit=print) -> RejimSonucu:
    bloklar = walk_forward_bloklari(r.index)
    v = gelecek_oynaklik(r)
    x = r.to_numpy(float)
    test0 = bloklar[0].test_bas
    tablo = pd.DataFrame(index=r.index[test0:])
    tablo["r"] = x[test0:]
    tablo["blok"] = -1
    for k in REJIM_MODELLERI:
        tablo[f"LS_{k}"] = np.nan
        tablo[f"gergin_{k}"] = np.nan
    kayitlar = []
    for b in bloklar:
        egitim_idx = r.index[: b.egitim_son + 1]
        secilen, rho = topolojik_sec(topo, v, egitim_idx)
        z = {"R0": None, "R1": _olcekli_gecikmeli(ov, b.egitim_son),
             "R2": _olcekli_gecikmeli(topo[secilen], b.egitim_son)}
        T = slice(b.test_bas - test0, b.test_son - test0 + 1)
        tablo.iloc[T, tablo.columns.get_loc("blok")] = b.no
        kayit_b = {"blok": b.no, "test_bas": r.index[b.test_bas], "R2_ozellik": secilen, "R2_rho": rho}
        for k, zk in z.items():
            ze = None if zk is None else zk[: b.egitim_son + 1]
            prm = kestir(x[: b.egitim_son + 1], ze, ayarlar.TOHUM + b.no)
            f = filtrele(x[: b.test_son + 1], None if zk is None else zk[: b.test_son + 1], prm)
            ls = log_skor(x[: b.test_son + 1], f)
            tablo.iloc[T, tablo.columns.get_loc(f"LS_{k}")] = ls[b.test_bas: b.test_son + 1]
            tablo.iloc[T, tablo.columns.get_loc(f"gergin_{k}")] = f.filtre[b.test_bas: b.test_son + 1, f.gergin]
            sakin = 1 - f.gergin
            kayit_b.update({f"{k}_sigma_sakin": float(np.sqrt(f.s2[sakin])),
                            f"{k}_sigma_gergin": float(np.sqrt(f.s2[f.gergin]))})
            if zk is not None:
                ad = _model(x[:10], np.zeros(10)).param_names
                # gergin rejimde kalma olasılığının z'ye duyarlılığı: P(S_t = gergin | S_{t−1} = gergin)
                b_kal = prm[ad.index(f"p[{f.gergin}->0].tvtp1")]
                kayit_b[f"{k}_b_gergin"] = float(-b_kal if f.gergin == 1 else b_kal)
        kayitlar.append(kayit_b)
        kayit(f"  blok {b.no + 1:2d}/{len(bloklar)}: R2 özelliği {secilen} (|ρ|={rho:.2f})")
    return RejimSonucu(tablo, kayitlar)

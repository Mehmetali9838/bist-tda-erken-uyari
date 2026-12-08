r"""8. adım A: bir gün sonrası VaR — tarihsel simülasyon, GJR-GARCH-t, FHS ve uyarlanabilir konformal FHS.

Zaman kuralı: i günü için VaR_i, i−1 kapanışında bilinen bilgiyle hesaplanır ve r_i ile karşılaştırılır.
GARCH'ın koşullu oynaklığı σ_i yalnız r_{i−1}, r_{i−2}, … ile belirlenir; parametreler bloğun eğitim
penceresinde (test başlangıcından BOSLUK gün önce biter) kestirilip test bloğunda sabit tutulur.

Uyarlanabilir konformal çıkarım (ACI, Gibbs & Candès 2021)
----------------------------------------------------------
Hedef P(r_i < VaR_i) = α. Sabit α ile FHS, standart artıkların dağılımı değişirse (rejim değişimi)
sistematik olarak fazla/az aşım üretir. ACI kullanılan seviyeyi geri beslemeyle ayarlar:
    α_{i+1} = α_i + γ(α − e_i),   e_i = 1{r_i < VaR_i}.
Aşım olunca α düşer (VaR daha uzağa), aşım olmayınca yavaşça yükselir. Toplanırsa
    α_{T+1} − α_1 = γ Σ (α − e_i)  ⇒  |(1/T)Σ e_i − α| ≤ (max α_i − min α_i)/(γT) ≤ (1 + γ)/(γT),
yani uzun dönem aşım oranı, veri hangi dağılımdan gelirse gelsin α'ya yakınsar (yerel garanti değildir).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from scipy.special import xlogy
from scipy.stats import chi2
from scipy.stats import t as student_t

from . import ayarlar
from .dogrulama import Blok, walk_forward_bloklari

VAR_MODELLERI = {"V0": "Tarihsel simülasyon (250 gün)", "V1": "GJR-GARCH(1,1)-t",
                 "V2": "Filtrelenmiş tarihsel simülasyon", "V3": "Uyarlanabilir konformal FHS (ACI)"}


@dataclass
class GarchBlok:
    mu: float
    nu: float
    sigma: np.ndarray        # test günleri için σ_i (i−1'de bilinir)
    z: np.ndarray            # eğitim standart artıkları


def garch_blok(r: np.ndarray, blok: Blok) -> GarchBlok:
    """r: yüzde log getiri (NaN'sız). Eğitimde kestir, parametreyi sabitleyip test sonuna kadar filtrele."""
    egitim = r[: blok.egitim_son + 1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sonuc = arch_model(egitim, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fit(disp="off")
        prm = sonuc.params
        sabit = arch_model(r[: blok.test_son + 1], mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t").fix(prm)
    sigma_tum = np.asarray(sabit.conditional_volatility)
    mu, nu = float(prm["mu"]), float(prm["nu"])
    z = (egitim - mu) / np.asarray(sonuc.conditional_volatility)
    return GarchBlok(mu, nu, sigma_tum[blok.test_bas: blok.test_son + 1], z[np.isfinite(z)])


def t_nicelik(alfa: float, nu: float) -> float:
    """Birim varyanslı Student-t'nin α-niceliği."""
    return float(student_t.ppf(alfa, nu) * np.sqrt((nu - 2) / nu))


def t_log_yogunluk(x: np.ndarray, mu: float, sigma: np.ndarray, nu: float) -> np.ndarray:
    olcek = sigma * np.sqrt((nu - 2) / nu)
    return student_t.logpdf((x - mu) / olcek, nu) - np.log(olcek)


def aci(r: np.ndarray, mu: np.ndarray, sigma: np.ndarray, z_listesi: list[np.ndarray], blok_no: np.ndarray,
        alfa: float, gamma: float = ayarlar.ACI_GAMMA) -> tuple[np.ndarray, np.ndarray]:
    """Test günleri sırayla: VaR_i = μ + σ_i·Q̂_{clip(α_i)}(ẑ_blok), sonra α güncellenir.
    Dönüş: (VaR, kullanılan α_i)."""
    a = alfa
    var, seviye = np.empty(len(r)), np.empty(len(r))
    for i in range(len(r)):
        seviye[i] = a
        var[i] = mu[i] + sigma[i] * np.quantile(z_listesi[blok_no[i]], min(max(a, 0.0), 1.0))
        a += gamma * (alfa - float(r[i] < var[i]))
    return var, seviye


def var_tahminleri(r: pd.Series, alfalar=ayarlar.RISK_ALFALAR) -> pd.DataFrame:
    """Tek varlık. Sütunlar: r, blok, sigma, mu, nu, logskor_garch ve her (model, α) için VaR."""
    r = r.dropna()
    x = r.to_numpy(float)
    bloklar = walk_forward_bloklari(r.index)
    test = np.arange(bloklar[0].test_bas, len(x))
    df = pd.DataFrame(index=r.index[test])
    df["r"] = x[test]
    blok_no = np.empty(len(test), int)
    mu, sigma, nu = np.empty(len(test)), np.empty(len(test)), np.empty(len(test))
    z_listesi = []
    for b in bloklar:
        g = garch_blok(x, b)
        k = slice(b.test_bas - test[0], b.test_son - test[0] + 1)
        blok_no[k], mu[k], sigma[k], nu[k] = b.no, g.mu, g.sigma, g.nu
        z_listesi.append(g.z)
    df["blok"], df["mu"], df["sigma"], df["nu"] = blok_no, mu, sigma, nu
    df["logskor_garch"] = [float(t_log_yogunluk(np.array([ri]), m, np.array([s]), n)[0])
                           for ri, m, s, n in zip(df["r"], mu, sigma, nu)]
    hs = pd.Series(x).shift(1).rolling(ayarlar.RISK_HS_PENCERE)
    for a in alfalar:
        df[f"V0_{a}"] = hs.quantile(a).to_numpy()[test]
        df[f"V1_{a}"] = mu + sigma * np.array([t_nicelik(a, n) for n in nu])
        df[f"V2_{a}"] = mu + sigma * np.array([np.quantile(z_listesi[k], a) for k in blok_no])
        df[f"V3_{a}"], df[f"alfa_t_{a}"] = aci(df["r"].to_numpy(), mu, sigma, z_listesi, blok_no, a)
    return df


# ------------------------------------------------------------------------------------------- geriye dönük test

def pinball(r: np.ndarray, q: np.ndarray, alfa: float) -> np.ndarray:
    """ρ_α(r − q) = (α − 1{r < q})(r − q) ≥ 0; α-niceliği için tutarlı (proper) kayıp."""
    return (alfa - (r < q)) * (r - q)


def kupiec(e: np.ndarray, alfa: float) -> dict[str, float]:
    """Koşulsuz kapsama: H0 P(e=1) = α. LR_uc ~ χ²(1)."""
    T, x = len(e), int(e.sum())
    pi = x / T
    lr = -2 * ((T - x) * np.log(1 - alfa) + x * np.log(alfa) - xlogy(T - x, 1 - pi) - xlogy(x, pi))
    return {"isabet": pi, "lr_uc": float(lr), "p_uc": float(chi2.sf(lr, 1))}


def christoffersen(e: np.ndarray, alfa: float) -> dict[str, float]:
    """Bağımsızlık (birinci mertebe Markov) + koşullu kapsama: LR_cc = LR_uc + LR_ind ~ χ²(2)."""
    e = np.asarray(e, int)
    a, b = e[:-1], e[1:]
    n00, n01 = int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    n10, n11 = int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())
    p01 = n01 / max(n00 + n01, 1)
    p11 = n11 / max(n10 + n11, 1)
    p = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    ll0 = xlogy(n00 + n10, 1 - p) + xlogy(n01 + n11, p)
    ll1 = xlogy(n00, 1 - p01) + xlogy(n01, p01) + xlogy(n10, 1 - p11) + xlogy(n11, p11)
    lr_ind = float(-2 * (ll0 - ll1))
    uc = kupiec(e, alfa)
    lr_cc = uc["lr_uc"] + lr_ind
    return {"lr_ind": lr_ind, "p_ind": float(chi2.sf(lr_ind, 1)), "lr_cc": lr_cc, "p_cc": float(chi2.sf(lr_cc, 2)),
            "ardisik_asim": n11}

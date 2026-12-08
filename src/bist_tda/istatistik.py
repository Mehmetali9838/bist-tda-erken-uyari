r"""Değerlendirme istatistikleri: AUC, DeLong testi ve blok bootstrap.

AUC = P(s⁺ > s⁻) (Mann–Whitney): rastgele bir kriz gününün skoru, rastgele bir sakin günün
skorundan büyük olma olasılığı; eşitlikler 1/2 sayılır.

DeLong vd. (1988): aynı gözlemler üzerinde iki AUC'nin farkının varyansı, "yapı bileşenleri"
V10_i = (1/n) Σ_j ψ(x_i, y_j) (her pozitif için) ve V01_j = (1/m) Σ_i ψ(x_i, y_j) (her negatif için)
üzerinden hesaplanır: Var(Â1 − Â2) = (S10_11 + S10_22 − 2 S10_12)/m + (S01_11 + S01_22 − 2 S01_12)/n.
Varsayımı gözlemlerin BAĞIMSIZ olmasıdır. Bizim test günlerimiz bağımsız değil (ardışık etiketler 19
gün örtüşür, krizler kümelenir), bu yüzden DeLong p-değerleri fazla iyimserdir. Tamamlayıcı olarak
dairesel blok bootstrap kullanırız: zaman serisini L günlük bloklar halinde yeniden örnekleyerek
bağımlılığı blok içinde korur.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import average_precision_score, brier_score_loss


def auc(y: np.ndarray, s: np.ndarray) -> float:
    """Sıra tabanlı (Mann–Whitney) ROC-AUC; eşitlikler ortalama sırayla."""
    y = np.asarray(y, bool)
    m, n = y.sum(), (~y).sum()
    if m == 0 or n == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - m * (m + 1) / 2) / (m * n))


def _yapi_bilesenleri(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    poz, neg = s[y], s[~y]
    psi = (poz[:, None] > neg[None, :]) + 0.5 * (poz[:, None] == neg[None, :])
    return psi.mean(axis=1), psi.mean(axis=0)  # V10 (m,), V01 (n,)


def delong(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict[str, float]:
    """İki korelasyonlu AUC için DeLong testi (iki yönlü)."""
    y = np.asarray(y, bool)
    v10_1, v01_1 = _yapi_bilesenleri(y, np.asarray(s1, float))
    v10_2, v01_2 = _yapi_bilesenleri(y, np.asarray(s2, float))
    m, n = len(v10_1), len(v01_1)
    s10 = np.cov(np.vstack([v10_1, v10_2]))
    s01 = np.cov(np.vstack([v01_1, v01_2]))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    a1, a2 = v10_1.mean(), v10_2.mean()
    se = float(np.sqrt(max(var, 0.0)))
    z = (a1 - a2) / se if se > 0 else np.nan
    return {"auc1": float(a1), "auc2": float(a2), "fark": float(a1 - a2), "se": se,
            "z": float(z), "p": float(2 * norm.sf(abs(z))) if np.isfinite(z) else np.nan}


def delong_se(y: np.ndarray, s: np.ndarray) -> float:
    """Tek AUC'nin DeLong standart hatası."""
    v10, v01 = _yapi_bilesenleri(np.asarray(y, bool), np.asarray(s, float))
    return float(np.sqrt(v10.var(ddof=1) / len(v10) + v01.var(ddof=1) / len(v01)))


def dairesel_blok_indeksleri(n: int, blok: int, rng: np.random.Generator) -> np.ndarray:
    baslar = rng.integers(0, n, size=int(np.ceil(n / blok)))
    return ((baslar[:, None] + np.arange(blok)[None, :]) % n).ravel()[:n]


def blok_bootstrap_fark(y: np.ndarray, s1: np.ndarray, s2: np.ndarray, blok: int, tekrar: int,
                        tohum: int) -> dict[str, float]:
    """AUC1 − AUC2 için dairesel blok bootstrap: %95 yüzdelik aralığı ve iki yönlü p."""
    y, s1, s2 = np.asarray(y, bool), np.asarray(s1, float), np.asarray(s2, float)
    rng = np.random.default_rng(tohum)
    farklar = []
    for _ in range(tekrar):
        i = dairesel_blok_indeksleri(len(y), blok, rng)
        a1, a2 = auc(y[i], s1[i]), auc(y[i], s2[i])
        if np.isfinite(a1) and np.isfinite(a2):
            farklar.append(a1 - a2)
    f = np.asarray(farklar)
    return {"alt": float(np.percentile(f, 2.5)), "ust": float(np.percentile(f, 97.5)),
            "p": float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))), "gecerli": len(f)}


def blok_bootstrap_auc(y: np.ndarray, s: np.ndarray, blok: int, tekrar: int, tohum: int) -> dict[str, float]:
    """Tek AUC için dairesel blok bootstrap: %95 yüzdelik aralığı ve H0: AUC = 0,5 için iki yönlü p."""
    y, s = np.asarray(y, bool), np.asarray(s, float)
    rng = np.random.default_rng(tohum)
    degerler = []
    for _ in range(tekrar):
        i = dairesel_blok_indeksleri(len(y), blok, rng)
        a = auc(y[i], s[i])
        if np.isfinite(a):
            degerler.append(a)
    f = np.asarray(degerler)
    return {"alt": float(np.percentile(f, 2.5)), "ust": float(np.percentile(f, 97.5)),
            "p": float(min(1.0, 2 * min((f <= 0.5).mean(), (f >= 0.5).mean()))), "gecerli": len(f)}


def blok_bootstrap_mse_fark(v: np.ndarray, a: np.ndarray, b: np.ndarray, blok: int, tekrar: int,
                            tohum: int) -> dict[str, float]:
    """ΔMSE = MSE_b − MSE_a (pozitif: a daha iyi) için dairesel blok bootstrap; H0: ΔMSE = 0."""
    v, a, b = (np.asarray(x, float) for x in (v, a, b))
    kayip = (v - b) ** 2 - (v - a) ** 2                    # günlük kayıp farkı d_t
    rng = np.random.default_rng(tohum)
    f = np.array([kayip[dairesel_blok_indeksleri(len(v), blok, rng)].mean() for _ in range(tekrar)])
    return {"fark": float(kayip.mean()), "alt": float(np.percentile(f, 2.5)), "ust": float(np.percentile(f, 97.5)),
            "p": float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))), "gecerli": len(f)}


def blok_bootstrap_ortalama(d: np.ndarray, blok: int, tekrar: int, tohum: int) -> dict[str, float]:
    """Günlük fark serisi d_t'nin ortalaması için dairesel blok bootstrap; H0: E[d] = 0 (Diebold–Mariano
    tarzı, bağımlılık bloklarla korunur)."""
    d = np.asarray(d, float)
    rng = np.random.default_rng(tohum)
    f = np.array([d[dairesel_blok_indeksleri(len(d), blok, rng)].mean() for _ in range(tekrar)])
    return {"fark": float(d.mean()), "alt": float(np.percentile(f, 2.5)), "ust": float(np.percentile(f, 97.5)),
            "p": float(min(1.0, 2 * min((f <= 0).mean(), (f >= 0).mean()))), "gecerli": len(f)}


def holm(p: dict[str, float]) -> dict[str, float]:
    """Holm–Bonferroni: küçükten büyüğe sıralı p_(i) → max_{j≤i} min(1, (m − j + 1)·p_(j))."""
    sirali = sorted(p, key=p.get)
    m, en_buyuk, sonuc = len(sirali), 0.0, {}
    for i, ad in enumerate(sirali):
        en_buyuk = max(en_buyuk, min(1.0, (m - i) * p[ad]))
        sonuc[ad] = en_buyuk
    return sonuc


def metrikler(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, int)
    return {"n": len(y), "pozitif": int(y.sum()), "roc_auc": auc(y, p),
            "pr_auc": float(average_precision_score(y, p)), "brier": float(brier_score_loss(y, p))}

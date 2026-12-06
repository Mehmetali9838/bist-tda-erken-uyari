r"""Persistent homology çekirdeği: Vietoris–Rips diyagramları, özetleri ve Wasserstein uzaklığı.

Gösterim: bir diyagram, (doğum b_i, ölüm d_i) çiftlerinden oluşan bir çoklu kümedir; ömür
ℓ_i = d_i − b_i. Hesaplamayı ripser yapar (Vietoris–Rips filtrasyonu, Z/2 katsayıları).

Özetlerin matematiği
--------------------
* Toplam kalıcılık  Σ ℓ_i. Betti eğrisinin integraline eşittir: ∫ β(ε) dε = Σ ℓ_i.
* Persistence landscape (Bubenik 2015): her çubuk bir "çadır" fonksiyonu verir,
  Λ_i(t) = max(0, min(t − b_i, d_i − t)); λ_k(t) = t noktasındaki k'inci en büyük çadır değeri.
  Gidea ve Katz (2018) tüm katmanların L^p normunu kullanır: ‖λ‖_p^p = Σ_k ∫ λ_k(t)^p dt.
  Her t'de λ_1(t) ≥ λ_2(t) ≥ … yalnızca Λ_i(t) değerlerinin SIRALANMIŞ halidir, toplam sıralamadan
  bağımsızdır: Σ_k λ_k(t)^p = Σ_i Λ_i(t)^p. Tek bir çadırın integrali (yükseklik ℓ/2 üçgen)
  2 ∫_0^{ℓ/2} s^p ds = 2 (ℓ/2)^{p+1} / (p+1). Dolayısıyla KAPALI FORM:

      ‖λ‖_p = ( Σ_i 2 (ℓ_i/2)^{p+1} / (p+1) )^{1/p}     →  ‖λ‖_1 = Σ ℓ_i² / 4

  Yani bu normlar ömürlerin kuvvet toplamlarıdır ve ölçekle birlikte büyür (oynaklık artınca
  noktalar açılır, ömürler uzar). Bu, 2. adım raporundaki "topoloji = oynaklık mı?" sorusunun nedeni.
* Kalıcı entropi (Rucco vd. 2016): p_i = ℓ_i / Σ ℓ_j, E = −Σ p_i ln p_i. Ölçekten BAĞIMSIZDIR:
  tüm ömürleri c ile çarpmak E'yi değiştirmez. Ömürler eşitse büyük, tek çubuk baskınsa küçüktür.
* Betti eğrisi β_k(ε) = #{i : b_i ≤ ε < d_i}; özet olarak en büyük değeri (aynı anda yaşayan en
  fazla döngü sayısı) tam olarak, ızgarasız hesaplanır.

Wasserstein uzaklığı
---------------------
W_p(A, B) = ( inf_γ Σ_{x∈A} ‖x − γ(x)‖_∞^p )^{1/p}; γ, A'yı B'ye eşler ve her nokta köşegene de
eşlenebilir (köşegene L∞ uzaklığı ℓ/2). Bu, (|A|+|B|)×(|A|+|B|) boyutlu bir atama problemidir;
Macar algoritmasıyla (``scipy.optimize.linear_sum_assignment``) tam olarak çözülür.
"""

from __future__ import annotations

import numpy as np
from ripser import ripser
from scipy.optimize import linear_sum_assignment

BOS = np.empty((0, 2))


def diyagramlar(X: np.ndarray | None = None, D: np.ndarray | None = None,
                maxdim: int = 1) -> list[np.ndarray]:
    """Vietoris–Rips filtrasyonunun H0..H_maxdim diyagramları.

    ``X``: nokta bulutu (n × d, Öklid uzaklığı) ya da ``D``: hazır uzaklık matrisi (n × n).
    H0'daki tek sonsuz çubuk (her şeyin sonunda birleştiği bileşen) bilgi taşımaz ve atılır;
    sıfır ömürlü çubuklar da atılır.
    """
    if (X is None) == (D is None):
        raise ValueError("X ya da D'den tam olarak biri verilmeli")
    sonuc = ripser(D, distance_matrix=True, maxdim=maxdim) if D is not None \
        else ripser(np.asarray(X, float), maxdim=maxdim)
    cikti = []
    for dgm in sonuc["dgms"]:
        dgm = np.asarray(dgm, float)
        dgm = dgm[np.isfinite(dgm[:, 1]) & (dgm[:, 1] > dgm[:, 0])]
        cikti.append(dgm if len(dgm) else BOS.copy())
    return cikti


def omurler(dgm: np.ndarray) -> np.ndarray:
    return dgm[:, 1] - dgm[:, 0]


def landscape_normu(dgm: np.ndarray, p: float) -> float:
    """Tüm katmanların L^p normu, kapalı form (modül açıklamasına bakın)."""
    ell = omurler(dgm)
    return float((2 * (ell / 2) ** (p + 1) / (p + 1)).sum() ** (1 / p))


def kalici_entropi(dgm: np.ndarray) -> float:
    ell = omurler(dgm)
    if len(ell) == 0:
        return 0.0
    p = ell / ell.sum()
    return float(-(p * np.log(p)).sum())


def betti_egrisi(dgm: np.ndarray, izgara: np.ndarray) -> np.ndarray:
    """β(ε) = #{i : b_i ≤ ε < d_i}, verilen ε ızgarasında."""
    e = np.asarray(izgara, float)[:, None]
    return ((dgm[:, 0] <= e) & (e < dgm[:, 1])).sum(axis=1)


def betti_maks(dgm: np.ndarray) -> int:
    """max_ε β(ε), tam: olayları sırala (doğum +1, ölüm −1; [b, d) aralığı olduğu için eşit
    zamanda önce ölümler işlenir) ve kümülatif toplamın en büyüğünü al."""
    if len(dgm) == 0:
        return 0
    zaman = np.r_[dgm[:, 0], dgm[:, 1]]
    adim = np.r_[np.ones(len(dgm)), -np.ones(len(dgm))]
    sira = np.lexsort((adim, zaman))  # önce zamana, eşitlikte −1 (ölüm) önce
    return int(np.cumsum(adim[sira]).max())


def ozet(dgm: np.ndarray, onek: str, sayim: bool = True) -> dict[str, float]:
    """Bir diyagramın sayısal özetleri. ``sayim=False``: sabit olan sayımları atla (ör. n noktalı
    bulutun H0'ında her zaman n−1 çubuk vardır)."""
    ell = omurler(dgm)
    o = {
        f"{onek}_toplam": float(ell.sum()),
        f"{onek}_maks": float(ell.max()) if len(ell) else 0.0,
        f"{onek}_L1": landscape_normu(dgm, 1),
        f"{onek}_L2": landscape_normu(dgm, 2),
        f"{onek}_entropi": kalici_entropi(dgm),
    }
    if sayim:
        o[f"{onek}_sayi"] = float(len(dgm))
        o[f"{onek}_betti_maks"] = float(betti_maks(dgm))
    return o


def wasserstein(A: np.ndarray, B: np.ndarray, p: float = 2, zemin: float = np.inf) -> float:
    """Persistence diyagramları arasında p-Wasserstein uzaklığı.

    ``zemin``: noktalar arası zemin metriği. ``np.inf`` (L∞, klasik tanım ve GUDHI varsayılanı):
    köşegene uzaklık ℓ/2. ``2`` (Öklid, persim'in kullandığı): köşegene uzaklık ℓ/√2.
    """
    n, m = len(A), len(B)
    if n == 0 and m == 0:
        return 0.0
    kosegen_carpani = 0.5 if np.isinf(zemin) else 2 ** (1 / zemin - 1)  # (1,1) normunun 1/‖(1,1)‖
    kosegen_a = (omurler(A) * kosegen_carpani) ** p
    kosegen_b = (omurler(B) * kosegen_carpani) ** p
    C = np.zeros((n + m, n + m))
    if n and m:
        db = np.abs(A[:, None, 0] - B[None, :, 0])
        dd = np.abs(A[:, None, 1] - B[None, :, 1])
        fark = np.maximum(db, dd) if np.isinf(zemin) else (db ** zemin + dd ** zemin) ** (1 / zemin)
        C[:n, :m] = fark ** p
    # A'nın i'nci noktası yalnızca "kendi" köşegen kopyasına gidebilir; diğerleri yasak (∞)
    C[:n, m:] = np.inf
    C[:n, m:][np.arange(n), np.arange(n)] = kosegen_a
    C[n:, :m] = np.inf
    C[n:, :m][np.arange(m), np.arange(m)] = kosegen_b
    # köşegen kopyası ↔ köşegen kopyası: maliyet 0 (C[n:, m:] zaten 0)
    satir, sutun = linear_sum_assignment(C)
    return float(C[satir, sutun].sum() ** (1 / p))


def takens(x: np.ndarray, boyut: int, gecikme: int) -> np.ndarray:
    """Gecikme gömmesi: x_t ↦ (x_t, x_{t−τ}, …, x_{t−(m−1)τ}). n − (m−1)τ nokta, R^m'de."""
    x = np.asarray(x, float)
    n = len(x) - (boyut - 1) * gecikme
    if n <= 0:
        raise ValueError("seri gömme için çok kısa")
    return np.column_stack([x[(boyut - 1 - k) * gecikme: (boyut - 1 - k) * gecikme + n]
                            for k in range(boyut)])


def korelasyon_uzakligi(R: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Getiri matrisi (gün × varlık) → (ρ, D), D_ij = sqrt(2(1 − ρ_ij)) (Mantegna 1999).

    D bir metriktir: standartlaştırılmış getiri vektörleri arasındaki Öklid uzaklığına orantılıdır.
    ρ=1 → 0, ρ=0 → √2, ρ=−1 → 2.
    """
    rho = np.corrcoef(np.asarray(R, float), rowvar=False)
    D = np.sqrt(np.clip(2 * (1 - rho), 0, None))
    np.fill_diagonal(D, 0.0)
    return rho, D

r"""Forman–Ricci eğriliği (karşılaştırma özelliği; Türkiye literatüründeki yaklaşım).

Ağ: düğümler sektörler; ρ_ij ≥ θ ise i–j arasında ağırlığı w_e = ρ_ij olan bir kenar var.
Ağırlıklı Forman–Ricci eğriliği (Forman 2003; ağlar için Sreejith vd. 2016), düğüm ağırlıkları 1:

    F(e = uv) = w_e ( 1/w_e + 1/w_e − Σ_{e'∋u, e'≠e} 1/√(w_e w_e') − Σ_{e'∋v, e'≠e} 1/√(w_e w_e') )
              = 2 − Σ_{e'∋u, e'≠e} √(w_e / w_e') − Σ_{e'∋v, e'≠e} √(w_e / w_e')

Ağırlıklar eşitse F(e) = 4 − deg(u) − deg(v) olur: kenarın uçları ne kadar çok başka kenara
bağlıysa eğrilik o kadar negatiftir. Kriz dönemlerinde korelasyonlar yükselir, ağ yoğunlaşır ve
ortalama eğrilik negatife kayar; Samal vd. (2021) bunu piyasa kırılganlığının göstergesi olarak
kullanır.

θ eşiği, analiz örnekleminden ÖNCEKİ dönemdeki (2013–2014) kayan pencere korelasyonlarının
medyanıdır; böylece "normal" bir dönemde ağ yaklaşık yarı yoğundur ve eşik gelecekten bilgi taşımaz.
"""

from __future__ import annotations

import numpy as np


def forman_ricci(rho: np.ndarray, esik: float) -> dict[str, float]:
    """Eşik ağının ortalama kenar eğriliği ve kenar yoğunluğu."""
    if esik <= 0:
        raise ValueError("eşik pozitif olmalı (ağırlıkların karekökü alınıyor)")
    n = len(rho)
    A = (rho >= esik) & ~np.eye(n, dtype=bool)
    W = np.where(A, rho, 0.0)
    kenarlar = np.argwhere(np.triu(A, 1))
    yogunluk = len(kenarlar) / (n * (n - 1) / 2)
    if not len(kenarlar):
        return {"forman_ort": np.nan, "forman_yogunluk": 0.0}
    egrilik = np.empty(len(kenarlar))
    for k, (u, v) in enumerate(kenarlar):
        w = W[u, v]
        komsu_u = W[u, A[u] & (np.arange(n) != v)]
        komsu_v = W[v, A[v] & (np.arange(n) != u)]
        egrilik[k] = 2 - np.sqrt(w / komsu_u).sum() - np.sqrt(w / komsu_v).sum()
    return {"forman_ort": float(egrilik.mean()), "forman_yogunluk": float(yogunluk)}

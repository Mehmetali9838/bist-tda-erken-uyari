r"""4. adım: diyagram temsilleri, küçük derin modeller ve eğitim döngüsü.

Persistence image (Adams vd. 2017)
----------------------------------
Diyagram (doğum b, ömür p) düzlemine taşınır. Her nokta, ömrüyle orantılı ağırlıkla w(p) = p/p_maks,
bir Gauss çekirdeği bırakır. Görüntü bunların toplamıdır:
    I(u, v) = Σ_i w(p_i) · exp(−(u − b_i)²/2σ_b² − (v − p_i)²/2σ_p²),
ve 20×20 ızgaranın hücre merkezlerinde değerlendirilir. Ağırlık, ömrü kısa (gürültü) noktaları bastırır.
Kararlıdır: diyagramdaki küçük değişiklik görüntüde küçük değişiklik yaratır.

PersLay (Carrière vd. 2020)
---------------------------
Diyagramı sabit bir ızgara yerine ÖĞRENİLEN bir temsile çevirir:
    PersLay(D) = Σ_{x∈D} w(x) · φ(x),   φ_k(x) = exp(−‖x − c_k‖² / 2σ_k²),  k = 1..K
c_k ve σ_k öğrenilir (persistence image'ın ızgarası yerine modelin seçtiği "nereye bakmalı" noktaları);
w(x) öğrenilen parçalı sabit bir ağırlık fonksiyonudur. Toplam, noktaların sırasından bağımsızdır
(permütasyon değişmezliği): diyagram bir küme olarak işlenir. Doldurma (padding) noktaları maskeyle
sıfırlanır.

Ölçekleme parametreleri (ızgara sınırları, dönüşümler) her blokta YALNIZCA o bloğun eğitim
günlerinden öğrenilir.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from . import ayarlar

# ---------------------------------------------------------------------------------------------
# Veri hazırlığı
# ---------------------------------------------------------------------------------------------


@dataclass
class HamGirdi:
    """Bloktan bağımsız ham girdiler (örneklem günleriyle hizalı)."""
    h0: np.ndarray       # (N, K0, 2): (doğum, ömür), sıfır dolgulu
    m0: np.ndarray       # (N, K0) maske
    h1: np.ndarray       # (N, K1, 2)
    m1: np.ndarray       # (N, K1)
    klasik: np.ndarray   # (T, F) tüm takvimde klasik özellikler (dizi kolu için)
    konum: np.ndarray    # (N,) örneklem gününün klasik tablodaki satırı


def doldurulmus(diyag: pd.DataFrame, tarihler: pd.DatetimeIndex, boyut: int) -> tuple[np.ndarray, np.ndarray]:
    """Uzun diyagram tablosundan (gün × nokta × (doğum, ömür)) dolgulu dizi ve maske."""
    alt = diyag[diyag["boyut"] == boyut]
    gruplar = {t: g for t, g in alt.groupby("tarih", observed=True)}
    en_fazla = max(1, max((len(g) for g in gruplar.values()), default=1))
    X = np.zeros((len(tarihler), en_fazla, 2), np.float32)
    M = np.zeros((len(tarihler), en_fazla), np.float32)
    for i, t in enumerate(tarihler):
        g = gruplar.get(t)
        if g is None:
            continue
        b, d = g["dogum"].to_numpy(), g["olum"].to_numpy()
        X[i, : len(g), 0], X[i, : len(g), 1] = b, d - b
        M[i, : len(g)] = 1
    return X, M


def ham_girdi(diyag: pd.DataFrame, tarihler: pd.DatetimeIndex, klasik: pd.DataFrame) -> HamGirdi:
    aile = diyag[diyag["aile"] == ayarlar.DL_DIYAGRAM_AILESI]
    h0, m0 = doldurulmus(aile, tarihler, 0)
    h1, m1 = doldurulmus(aile, tarihler, 1)
    konum = klasik.index.get_indexer(tarihler)
    if (konum < ayarlar.DL_DIZI_UZUNLUGU - 1).any() or (konum < 0).any():
        raise ValueError("dizi kolu için yeterli geçmiş yok")
    return HamGirdi(h0, m0, h1, m1, klasik.to_numpy(np.float64), konum)


@dataclass
class Olcek:
    dogum: float   # H1 doğumları için üst sınır
    omur0: float   # H0 ömürleri
    omur1: float   # H1 ömürleri
    goruntu: np.ndarray  # (2,) kanal ölçekleri


def _yuzdelik(x: np.ndarray, m: np.ndarray, q: float = 99) -> float:
    v = x[m > 0]
    return float(np.percentile(v, q)) if len(v) else 1.0


def persistence_image(nokta: np.ndarray, maske: np.ndarray, dogum_ust: float, omur_ust: float,
                      n: int = ayarlar.PI_COZUNURLUK, sigma_hucre: float = ayarlar.PI_SIGMA_HUCRE) -> np.ndarray:
    """(K, 2) dolgulu (doğum, ömür) noktaları → (n, n) görüntü; satırlar ömür, sütunlar doğum."""
    b, p, w = nokta[:, 0], nokta[:, 1], maske * np.clip(nokta[:, 1] / omur_ust, 0, 1)
    merkez_b = (np.arange(n) + 0.5) / n * dogum_ust
    merkez_p = (np.arange(n) + 0.5) / n * omur_ust
    sb, sp = sigma_hucre * dogum_ust / n, sigma_hucre * omur_ust / n
    gb = np.exp(-((merkez_b[None, :] - b[:, None]) ** 2) / (2 * sb ** 2))
    gp = np.exp(-((merkez_p[None, :] - p[:, None]) ** 2) / (2 * sp ** 2))
    return np.einsum("i,ip,ib->pb", w, gp, gb)


def olcek_ogren(ham: HamGirdi, egitim: np.ndarray) -> Olcek:
    dogum = _yuzdelik(ham.h1[egitim, :, 0], ham.m1[egitim])
    omur0 = _yuzdelik(ham.h0[egitim, :, 1], ham.m0[egitim])
    omur1 = _yuzdelik(ham.h1[egitim, :, 1], ham.m1[egitim])
    olcek = Olcek(max(dogum, 1e-6), max(omur0, 1e-6), max(omur1, 1e-6), np.ones(2))
    ornek = goruntuler(ham, olcek, egitim)
    olcek.goruntu = np.maximum(ornek.reshape(len(egitim), 2, -1).max(axis=2).mean(axis=0), 1e-6)
    return olcek


def goruntuler(ham: HamGirdi, olcek: Olcek, satirlar: np.ndarray | None = None) -> np.ndarray:
    satirlar = np.arange(len(ham.h0)) if satirlar is None else satirlar
    cikti = np.zeros((len(satirlar), 2, ayarlar.PI_COZUNURLUK, ayarlar.PI_COZUNURLUK), np.float32)
    for k, i in enumerate(satirlar):
        cikti[k, 0] = persistence_image(ham.h0[i], ham.m0[i], olcek.dogum, olcek.omur0)
        cikti[k, 1] = persistence_image(ham.h1[i], ham.m1[i], olcek.dogum, olcek.omur1)
    return cikti / olcek.goruntu[None, :, None, None].astype(np.float32)


def diziler(ham: HamGirdi, egitim: np.ndarray) -> np.ndarray:
    """Klasik özellikleri yalnız eğitim günleriyle öğrenilen normal-nicelik dönüşümünden geçirip
    her gün için son ``DL_DIZI_UZUNLUGU`` günün dizisini (N, L, F) üretir."""
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=ayarlar.TOHUM)
    qt.fit(ham.klasik[ham.konum[egitim]])
    Z = np.nan_to_num(qt.transform(ham.klasik), nan=0.0).astype(np.float32)  # NaN yalnız erken satırlarda
    L = ayarlar.DL_DIZI_UZUNLUGU
    pencere = sliding_window_view(Z, L, axis=0)            # (T−L+1, F, L)
    return np.ascontiguousarray(pencere[ham.konum - L + 1].transpose(0, 2, 1))  # (N, L, F); son satır = t


def blok_girdisi(ham: HamGirdi, egitim: np.ndarray) -> dict[str, np.ndarray]:
    """Bir eğitim kümesine göre ölçeklenmiş tüm model girdileri (tüm günler için)."""
    o = olcek_ogren(ham, egitim)
    x0 = ham.h0 / np.array([o.dogum, o.omur0], np.float32)
    x1 = ham.h1 / np.array([o.dogum, o.omur1], np.float32)
    return {"pi": goruntuler(ham, o), "x0": x0.astype(np.float32), "m0": ham.m0,
            "x1": x1.astype(np.float32), "m1": ham.m1, "seq": diziler(ham, egitim)}


# ---------------------------------------------------------------------------------------------
# Modeller
# ---------------------------------------------------------------------------------------------


class PersLay(nn.Module):
    """Σ_{x∈D} w(x)·φ(x); φ: öğrenilebilir Gauss merkezleri, w: öğrenilebilir parçalı sabit ızgara."""

    def __init__(self, k: int = ayarlar.PERSLAY_MERKEZ, izgara: int = ayarlar.PERSLAY_IZGARA):
        super().__init__()
        self.izgara = izgara
        self.merkez = nn.Parameter(torch.rand(k, 2))
        self.log_sigma = nn.Parameter(torch.full((k,), math.log(0.15)))
        self.agirlik = nn.Parameter(torch.ones(izgara, izgara))

    def forward(self, x: torch.Tensor, maske: torch.Tensor) -> torch.Tensor:  # (B,N,2), (B,N) → (B,K)
        d2 = ((x[:, :, None, :] - self.merkez[None, None]) ** 2).sum(-1)
        phi = torch.exp(-d2 / (2 * torch.exp(self.log_sigma) ** 2))
        hucre = (x.clamp(0, 1 - 1e-6) * self.izgara).long()
        w = self.agirlik[hucre[..., 0], hucre[..., 1]] * maske
        return (phi * w[..., None]).sum(dim=1)


class PersLayKol(nn.Module):
    """H0 ve H1 için ayrı PersLay → birleştir → batch normalizasyonu."""

    def __init__(self):
        super().__init__()
        self.h0, self.h1 = PersLay(), PersLay()
        self.norm = nn.BatchNorm1d(2 * ayarlar.PERSLAY_MERKEZ)
        self.cikis_boyutu = 2 * ayarlar.PERSLAY_MERKEZ

    def forward(self, g: dict) -> torch.Tensor:
        return self.norm(torch.cat([self.h0(g["x0"], g["m0"]), self.h1(g["x1"], g["m1"])], dim=1))


class PICNN(nn.Module):  # D1
    def __init__(self):
        super().__init__()
        self.ag = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(ayarlar.DROPOUT), nn.Linear(16, 1))

    def forward(self, g: dict) -> torch.Tensor:
        return self.ag(g["pi"]).squeeze(1)


class PersLayModeli(nn.Module):  # D2
    def __init__(self):
        super().__init__()
        self.kol = PersLayKol()
        self.bas = nn.Sequential(nn.Linear(self.kol.cikis_boyutu, 16), nn.ReLU(),
                                 nn.Dropout(ayarlar.DROPOUT), nn.Linear(16, 1))

    def forward(self, g: dict) -> torch.Tensor:
        return self.bas(self.kol(g)).squeeze(1)


class DiziModeli(nn.Module):  # D3a
    def __init__(self, ozellik: int):
        super().__init__()
        self.lstm = nn.LSTM(ozellik, ayarlar.LSTM_GIZLI, batch_first=True)
        self.bas = nn.Sequential(nn.Dropout(ayarlar.DROPOUT), nn.Linear(ayarlar.LSTM_GIZLI, 1))

    def ozet(self, g: dict) -> torch.Tensor:
        _, (h, _) = self.lstm(g["seq"])
        return h[-1]

    def forward(self, g: dict) -> torch.Tensor:
        return self.bas(self.ozet(g)).squeeze(1)


class HibritModel(nn.Module):  # D3
    """Kol 1: PersLay (H0, H1). Kol 2: LSTM (son 60 günün klasik özellikleri). Birleşim → sigmoid."""

    def __init__(self, ozellik: int):
        super().__init__()
        self.topo = PersLayKol()
        self.topo_ozet = nn.Sequential(nn.Linear(self.topo.cikis_boyutu, 8), nn.ReLU())
        self.dizi = DiziModeli(ozellik)
        self.dizi_ozet = nn.Sequential(nn.Linear(ayarlar.LSTM_GIZLI, 8), nn.ReLU())
        self.bas = nn.Sequential(nn.Dropout(ayarlar.DROPOUT), nn.Linear(16, 1))

    def forward(self, g: dict) -> torch.Tensor:
        z = torch.cat([self.topo_ozet(self.topo(g)), self.dizi_ozet(self.dizi.ozet(g))], dim=1)
        return self.bas(z).squeeze(1)


DL_MODELLERI = {
    "D1": "Persistence image + CNN",
    "D2": "PersLay",
    "D3a": "LSTM (yalnız klasik dizi)",
    "D3": "Hibrit: PersLay + LSTM",
}


def kur(ad: str, ozellik: int) -> nn.Module:
    if ad == "D1":
        return PICNN()
    if ad == "D2":
        return PersLayModeli()
    if ad == "D3a":
        return DiziModeli(ozellik)
    if ad == "D3":
        return HibritModel(ozellik)
    raise ValueError(ad)


def parametre_sayisi(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------------------------
# Eğitim
# ---------------------------------------------------------------------------------------------

ANAHTARLAR = ("pi", "x0", "m0", "x1", "m1", "seq")


def _yigin(girdi: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, torch.Tensor]:
    return {k: torch.from_numpy(girdi[k][idx]) for k in ANAHTARLAR}


def _kayip(model: nn.Module, girdi: dict, y: np.ndarray, idx: np.ndarray, kayip_fn) -> float:
    model.eval()
    with torch.no_grad():
        toplam = 0.0
        for bas in range(0, len(idx), 512):
            i = idx[bas: bas + 512]
            toplam += float(kayip_fn(model(_yigin(girdi, i)), torch.from_numpy(y[i])).sum())
    return toplam / len(idx)


def egit(model: nn.Module, girdi: dict, y: np.ndarray, egitim: np.ndarray, epok: int, tohum: int,
         dogrulama: np.ndarray | None = None) -> int:
    """Ağırlıklı ikili çapraz entropi + AdamW. ``dogrulama`` verilirse erken durdurur, en iyi epoktaki
    ağırlıkları geri yükler ve o epok sayısını döndürür."""
    y = y.astype(np.float32)
    poz = max(float(y[egitim].sum()), 1.0)
    agirlik = torch.tensor((len(egitim) - poz) / poz)
    egitim_kayip = nn.BCEWithLogitsLoss(pos_weight=agirlik)
    deger_kayip = nn.BCEWithLogitsLoss(pos_weight=agirlik, reduction="none")
    opt = torch.optim.AdamW(model.parameters(), lr=ayarlar.OGRENME_ORANI,
                            weight_decay=ayarlar.AGIRLIK_CURUMESI)
    uretec = torch.Generator().manual_seed(tohum)
    en_iyi, en_iyi_epok, en_iyi_durum, bekleme = math.inf, epok, None, 0
    for e in range(1, epok + 1):
        model.train()
        sira = egitim[torch.randperm(len(egitim), generator=uretec).numpy()]
        for bas in range(0, len(sira), ayarlar.YIGIN):
            i = sira[bas: bas + ayarlar.YIGIN]
            if len(i) < 2:  # BatchNorm tek örnekle eğitilemez
                continue
            opt.zero_grad()
            egitim_kayip(model(_yigin(girdi, i)), torch.from_numpy(y[i])).backward()
            opt.step()
        if dogrulama is not None:
            k = _kayip(model, girdi, y, dogrulama, deger_kayip)
            if k < en_iyi - 1e-6:
                en_iyi, en_iyi_epok, en_iyi_durum, bekleme = k, e, copy.deepcopy(model.state_dict()), 0
            else:
                bekleme += 1
                if bekleme >= ayarlar.SABIR:
                    break
    if dogrulama is not None and en_iyi_durum is not None:
        model.load_state_dict(en_iyi_durum)
    return en_iyi_epok


def tahmin(model: nn.Module, girdi: dict, idx: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(_yigin(girdi, idx))).numpy().astype(float)

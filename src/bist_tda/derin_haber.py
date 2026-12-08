r"""7. adım: dizi modelleri (LSTM, Transformer) ve sınıflandırma/regresyon için ortak eğitim döngüsü.

Transformer (Vaswani vd. 2017), küçük veri için küçültülmüş:
    h⁰_ℓ = W x_ℓ + p_ℓ                              (ℓ = 1..L gün; W: F→d izdüşüm, p: öğrenilen konum gömmesi)
    hᵏ   = Kodlayıcı(hᵏ⁻¹)                          (öz-dikkat: softmax(QKᵀ/√d_baş)V, ileri besleme, artık + norm)
    α_ℓ  = softmax_ℓ(q · h_ℓ / √d)                  (dikkat havuzlaması, q öğrenilen sorgu)
    z    = [Σ_ℓ α_ℓ h_ℓ ; h_L]  →  çıkış = wᵀ z + b   (havuz + son günün (t) temsili; konum gömmesi
                                                     küçük başladığından son gün ayrıca verilmezse model "bugün"ü
                                                     zor bulur)
α, modelin hangi gecikmedeki günlere ağırlık verdiğini gösterir (tanı; nedensellik değildir).

Eğitim 4. adımın kurallarıyla: AdamW, yığın 64, erken durdurma (sabır 8), en çok 60 epok.
* Sınıflandırma: ağırlıklı ikili çapraz entropi (pos_weight = n_neg/n_poz), çıktı sigmoid.
* Regresyon: hedef eğitim ortalaması/std ile standartlaştırılır, MSE; tahmin geri ölçeklenir.
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import QuantileTransformer
from torch import nn

from . import ayarlar


def diziler(matris: np.ndarray, konum: np.ndarray, egitim: np.ndarray, L: int = ayarlar.DL_DIZI_UZUNLUGU
            ) -> np.ndarray:
    """``matris`` (T, F) tam takvim; ``konum`` (N,) örneklem günlerinin satırı; dönüşüm yalnız
    ``egitim`` (örneklem indeksleri) günlerinden öğrenilir. Dönüş (N, L, F), son satır = t."""
    if (konum < L - 1).any():
        raise ValueError("dizi için yeterli geçmiş yok")
    qt = QuantileTransformer(n_quantiles=200, output_distribution="normal", random_state=ayarlar.TOHUM)
    qt.fit(matris[konum[egitim]])
    Z = np.nan_to_num(qt.transform(matris), nan=0.0).astype(np.float32)
    pencere = sliding_window_view(Z, L, axis=0)                 # (T−L+1, F, L)
    return np.ascontiguousarray(pencere[konum - L + 1].transpose(0, 2, 1))


class LSTMModeli(nn.Module):
    def __init__(self, ozellik: int, L: int = ayarlar.DL_DIZI_UZUNLUGU):
        super().__init__()
        self.lstm = nn.LSTM(ozellik, ayarlar.LSTM_GIZLI, batch_first=True)
        self.bas = nn.Sequential(nn.Dropout(ayarlar.DROPOUT), nn.Linear(ayarlar.LSTM_GIZLI, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(x)
        return self.bas(h[-1]).squeeze(1)


class TransformerModeli(nn.Module):
    def __init__(self, ozellik: int, L: int = ayarlar.DL_DIZI_UZUNLUGU, d: int = ayarlar.TRANSFORMER_D):
        super().__init__()
        self.d = d
        self.izdusum = nn.Linear(ozellik, d)
        self.konum = nn.Parameter(torch.randn(L, d) * 0.02)
        katman = nn.TransformerEncoderLayer(d, ayarlar.TRANSFORMER_BAS, ayarlar.TRANSFORMER_FF,
                                            dropout=ayarlar.DROPOUT, batch_first=True)
        self.kodlayici = nn.TransformerEncoder(katman, ayarlar.TRANSFORMER_KATMAN, enable_nested_tensor=False)
        self.sorgu = nn.Parameter(torch.randn(d) * 0.02)
        self.bas = nn.Sequential(nn.Dropout(ayarlar.DROPOUT), nn.Linear(2 * d, 1))
        self.son_alfa: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.kodlayici(self.izdusum(x) + self.konum[None])
        alfa = torch.softmax(h @ self.sorgu / math.sqrt(self.d), dim=1)      # (B, L)
        self.son_alfa = alfa.detach()
        return self.bas(torch.cat([(alfa[..., None] * h).sum(dim=1), h[:, -1]], dim=1)).squeeze(1)


def kur(tur: str, ozellik: int) -> nn.Module:
    if tur == "lstm":
        return LSTMModeli(ozellik)
    if tur == "transformer":
        return TransformerModeli(ozellik)
    raise ValueError(tur)


def parametre_sayisi(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _kayip_fn(gorev: str, y: np.ndarray, egitim: np.ndarray, azaltma: str = "mean"):
    if gorev == "ikili":
        poz = max(float(y[egitim].sum()), 1.0)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(egitim) - poz) / poz), reduction=azaltma)
    if gorev == "regresyon":
        return nn.MSELoss(reduction=azaltma)
    raise ValueError(gorev)


def hedef_olcegi(gorev: str, y: np.ndarray, egitim: np.ndarray) -> tuple[float, float]:
    if gorev == "ikili":
        return 0.0, 1.0
    return float(y[egitim].mean()), float(max(y[egitim].std(), 1e-8))


def egit(model: nn.Module, X: np.ndarray, y: np.ndarray, egitim: np.ndarray, epok: int, tohum: int,
         gorev: str, dogrulama: np.ndarray | None = None) -> int:
    """``dogrulama`` verilirse erken durdurur, en iyi epoğun ağırlıklarını yükler ve epoğu döndürür."""
    ort, std = hedef_olcegi(gorev, y, egitim)
    yt = ((y - ort) / std).astype(np.float32)
    kayip = _kayip_fn(gorev, y, egitim)
    deger = _kayip_fn(gorev, y, egitim, "sum")
    opt = torch.optim.AdamW(model.parameters(), lr=ayarlar.OGRENME_ORANI, weight_decay=ayarlar.AGIRLIK_CURUMESI)
    uretec = torch.Generator().manual_seed(tohum)
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(yt)
    en_iyi, en_iyi_epok, durum, bekleme = math.inf, epok, None, 0
    for e in range(1, epok + 1):
        model.train()
        sira = egitim[torch.randperm(len(egitim), generator=uretec).numpy()]
        for bas in range(0, len(sira), ayarlar.YIGIN):
            i = torch.from_numpy(sira[bas: bas + ayarlar.YIGIN])
            opt.zero_grad()
            kayip(model(Xt[i]), Yt[i]).backward()
            opt.step()
        if dogrulama is not None:
            model.eval()
            with torch.no_grad():
                i = torch.from_numpy(dogrulama)
                k = float(deger(model(Xt[i]), Yt[i])) / len(dogrulama)
            if k < en_iyi - 1e-6:
                en_iyi, en_iyi_epok, durum, bekleme = k, e, copy.deepcopy(model.state_dict()), 0
            else:
                bekleme += 1
                if bekleme >= ayarlar.SABIR:
                    break
    if dogrulama is not None and durum is not None:
        model.load_state_dict(durum)
    return en_iyi_epok


def tahmin(model: nn.Module, X: np.ndarray, idx: np.ndarray, gorev: str, olcek: tuple[float, float]
           ) -> tuple[np.ndarray, np.ndarray | None]:
    """Tahmin ve (Transformer ise) dikkat havuzlaması ağırlıkları (len(idx), L)."""
    model.eval()
    with torch.no_grad():
        cikti = model(torch.from_numpy(X[idx]))
    alfa = model.son_alfa.numpy().copy() if isinstance(model, TransformerModeli) else None
    if gorev == "ikili":
        return torch.sigmoid(cikti).numpy().astype(float), alfa
    return cikti.numpy().astype(float) * olcek[1] + olcek[0], alfa

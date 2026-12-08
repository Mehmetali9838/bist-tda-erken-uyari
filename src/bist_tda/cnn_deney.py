"""10. adım deneyi: grafik görüntüsü CNN'i, fiyat özellikli lojistik (L1) ve + formasyon (L2).

Protokol ``ayarlar`` 10. adım bölümünde. Tek çalıştırma ``scripts/13_cnn.py``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression

from . import ayarlar, formasyon, goruntu, ham_depo
from .istatistik import auc, blok_bootstrap_ortalama, holm
from .kaynaklar import isyatirim_hisse

L1_OZELLIK = ["r1", "r5", "r20", "sigma20", "hacim_orani", "ma_sapma", "aralik_yeri"]


# ----------------------------------------------------------------------------------------- veri
def pay_verisi(ohlc: pd.DataFrame, pay: str, formasyon_tara: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Bir pay için T başına satırlar (özellikler, ileri getiri R, formasyon göstergeleri) ve paketli görüntüler."""
    img, tarih = goruntu.ciz(ohlc)
    lt = np.log(ohlc["tr"])
    r = lt.diff()
    c, v = ohlc["kapanis"], ohlc["hacim"]
    ma = c.rolling(ayarlar.CNN_MA).mean()
    mx, mn = c.rolling(20).max(), c.rolling(20).min()
    oz = pd.DataFrame({
        "r1": r, "r5": lt - lt.shift(5), "r20": lt - lt.shift(20), "sigma20": r.rolling(20).std(),
        "hacim_orani": np.log(v.rolling(5).mean() / v.rolling(20).mean()),
        "ma_sapma": c / ma - 1, "aralik_yeri": ((c - mn) / (mx - mn)).fillna(0.5),
        "R": lt.shift(-ayarlar.CNN_UFUK) - lt,
    }).loc[tarih]
    for f in ayarlar.FORMASYONLAR:
        oz[f] = 0.0
    if formasyon_tara:
        for s in formasyon.tara(ohlc["tr"], pay):
            if s.tarih in oz.index:
                oz.at[s.tarih, s.formasyon] = 1.0
    oz.insert(0, "pay", pay)
    oz.index.name = "tarih"
    return oz.reset_index(), np.packbits(img.reshape(len(img), -1), axis=1)


def veri_seti(kodlar: list[str], kayit=print, okuyucu=None) -> tuple[pd.DataFrame, np.ndarray]:
    okuyucu = okuyucu or (lambda kod: isyatirim_hisse.coz_ohlc(ham_depo.oku("isyatirim_hisse", kod)))
    parcalar, resimler = [], []
    for kod in kodlar:
        ohlc = okuyucu(kod)
        oz, pk = pay_verisi(ohlc, kod)
        parcalar.append(oz)
        resimler.append(pk)
        kayit(f"{kod}: {len(oz)} görüntü")
    meta = pd.concat(parcalar, ignore_index=True)
    paket = np.concatenate(resimler)
    gecerli = meta[["R", *L1_OZELLIK]].notna().all(axis=1) & np.isfinite(meta[L1_OZELLIK]).all(axis=1)
    meta, paket = meta[gecerli.to_numpy()].reset_index(drop=True), paket[gecerli.to_numpy()]
    meta["y"] = (meta["R"] > meta.groupby("tarih")["R"].transform("median")).astype(np.float32)
    meta["bolum"] = "disarida"
    t = meta["tarih"]
    meta.loc[(t >= ayarlar.CNN_EGITIM[0]) & (t <= ayarlar.CNN_EGITIM[1]), "bolum"] = "egitim"
    meta.loc[(t >= ayarlar.CNN_DOGRULAMA[0]) & (t <= ayarlar.CNN_DOGRULAMA[1]), "bolum"] = "dogrulama"
    meta.loc[t >= ayarlar.CNN_TEST_BAS, "bolum"] = "test"
    return meta, paket


def ac(paket: np.ndarray) -> torch.Tensor:
    x = np.unpackbits(paket, axis=1, count=goruntu.Y * goruntu.X).reshape(-1, 1, goruntu.Y, goruntu.X)
    return torch.from_numpy(x.astype(np.float32))


# ----------------------------------------------------------------------------------------- model
def model(kanallar=None) -> nn.Module:
    k = kanallar or ayarlar.CNN_KANALLAR
    katman, onceki, yukseklik = [], 1, goruntu.Y
    for c in k:
        katman += [nn.Conv2d(onceki, c, (5, 3), padding=(2, 1)), nn.BatchNorm2d(c), nn.LeakyReLU(0.01),
                   nn.MaxPool2d((2, 1))]
        onceki, yukseklik = c, yukseklik // 2
    m = nn.Sequential(*katman, nn.Flatten(), nn.Dropout(0.5), nn.Linear(onceki * yukseklik * goruntu.X, 1))
    for p in m.modules():
        if isinstance(p, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(p.weight)
            nn.init.zeros_(p.bias)
    return m


def _tahmin(m: nn.Module, paket: np.ndarray, yigin: int = 2048) -> np.ndarray:
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(paket), yigin):
            out.append(torch.sigmoid(m(ac(paket[i:i + yigin]))).numpy().ravel())
    return np.concatenate(out) if out else np.zeros(0)


def _kayip(m: nn.Module, paket: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(_tahmin(m, paket), 1e-7, 1 - 1e-7)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


@dataclass
class Egitim:
    model: nn.Module
    egri: list[dict]
    en_iyi_tur: int


def egit(paket_e, y_e, paket_d, y_d, tohum: int, tur: int | None = None, kayit=print) -> Egitim:
    torch.manual_seed(tohum)
    rng = np.random.default_rng(tohum)
    m = model()
    opt = torch.optim.Adam(m.parameters(), lr=ayarlar.CNN_OGRENME)
    kf = nn.BCEWithLogitsLoss()
    en_iyi, en_iyi_tur, durum, egri, sabir = np.inf, 0, None, [], 0
    for t in range(1, (tur or ayarlar.CNN_TUR) + 1):
        t0 = time.time()
        m.train()
        sira = rng.permutation(len(paket_e))
        toplam = 0.0
        for i in range(0, len(sira), ayarlar.CNN_YIGIN):
            j = np.sort(sira[i:i + ayarlar.CNN_YIGIN])
            x, yy = ac(paket_e[j]), torch.from_numpy(y_e[j]).view(-1, 1)
            opt.zero_grad()
            k = kf(m(x), yy)
            k.backward()
            opt.step()
            toplam += float(k) * len(j)
        dk = _kayip(m, paket_d, y_d)
        egri.append({"tohum": tohum, "tur": t, "egitim_kaybi": toplam / len(sira), "dogrulama_kaybi": dk,
                     "sure_sn": time.time() - t0})
        kayit(f"  tohum {tohum} tur {t}: eğitim {toplam / len(sira):.5f}, doğrulama {dk:.5f} ({time.time() - t0:.0f} sn)")
        if dk < en_iyi:
            en_iyi, en_iyi_tur, sabir = dk, t, 0
            durum = {k: v.clone() for k, v in m.state_dict().items()}
        else:
            sabir += 1
            if sabir >= ayarlar.CNN_SABIR:
                break
    m.load_state_dict(durum)
    return Egitim(m, egri, en_iyi_tur)


def lojistik(meta: pd.DataFrame, ozellik: list[str]) -> tuple[np.ndarray, pd.Series]:
    e = meta["bolum"] == "egitim"
    X = meta[ozellik].to_numpy(float)
    mu, sd = X[e].mean(0), X[e].std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (X - mu) / sd
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Z[e], meta.loc[e, "y"])
    return lr.predict_proba(Z)[:, 1], pd.Series(lr.coef_[0], index=ozellik)


# ----------------------------------------------------------------------------------------- ölçüm
def gunluk_ic(test: pd.DataFrame, skor: str) -> pd.Series:
    def ic(g):
        if len(g) < ayarlar.CNN_EN_AZ_PAY or g[skor].nunique() < 2:
            return np.nan
        return spearmanr(g[skor], g["R"]).statistic
    return test.groupby("tarih")[[skor, "R"]].apply(ic).dropna()


def dilim_farki(test: pd.DataFrame, skor: str) -> pd.Series:
    def f(g):
        if len(g) < ayarlar.CNN_EN_AZ_PAY:
            return np.nan
        q = g[skor].rank(pct=True, method="first")
        return g.loc[q > 0.9, "R"].mean() - g.loc[q <= 0.1, "R"].mean()
    return test.groupby("tarih")[[skor, "R"]].apply(f).dropna()


def degerlendir(test: pd.DataFrame, skorlar: list[str]) -> dict:
    ic = pd.DataFrame({s: gunluk_ic(test, s) for s in skorlar}).dropna()
    b = lambda d: blok_bootstrap_ortalama(np.asarray(d, float), ayarlar.BLOK_UZUNLUGU,   # noqa: E731
                                          ayarlar.BOOTSTRAP_TEKRAR, ayarlar.TOHUM)
    hip = {"H1: IC(CNN) ≠ 0": b(ic["CNN"]), "H2: IC(CNN) − IC(L1) ≠ 0": b(ic["CNN"] - ic["L1"]),
           "H3: IC(L2) − IC(L1) ≠ 0": b(ic["L2"] - ic["L1"])}
    hp = holm({k: v["p"] for k, v in hip.items()})
    for k in hip:
        hip[k]["p_holm"] = hp[k]
    ozet = []
    for s in skorlar:
        df = dilim_farki(test, s)
        bd = b(df)
        alt = ic.index >= pd.Timestamp(ayarlar.CNN_ALT_DONEM)
        ozet.append({"model": s, "ic_ort": ic[s].mean(), "ic_t_pozitif": (ic[s] > 0).mean(),
                     "auc": auc(test["y"].to_numpy(bool), test[s].to_numpy()),
                     "isabet": ((test[s] > 0.5) == (test["y"] > 0.5)).mean(),
                     "dilim_bp": df.mean() * 1e4, "dilim_alt_bp": bd["alt"] * 1e4, "dilim_ust_bp": bd["ust"] * 1e4,
                     "ic_2015_2020": ic.loc[~alt, s].mean(), "ic_2021_son": ic.loc[alt, s].mean()})
    return {"hipotez": hip, "ozet": pd.DataFrame(ozet), "ic": ic}

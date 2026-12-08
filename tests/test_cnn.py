"""10. adım: görüntü üretimi, nedensellik, hassas fiyat çözümlemesi, CNN eğitimi ve ölçütler."""

import json

import numpy as np
import pandas as pd

from bist_tda import cnn_deney, goruntu
from bist_tda.kaynaklar import isyatirim_hisse


def _ohlc(n=80, tohum=0):
    rng = np.random.default_rng(tohum)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    h, l = c * (1 + rng.uniform(0, 0.02, n)), c * (1 - rng.uniform(0, 0.02, n))
    return pd.DataFrame({"acilis": (h + l) / 2, "yuksek": h, "dusuk": l, "kapanis": c,
                         "hacim": rng.uniform(1, 10, n) * 1e6, "tr": c / c[0]},
                        index=pd.bdate_range("2020-01-01", periods=n))


def test_image_geometry_and_dates():
    o = _ohlc()
    img, tarih = goruntu.ciz(o)
    assert img.shape == (80 - 19 - 19, 64, 60) and tarih[0] == o.index[38] and tarih[-1] == o.index[-1]
    son = img[-1]
    # en yüksek yüksek fiyatın günü (ölçek tepesi, MA daha yüksek değilse) satır 0'a dokunur
    assert son[:51].any(axis=1)[0] and son[:51].any(axis=1)[50]
    assert not son[51].any()                                       # boş ayırıcı satır
    v = o["hacim"].iloc[-20:].to_numpy()
    gun = int(np.argmax(v))
    assert son[52:, 3 * gun + 1].all()                             # en yüksek hacim: tam boy çubuk
    assert son[:51, 3 * np.arange(20) + 2].any(axis=0).all()       # her gün bir kapanış çentiği


def test_images_are_causal():
    o = _ohlc(120)
    a, ta = goruntu.ciz(o.iloc[:90])
    b, tb = goruntu.ciz(o)
    assert (ta == tb[:len(ta)]).all() and (a == b[:len(a)]).all()


def test_features_do_not_see_future_except_target():
    o = _ohlc(120)
    a, _ = cnn_deney.pay_verisi(o, "X", formasyon_tara=False)
    o2 = o.copy()
    o2.iloc[100:, :] *= 1.5
    b, _ = cnn_deney.pay_verisi(o2, "X", formasyon_tara=False)
    i = a.index[a.tarih == o.index[90]][0]
    oz = cnn_deney.L1_OZELLIK
    assert np.allclose(a.loc[i, oz].to_numpy(float), b.loc[i, oz].to_numpy(float))
    assert np.isclose(a.loc[i, "R"], np.log(o["tr"].iloc[95] / o["tr"].iloc[90]))


def _satir(t, c, adj, h=None, l=None, v=1e6):
    return {"HGDG_TARIH": t, "HG_KAPANIS": c, "HG_MAX": h or c, "HG_MIN": l or c, "HG_AOF": c,
            "HGDG_KAPANIS": adj, "HGDG_HACIM": v}


def test_precise_parser_split_and_dividend():
    gunler = pd.bdate_range("2020-01-01", periods=6).strftime("%d-%m-%Y")
    # gün 2: 2'ye bölünme; gün 4: 0,2 TL nakit temettü (k = 5,3 / 5,1). Kaynak, olaydan ÖNCEKİ fiyatları 1/k ile ölçekler.
    ham = [10.0, 10.2, 5.2, 5.3, 5.2, 5.25]
    k_t = 5.3 / (5.3 - 0.2)
    rho = [1 / (2 * k_t), 1 / (2 * k_t), 1 / k_t, 1 / k_t, 1.0, 1.0]
    duz = [round(c * r, 4) for c, r in zip(ham, rho)]
    js = json.dumps({"value": [_satir(t, c, a) for t, c, a in zip(gunler, ham, duz)]}).encode()
    d = isyatirim_hisse.coz_ohlc(js)
    assert abs(d["bolunme"].iloc[2] - 2.0) < 0.01 and (d["bolunme"].drop(d.index[2]) == 0).all()
    assert abs(d["temettu"].iloc[4] - 0.2) < 0.01 and (d["temettu"].drop(d.index[4]) == 0).all()
    r = np.log(d["tr"]).diff()
    assert abs(r.iloc[2] - np.log(5.2 / 5.1)) < 1e-4    # bölünme getiriye sızmaz (oran yuvarlanmış ρ’dan: ~1,5e-5)
    assert abs(r.iloc[4] - np.log((5.2 + d["temettu"].iloc[4]) / 5.3)) < 1e-9
    assert np.allclose(d["kapanis"].iloc[:2], [5.0, 5.1], rtol=1e-4)         # bölünmeye göre düzeltilmiş ham


def test_tiny_training_runs_and_ic():
    rng = np.random.default_rng(0)
    n = 96
    img = rng.random((n, 64 * 60)) < 0.1
    paket = np.packbits(img, axis=1)
    y = (rng.random(n) < 0.5).astype(np.float32)
    e = cnn_deney.egit(paket[:64], y[:64], paket[64:], y[64:], tohum=1, tur=1, kayit=lambda m: None)
    p = cnn_deney._tahmin(e.model, paket)
    assert p.shape == (n,) and np.all((p > 0) & (p < 1)) and e.en_iyi_tur == 1
    t = pd.DataFrame({"tarih": np.repeat(pd.bdate_range("2020-01-01", periods=4), 25),
                      "R": rng.normal(size=100)})
    t["CNN"] = t["R"]
    assert np.allclose(cnn_deney.gunluk_ic(t, "CNN"), 1.0)

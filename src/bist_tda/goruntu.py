"""10. adım: fiyat grafiği görüntüleri (tanım ``ayarlar`` 10. adım bölümünde).

Bir payın bütün pencereleri tek seferde, döngüsüz çizilir. Görüntü T gününün kendisi dahil son
CNN_GUN işlem gününü kullanır; MA için ayrıca CNN_MA − 1 gün öncesi gerekir. Gelecek veri kullanılmaz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import ayarlar

Y, X = 64, 60
FIYAT_SATIR = 51          # satır 0..50
HACIM_SATIR = 12          # satır 52..63


def ciz(ohlc: pd.DataFrame, gun: int | None = None, ma: int | None = None) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """``acilis, yuksek, dusuk, kapanis, hacim`` sütunlu tablo → (görüntüler (W, 64, 60) bool, T tarihleri)."""
    gun = gun or ayarlar.CNN_GUN
    ma = ma or ayarlar.CNN_MA
    assert 3 * gun == X
    o, h, l, c, v = (ohlc[k].to_numpy(float) for k in ("acilis", "yuksek", "dusuk", "kapanis", "hacim"))
    m = pd.Series(c).rolling(ma, min_periods=ma).mean().to_numpy()
    bas = ma - 1                                            # MA'nın ilk geçerli günü
    if len(c) - bas < gun:
        return np.zeros((0, Y, X), bool), pd.DatetimeIndex([])
    pen = lambda a: sliding_window_view(a[bas:], gun)      # (W, gun)                          # noqa: E731
    O, H, L, C, V, M = (pen(a) for a in (o, h, l, c, v, m))
    W = len(C)
    lo = np.minimum(L.min(1), M.min(1))[:, None]
    hi = np.maximum(H.max(1), M.max(1))[:, None]
    aralik = np.where(hi > lo, hi - lo, 1.0)
    yy = lambda p: np.where(hi > lo, np.rint((FIYAT_SATIR - 1) * (hi - p) / aralik), 25).astype(int)  # noqa: E731
    yO, yH, yL, yC, yM = yy(O), yy(H), yy(L), yy(C), yy(M)
    img = np.zeros((W, Y, X), bool)
    w = np.arange(W)[:, None]
    d = np.arange(gun)[None, :]
    # yüksek–düşük çubuğu: satır r için yH ≤ r ≤ yL
    r = np.arange(Y)[None, None, :]
    cubuk = (r >= yH[:, :, None]) & (r <= yL[:, :, None])            # (W, gun, 64)
    img[:, :, 3 * np.arange(gun) + 1] |= cubuk.transpose(0, 2, 1)
    img[w, yO, 3 * d] = True
    img[w, yC, 3 * d + 2] = True
    # MA çizgisi: orta sütunlar arasında doğrusal ara değer
    sut = np.arange(1, X - 1)                                       # 1 .. 58
    orta = 3 * np.arange(gun) + 1
    k = np.clip(np.searchsorted(orta, sut, side="right") - 1, 0, gun - 2)
    t = (sut - orta[k]) / 3.0
    yMa = np.rint(yM[:, k] * (1 - t) + yM[:, k + 1] * t).astype(int)
    img[w, yMa, sut[None, :]] = True
    # hacim
    vmax = V.max(1, keepdims=True)
    boy = np.where(vmax > 0, np.rint(HACIM_SATIR * V / np.where(vmax > 0, vmax, 1)), 0).astype(int)
    rv = np.arange(HACIM_SATIR)[None, None, :]                       # 0 = en alt
    hacim = rv < boy[:, :, None]                                     # (W, gun, 12)
    img[:, Y - HACIM_SATIR:, 3 * np.arange(gun) + 1] |= hacim[:, :, ::-1].transpose(0, 2, 1)
    tarih = ohlc.index[bas + gun - 1:]
    return img, tarih

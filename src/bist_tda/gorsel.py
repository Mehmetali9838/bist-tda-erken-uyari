"""Rapor grafikleri (statik PNG, açık tema).

Kurallar: çift eksen yok; farklı ölçekteki seriler ortak zaman eksenli küçük paneller olarak
alt alta çizilir. Tek seri içeren panelde lejant yerine başlık seriyi adlandırır. Sıralı
büyüklükler tek tonlu, açıktan koyuya rampayla gösterilir; vaka pencereleri nötr gri bantlardır.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from .mapper import MapperGrafi  # noqa: E402

YUZEY = "#fcfcfb"
MUREKKEP = "#0b0b0b"
IKINCIL = "#52514e"
SOLUK = "#898781"
IZGARA = "#e1e0d9"
EKSEN = "#c3c2b7"
BANT = "#ecebe6"
SERI_1 = "#2a78d6"
BOS_DUGUM = "#c3c2b7"
MAVI = LinearSegmentedColormap.from_list(
    "mavi", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281", "#0d366b"])
TURUNCU = LinearSegmentedColormap.from_list(
    "turuncu", ["#fde3d6", "#f6b496", "#f08a5f", "#eb6834", "#c44f1f", "#8f3913"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "figure.facecolor": YUZEY,
    "axes.facecolor": YUZEY,
    "savefig.facecolor": YUZEY,
})


def _eksen_stili(ax) -> None:
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)
    for kenar in ("left", "bottom"):
        ax.spines[kenar].set_color(EKSEN)
        ax.spines[kenar].set_linewidth(0.8)
    ax.tick_params(colors=SOLUK, labelcolor=IKINCIL, length=3, width=0.6)
    ax.grid(axis="y", color=IZGARA, linewidth=0.6)
    ax.set_axisbelow(True)


def zaman_serisi_panelleri(paneller: list[tuple[str, pd.Series, bool]],
                           vakalar: dict[str, tuple[str, str]], yol: Path, baslik: str) -> Path:
    """Ortak zaman eksenli küçük paneller. ``paneller``: (başlık, seri, log ölçek mi)."""
    fig, eksenler = plt.subplots(len(paneller), 1, sharex=True, figsize=(11, 1.9 * len(paneller)))
    for ax, (alt_baslik, seri, logy) in zip(eksenler, paneller):
        for bas, son in vakalar.values():
            ax.axvspan(pd.Timestamp(bas), pd.Timestamp(son), color=BANT, linewidth=0, zorder=0)
        ax.plot(seri.index, seri.to_numpy(), color=SERI_1, linewidth=1.2, zorder=2)
        if logy:
            ax.set_yscale("log")
        ax.set_title(alt_baslik, loc="left", color=MUREKKEP, pad=4)
        _eksen_stili(ax)
    ust = eksenler[0]
    for ad, (bas, son) in vakalar.items():
        orta = pd.Timestamp(bas) + (pd.Timestamp(son) - pd.Timestamp(bas)) / 2
        ust.text(orta, 1.18, ad, transform=ust.get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=8, color=IKINCIL)
    fig.suptitle(baslik, x=0.01, y=1.0, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


KATEGORIK = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]


def roc_pr_cizimi(egriler: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
                  taban_oran: float, yol: Path, baslik: str) -> Path:
    """``egriler``: etiket → (fpr, tpr, recall, precision). Renkler sabit sırayla atanır."""
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(11, 4.6))
    sol.plot([0, 1], [0, 1], color=SOLUK, linewidth=0.8, linestyle="--", zorder=1)
    sag.axhline(taban_oran, color=SOLUK, linewidth=0.8, linestyle="--", zorder=1)
    sag.text(1.0, taban_oran, f"  taban oran {taban_oran:.2f}".replace(".", ","), va="bottom", ha="right",
             color=IKINCIL, fontsize=8)
    for renk, (etiket, (fpr, tpr, rec, pre)) in zip(KATEGORIK, egriler.items()):
        sol.plot(fpr, tpr, color=renk, linewidth=1.6, label=etiket, zorder=2)
        sag.plot(rec, pre, color=renk, linewidth=1.6, label=etiket, zorder=2)
    sol.set(xlabel="Yanlış alarm oranı (FPR)", ylabel="Yakalama oranı (TPR)", xlim=(0, 1), ylim=(0, 1))
    sag.set(xlabel="Yakalama oranı (recall)", ylabel="İsabet (precision)", xlim=(0, 1), ylim=(0, 1))
    sol.set_title("ROC", loc="left", color=MUREKKEP)
    sag.set_title("Precision–Recall", loc="left", color=MUREKKEP)
    for ax in (sol, sag):
        _eksen_stili(ax)
        ax.xaxis.label.set_color(IKINCIL)
        ax.yaxis.label.set_color(IKINCIL)
    sag.legend(frameon=False, loc="upper right", labelcolor=IKINCIL)
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def olasilik_panelleri(seriler: dict[str, pd.Series], kriz_bantlari: list[tuple[pd.Timestamp, pd.Timestamp]],
                       vakalar: dict[str, tuple[str, str]], yol: Path, baslik: str) -> Path:
    """Model başına bir panel; gri bantlar y=1 günleri (gerçekleşen kriz pencereleri)."""
    fig, eksenler = plt.subplots(len(seriler), 1, sharex=True, figsize=(11, 1.9 * len(seriler)))
    eksenler = np.atleast_1d(eksenler)
    for ax, (etiket, s) in zip(eksenler, seriler.items()):
        for bas, son in kriz_bantlari:
            ax.axvspan(bas, son, color=BANT, linewidth=0, zorder=0)
        ax.plot(s.index, s.to_numpy(), color=SERI_1, linewidth=1.0, zorder=2)
        ax.set_ylim(0, 1)
        ax.set_title(etiket, loc="left", color=MUREKKEP, pad=4)
        _eksen_stili(ax)
    ust = eksenler[0]
    for ad, (bas, son) in vakalar.items():
        orta = pd.Timestamp(bas) + (pd.Timestamp(son) - pd.Timestamp(bas)) / 2
        ust.text(orta, 1.2, ad, transform=ust.get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=8, color=IKINCIL)
    fig.suptitle(baslik, x=0.01, y=1.0, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def guvenilirlik_cizimi(egriler: dict[str, pd.DataFrame], taban_oran: float, yol: Path, baslik: str) -> Path:
    """Güvenilirlik diyagramı. ``egriler``: etiket → [p_ort, y_ort, n] (eşit sayılı kutular).
    Köşegen mükemmel kalibrasyondur; köşegenin altı aşırı güven (tahmin > gerçekleşen)."""
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    ust = max(0.05, max(max(g["p_ort"].max(), g["y_ort"].max()) for g in egriler.values()) * 1.08)
    ax.plot([0, ust], [0, ust], color=SOLUK, linewidth=0.8, linestyle="--", zorder=1)
    ax.axhline(taban_oran, color=EKSEN, linewidth=0.8, zorder=1)
    ax.text(ust, taban_oran, f"taban oran {taban_oran:.2f}  ".replace(".", ","), va="bottom", ha="right",
            color=IKINCIL, fontsize=8)
    for renk, (etiket, g) in zip(KATEGORIK, egriler.items()):
        ax.plot(g["p_ort"], g["y_ort"], color=renk, linewidth=1.4, marker="o", markersize=3.5,
                label=etiket, zorder=2)
    ax.set(xlim=(0, ust), ylim=(0, ust), xlabel="Ortalama tahmin (kutu)", ylabel="Gerçekleşen oran (kutu)")
    ax.xaxis.label.set_color(IKINCIL)
    ax.yaxis.label.set_color(IKINCIL)
    _eksen_stili(ax)
    ax.legend(frameon=False, loc="upper left", labelcolor=IKINCIL, fontsize=8)
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def vaka_cizimi(vakalar: list[tuple[str, pd.Series, pd.DataFrame, pd.Timestamp | None, pd.Timestamp | None]],
                yol: Path, baslik: str) -> Path:
    """Vaka başına bir sütun: üstte XU100 (vaka başı = 100), altta modellerin alarm şeritleri.

    ``vakalar``: (ad, fiyat, alarmlar, E, w_bas). ``alarmlar``: tarih × model, değer 1 (alarm),
    0 (alarm yok) ya da NaN (eşik tanımsız). Gri bant uyarı penceresi W, dikey çizgi E (düşüşün
    gerçekleştiği gün)."""
    fig, eksenler = plt.subplots(2, len(vakalar), figsize=(3.4 * len(vakalar), 4.6), sharex="col",
                                 gridspec_kw={"height_ratios": [1.1, 1]})
    eksenler = np.atleast_2d(eksenler).reshape(2, len(vakalar))
    for j, (ad, fiyat, al, E, w_bas) in enumerate(vakalar):
        ust, alt = eksenler[0, j], eksenler[1, j]
        for ax in (ust, alt):
            if E is not None and w_bas is not None:
                ax.axvspan(w_bas, E, color=BANT, linewidth=0, zorder=0)
            if E is not None:
                ax.axvline(E, color=SOLUK, linewidth=0.8, zorder=1)
        ust.plot(fiyat.index, 100 * fiyat / fiyat.iloc[0], color=SERI_1, linewidth=1.2, zorder=2)
        ust.set_title(ad, loc="left", color=MUREKKEP, pad=4)
        _eksen_stili(ust)
        modeller = list(al.columns)
        x = mdates.date2num(al.index.to_pydatetime())
        genislik = np.diff(np.append(x, x[-1] + 1))      # bir sonraki işlem gününe kadar
        for i, m in enumerate(modeller):
            yk = len(modeller) - 1 - i
            v = al[m].to_numpy(float)
            for maske, renk in ((np.isnan(v), BANT), (v == 1, SERI_1)):
                alt.broken_barh(list(zip(x[maske], genislik[maske])), (yk - 0.35, 0.7), color=renk,
                                linewidth=0, zorder=2)
        alt.set_yticks(range(len(modeller)), labels=modeller[::-1])
        alt.set_ylim(-0.6, len(modeller) - 0.4)
        _eksen_stili(alt)
        alt.grid(False)
        alt.tick_params(axis="x", labelrotation=45)
        if j:
            alt.tick_params(axis="y", labelleft=False)
    eksenler[0, 0].set_ylabel("XU100 (başlangıç = 100)", color=IKINCIL)
    eksenler[1, 0].set_ylabel("Alarm", color=IKINCIL)
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


IKI_YONLU = LinearSegmentedColormap.from_list(
    "iki_yonlu", ["#8f3913", "#eb6834", "#f6b496", "#f2f1ec", "#9ec5f4", "#2a78d6", "#0d366b"])


def isi_haritasi(tablo: pd.DataFrame, yol: Path, baslik: str, renk_etiketi: str,
                 merkez: float | None = None, yazili: bool = False) -> Path:
    """Satır × sütun ısı haritası. ``merkez`` verilirse iki yönlü renk (turuncu < merkez < mavi,
    simetrik aralık), yoksa tek tonlu mavi rampa. NaN hücreler boş bırakılır."""
    v = tablo.to_numpy(float)
    fig, ax = plt.subplots(figsize=(max(6.5, 0.42 * v.shape[1] + 3.2), 0.27 * v.shape[0] + 1.6))
    if merkez is None:
        im = ax.imshow(np.ma.masked_invalid(v), aspect="auto", cmap=MAVI, vmin=0, vmax=np.nanmax(v))
    else:
        r = np.nanmax(np.abs(v - merkez))
        im = ax.imshow(np.ma.masked_invalid(v), aspect="auto", cmap=IKI_YONLU, vmin=merkez - r, vmax=merkez + r)
    if yazili:
        for (i, j), x in np.ndenumerate(v):
            if np.isfinite(x):
                ax.text(j, i, f"{x:.2f}".replace(".", ","), ha="center", va="center", fontsize=6.5,
                        color=MUREKKEP)
    ax.set_xticks(range(v.shape[1]), labels=[str(c) for c in tablo.columns], rotation=45, ha="right")
    ax.set_yticks(range(v.shape[0]), labels=[str(i) for i in tablo.index])
    ax.tick_params(colors=SOLUK, labelcolor=IKINCIL, length=0, labelsize=8)
    for kenar in ax.spines.values():
        kenar.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label(renk_etiketi, color=IKINCIL)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=SOLUK, labelcolor=IKINCIL)
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def pay_alanlari(paneller: dict[str, pd.DataFrame], yol: Path, baslik: str) -> Path:
    """Model başına bir panel: zaman × aile payları (satır toplamı 1) yığılmış alan olarak.
    Aileler ve renkler tüm panellerde aynı sırada."""
    aileler = list(dict.fromkeys(c for p in paneller.values() for c in p.columns))
    renk = dict(zip(aileler, KATEGORIK))
    fig, eksenler = plt.subplots(1, len(paneller), figsize=(5.6 * len(paneller), 3.8), sharey=True)
    eksenler = np.atleast_1d(eksenler)
    for ax, (ad, p) in zip(eksenler, paneller.items()):
        p = p.reindex(columns=aileler, fill_value=0.0)
        ax.stackplot(p.index, p.to_numpy().T, colors=[renk[a] for a in aileler], labels=aileler,
                     edgecolor=YUZEY, linewidth=0.6)
        ax.set_ylim(0, 1)
        ax.set_title(ad, loc="left", color=MUREKKEP)
        _eksen_stili(ax)
    eksenler[0].set_ylabel("Σ|SHAP| içindeki pay", color=IKINCIL)
    eksenler[-1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.01, 0.5), labelcolor=IKINCIL,
                        fontsize=8, reverse=True)
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def ozet_cizimi(fiyat: pd.Series, kriz_bantlari: list[tuple[pd.Timestamp, pd.Timestamp]], test_bas: pd.Timestamp,
                auc_tablo: pd.DataFrame, yon: pd.Series, yon_n: int, yol: Path) -> Path:
    """README özet görseli. Üstte XU100 (log) ve y=1 dönemleri; altta solda modellerin ROC-AUC %95
    aralıkları, sağda ilk eğitimde öğrenilen yönlerin test yıllarında korunma oranı.

    ``auc_tablo``: satır = etiket (çizim sırası), sütunlar [roc_auc, auc_alt, auc_ust]."""
    fig = plt.figure(figsize=(11, 7.4))
    izgara = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], width_ratios=[1.25, 1], hspace=0.45, wspace=0.35)
    ust = fig.add_subplot(izgara[0, :])
    for bas, son in kriz_bantlari:
        ust.axvspan(bas, son, color="#f6b496", linewidth=0, zorder=0)
    ust.axvspan(fiyat.index[0], test_bas, color=BANT, linewidth=0, zorder=0)
    ust.plot(fiyat.index, fiyat.to_numpy(), color=SERI_1, linewidth=1.1, zorder=2)
    ust.set_yscale("log")
    ust.set_xlim(fiyat.index[0], fiyat.index[-1])
    ust.text(fiyat.index[0] + (test_bas - fiyat.index[0]) / 2, 0.95, "ilk eğitim", transform=ust.get_xaxis_transform(),
             ha="center", va="top", color=IKINCIL, fontsize=8)
    ust.text(test_bas + pd.Timedelta(days=30), 0.95, "walk-forward test (18 blok, 2.214 gün) →",
             transform=ust.get_xaxis_transform(), ha="left", va="top", color=IKINCIL, fontsize=8, zorder=4,
             bbox={"facecolor": YUZEY, "edgecolor": "none", "pad": 1.5})
    ust.set_title("XU100 (log ölçek); turuncu: sonraki 20 işlem gününde %10'dan fazla düşüş yaşanan günler (y = 1)",
                  loc="left", color=MUREKKEP)
    _eksen_stili(ust)

    sol = fig.add_subplot(izgara[1, 0])
    k = np.arange(len(auc_tablo))[::-1]
    sol.axvline(0.5, color=SOLUK, linewidth=0.9, linestyle="--", zorder=1)
    sol.hlines(k, auc_tablo["auc_alt"], auc_tablo["auc_ust"], color=SERI_1, linewidth=2.0, zorder=2)
    sol.plot(auc_tablo["roc_auc"], k, "o", color=SERI_1, markersize=5, markeredgecolor=YUZEY, zorder=3)
    sol.set_yticks(k, labels=auc_tablo.index)
    sol.set_xlim(0.25, 0.8)
    sol.set_xlabel("ROC-AUC ve %95 blok bootstrap aralığı (0,5 = rastlantı)", color=IKINCIL)
    sol.set_title("Hiçbir model rastlantıdan ayrılmıyor", loc="left", color=MUREKKEP)
    _eksen_stili(sol)
    sol.grid(axis="y", visible=False)
    sol.grid(axis="x", color=IZGARA, linewidth=0.6)

    sag = fig.add_subplot(izgara[1, 1])
    sag.bar(yon.index, 100 * yon.to_numpy(), color=SERI_1, width=0.65, zorder=2)
    sag.axhline(50, color=SOLUK, linewidth=0.9, linestyle="--", zorder=1)
    sag.text(len(yon) - 0.5, 51, "yazı-tura", ha="right", va="bottom", color=IKINCIL, fontsize=8)
    for i, v in enumerate(yon.to_numpy()):
        sag.text(i, 100 * v + 1.5, f"%{100 * v:.0f}", ha="center", va="bottom", color=IKINCIL, fontsize=7.5)
    sag.set_ylim(0, 100)
    sag.set_ylabel("Yönünü koruyan özellik payı (%)", color=IKINCIL)
    sag.tick_params(axis="x", labelrotation=45)
    sag.set_title(f"Eğitimde öğrenilen yön testte korunmuyor\n({yon_n} özellik, tek değişkenli AUC)",
                  loc="left", color=MUREKKEP)
    _eksen_stili(sag)
    fig.suptitle("BIST100 topolojik erken uyarı: sızıntısız walk-forward testte sinyal yok",
                 x=0.01, ha="left", fontsize=12, color=MUREKKEP)
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol


def _bilesen_yerlesimi(G, gruplar: list[list[int]], tohum: int) -> dict[int, tuple[float, float]]:
    """Ana bileşen ortada (Kamada–Kawai), küçük bileşenler altta bir şeritte."""
    import networkx as nx

    konum = {d: tuple(p) for d, p in nx.kamada_kawai_layout(G.subgraph(gruplar[0])).items()}
    kucukler = gruplar[1:]
    if kucukler:
        sutun = max(1, int(np.ceil(np.sqrt(3 * len(kucukler)))))
        for k, grup in enumerate(kucukler):
            satir, s = divmod(k, sutun)
            mx, my = -1 + 2 * (s + 0.5) / sutun, -1.35 - 0.28 * satir
            alt = (nx.spring_layout(G.subgraph(grup), seed=tohum, scale=0.07) if len(grup) > 1
                   else {grup[0]: np.zeros(2)})
            konum.update({d: (mx + p[0], my + p[1]) for d, p in alt.items()})
    return konum


def mapper_cizimi(g: MapperGrafi, renklendirmeler: list[tuple[str, np.ndarray, object, str]],
                  yol: Path, baslik: str, tohum: int = 7) -> Path:
    """Mapper grafiği; her panelde düğümler başka bir büyüklükle renklenir.

    ``renklendirmeler``: (panel başlığı, düğüm değerleri, renk haritası, renk çubuğu etiketi).
    Düğüm alanı içerdiği gün sayısıyla orantılıdır; değeri tanımsız düğümler gridir.
    """
    import networkx as nx

    from .mapper import bilesenler

    G = nx.Graph()
    G.add_nodes_from(range(len(g.dugumler)))
    G.add_edges_from(g.kenarlar)
    konum = _bilesen_yerlesimi(G, bilesenler(len(g.dugumler), g.kenarlar), tohum)
    xy = np.array([konum[i] for i in range(len(G))])
    boyut = np.array([len(d) for d in g.dugumler], float)
    alan = 12 + 140 * boyut / boyut.max()

    fig, eksenler = plt.subplots(1, len(renklendirmeler), figsize=(6.2 * len(renklendirmeler), 5.6))
    eksenler = np.atleast_1d(eksenler)
    for ax, (alt_baslik, deger, cmap, etiket) in zip(eksenler, renklendirmeler):
        for i, j in g.kenarlar:
            ax.plot(xy[[i, j], 0], xy[[i, j], 1], color=EKSEN, linewidth=0.9, zorder=1)
        bos = np.isnan(deger)
        ax.scatter(xy[bos, 0], xy[bos, 1], s=alan[bos], color=BOS_DUGUM, edgecolors=YUZEY,
                   linewidths=1.2, zorder=2)
        sc = ax.scatter(xy[~bos, 0], xy[~bos, 1], s=alan[~bos], c=deger[~bos], cmap=cmap,
                        vmin=np.nanmin(deger), vmax=np.nanmax(deger), edgecolors=YUZEY,
                        linewidths=1.2, zorder=3)
        cb = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
        cb.set_label(etiket, color=IKINCIL)
        cb.outline.set_visible(False)
        cb.ax.tick_params(colors=SOLUK, labelcolor=IKINCIL)
        ax.set_title(alt_baslik, loc="left", color=MUREKKEP)
        ax.set_axis_off()
    fig.suptitle(baslik, x=0.01, ha="left", fontsize=11, color=MUREKKEP)
    fig.tight_layout()
    yol.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(yol, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return yol

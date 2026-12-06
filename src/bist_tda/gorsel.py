"""Rapor grafikleri (statik PNG, açık tema).

Kurallar: çift eksen yok; farklı ölçekteki seriler ortak zaman eksenli küçük paneller olarak
alt alta çizilir. Tek seri içeren panelde lejant yerine başlık seriyi adlandırır. Sıralı
büyüklükler tek tonlu, açıktan koyuya rampayla gösterilir; vaka pencereleri nötr gri bantlardır.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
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

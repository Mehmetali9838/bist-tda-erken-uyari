"""10. adım: grafik görüntüsü CNN'i (tek çalıştırma; protokol ayarlar.py'de kilitli).

Girdi: data/raw/isyatirim_hisse (scripts/11_hisse_indir.py). Süre: CPU'da birkaç saat.
Çıktı: reports/10_cnn.md, reports/10_cnn_ozet.csv, reports/10_cnn_egri.csv, reports/figures/10_cnn_ortalama.png,
       data/processed/cnn_tahminler.parquet
Kullanım (proje kökünde):  uv run python scripts/13_cnn.py
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from bist_tda import ayarlar, cnn_deney  # noqa: E402

AD = {"CNN": "CNN (grafik görüntüsü)", "L1": "L1 lojistik (fiyat özellikleri)", "L2": "L2 = L1 + 10 formasyon"}


def _f(x, d=4):
    return "—" if x is None or not np.isfinite(x) else f"{x:+.{d}f}".replace("-", "−")


def _b(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def ortalama_goruntu(test: pd.DataFrame, paket: np.ndarray, yol) -> None:
    q = test.groupby("tarih")["CNN"].rank(pct=True, method="first")
    ust, alt = np.flatnonzero(q.to_numpy() > 0.9), np.flatnonzero(q.to_numpy() <= 0.1)   # paket = test satırları
    rng = np.random.default_rng(ayarlar.TOHUM)
    ort = lambda i: cnn_deney.ac(paket[rng.choice(i, min(20000, len(i)), replace=False)]).mean(0)[0].numpy()  # noqa: E731
    a, b = ort(ust), ort(alt)
    fig, ax = plt.subplots(1, 3, figsize=(11, 4))
    for x, im, t, cm in ((ax[0], a, "CNN en üst %10 (yükseliş beklenen)", "Greys"),
                         (ax[1], b, "CNN en alt %10 (düşüş beklenen)", "Greys"),
                         (ax[2], a - b, "Fark (üst − alt)", "RdBu_r")):
        lim = np.abs(im).max() if cm == "RdBu_r" else None
        x.imshow(im, cmap=cm, vmin=-lim if lim else None, vmax=lim, aspect="auto", interpolation="nearest")
        x.set_title(t, fontsize=10)
        x.set_xticks([1, 30, 58], ["20 gün önce", "", "T"])
        x.set_yticks([])
    fig.suptitle("Test döneminde ortalama grafik görüntüsü (fiyat üstte, hacim altta)")
    fig.tight_layout()
    fig.savefig(yol, dpi=130)


def rapor(s, meta, egri, katsayi, sure) -> str:
    n = meta["bolum"].value_counts()
    L = ["# 10. adım: grafik görüntüsünden derin öğrenme (CNN) BIST'te getiri sıralar mı?", "",
         f"Protokol `src/bist_tda/ayarlar.py` (10. adım) içinde sonuçlardan önce kilitlendi; tek çalıştırma "
         f"({sure / 3600:.1f} saat).", "",
         "## Kurulum", "",
         f"* {meta.pay.nunique()} BIST payı, hassas OHLC ve toplam getiri endeksi (ham İş Yatırım alanlarından).",
         f"* Görüntü: son 20 işlem günü, 64 × 60 siyah-beyaz (ağırlıklı ortalama fiyat / yüksek–düşük / kapanış, "
         "20 günlük ortalama, hacim). Jiang, Kelly ve Xiu (2023) tarzı.",
         "* Hedef: önümüzdeki 5 günün getirisi o günün kesitsel medyanını aşar mı (piyasa etkisi arındırılmış).",
         f"* Örnek: eğitim {_b(n.get('egitim', 0))}, doğrulama {_b(n.get('dogrulama', 0))}, test "
         f"{_b(n.get('test', 0))} görüntü (test {ayarlar.CNN_TEST_BAS} sonrası).",
         f"* CNN: 3 evrişim bloğu (16/32/64), {ayarlar.CNN_TOHUM_SAYISI} tohumlu topluluk; en iyi turlar: "
         + ", ".join(str(int(t)) for t in egri.groupby("tohum").apply(
             lambda g: g.loc[g.dogrulama_kaybi.idxmin(), "tur"])) + ".",
         "* Ölçüt: günlük kesitsel Spearman korelasyonu (IC) skor ile gerçekleşen 5 günlük getiri arasında.", "",
         "## Ana sonuç (Holm, 3 hipotez)", "",
         "| Hipotez | Ortalama fark | %95 aralık | p | p (Holm) |", "|---|---:|---|---:|---:|"]
    for k, v in s["hipotez"].items():
        L.append(f"| {k} | {_f(v['fark'])} | [{_f(v['alt'])}, {_f(v['ust'])}] | {v['p']:.3f} | {v['p_holm']:.3f} |")
    L += ["", "## Modeller (test dönemi)", "",
          "| Model | Ortalama IC | IC > 0 gün oranı | AUC | İsabet | Üst − alt dilim (bp/5 gün) | %95 aralık | IC 2015–2020 | IC 2021–son |",
          "|---|---:|---:|---:|---:|---:|---|---:|---:|"]
    for r in s["ozet"].itertuples():
        L.append(f"| {AD[r.model]} | {_f(r.ic_ort)} | {r.ic_t_pozitif:.3f} | {r.auc:.4f} | {r.isabet:.4f} | "
                 f"{_f(r.dilim_bp, 1)} | [{_f(r.dilim_alt_bp, 1)}, {_f(r.dilim_ust_bp, 1)}] | {_f(r.ic_2015_2020)} | "
                 f"{_f(r.ic_2021_son)} |")
    L += ["", "Dilim farkı: her gün en yüksek skorlu %10 ile en düşük %10'un ortalama 5 günlük getiri farkı; işlem "
          "maliyeti, açığa satış kısıtı ve fiyat etkisi yok, sepetler örtüşür. Gerçekleştirilebilir getiri değildir.", "",
          "## Ne öğrendi?", "", "![Ortalama görüntüler](figures/10_cnn_ortalama.png)", "",
          "### L2 katsayıları (standartlaştırılmış, eğitim dönemi)", "", "| Özellik | Katsayı |", "|---|---:|"]
    for k, v in katsayi.items():
        L.append(f"| {k} | {_f(v, 3)} |")
    L += ["", "### Eğitim eğrileri", "", "| Tohum | Tur | Eğitim kaybı | Doğrulama kaybı | Süre (sn) |",
          "|---:|---:|---:|---:|---:|"]
    for r in egri.itertuples():
        L.append(f"| {r.tohum} | {r.tur} | {r.egitim_kaybi:.5f} | {r.dogrulama_kaybi:.5f} | {r.sure_sn:.0f} |")
    L += ["", "Rastgele tahminin kaybı log 2 = 0,69315.", ""]
    return "\n".join(L)


def main() -> int:
    t0 = time.time()
    torch.set_num_threads(12)
    log = lambda m: print(m, flush=True)    # noqa: E731
    meta, paket = cnn_deney.veri_seti(ayarlar.FORMASYON_HISSELER, kayit=log)
    log(f"Veri: {len(meta)} görüntü, {time.time() - t0:.0f} sn")
    e, d = (meta["bolum"] == "egitim").to_numpy(), (meta["bolum"] == "dogrulama").to_numpy()
    y = meta["y"].to_numpy(np.float32)
    tahmin, egriler = [], []
    for i in range(ayarlar.CNN_TOHUM_SAYISI):
        eg = cnn_deney.egit(paket[e], y[e], paket[d], y[d], tohum=ayarlar.TOHUM + i, kayit=log)
        egriler += eg.egri
        tahmin.append(cnn_deney._tahmin(eg.model, paket))
    meta["CNN"] = np.mean(tahmin, axis=0)
    meta["L1"], _ = cnn_deney.lojistik(meta, cnn_deney.L1_OZELLIK)
    meta["L2"], katsayi = cnn_deney.lojistik(meta, cnn_deney.L1_OZELLIK + ayarlar.FORMASYONLAR)
    meta.to_parquet(ayarlar.ISLENMIS / "cnn_tahminler.parquet")
    test = meta[meta["bolum"] == "test"]
    s = cnn_deney.degerlendir(test, ["CNN", "L1", "L2"])
    egri = pd.DataFrame(egriler)
    egri.to_csv(ayarlar.RAPOR / "10_cnn_egri.csv", index=False)
    s["ozet"].to_csv(ayarlar.RAPOR / "10_cnn_ozet.csv", index=False)
    (ayarlar.RAPOR / "figures").mkdir(exist_ok=True)
    ortalama_goruntu(test, paket[(meta["bolum"] == "test").to_numpy()], ayarlar.RAPOR / "figures" / "10_cnn_ortalama.png")
    (ayarlar.RAPOR / "10_cnn.md").write_text(rapor(s, meta, egri, katsayi, time.time() - t0), encoding="utf-8")
    log("Bitti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""8. adım: geriye dönük testler, ACI garantisi, GARCH ve rejim filtrelerinde ileriye bakmama, özellik seçimi."""

import numpy as np
import pandas as pd
import pytest

from bist_tda import ayarlar, rejim, risk
from bist_tda.dogrulama import Blok


def test_kupiec_ve_christoffersen():
    e = np.zeros(1000, int)
    e[::100] = 1                                          # tam %1, dağınık
    assert risk.kupiec(e, 0.01)["p_uc"] == pytest.approx(1.0)
    assert risk.christoffersen(e, 0.01)["p_ind"] > 0.5
    k = np.zeros(1000, int)
    k[500:510] = 1                                        # aynı sayıda aşım, tek kümede
    c = risk.christoffersen(k, 0.01)
    assert c["ardisik_asim"] == 9 and c["p_ind"] < 1e-6
    assert risk.kupiec(np.r_[np.ones(50), np.zeros(950)].astype(int), 0.01)["p_uc"] < 1e-6


def test_pinball_dogru_nicelikte_en_kucuk():
    x = np.random.default_rng(0).standard_t(5, 20000)
    adaylar = np.linspace(-6, 0, 121)
    kayip = [risk.pinball(x, np.full_like(x, q), 0.05).mean() for q in adaylar]
    assert adaylar[int(np.argmin(kayip))] == pytest.approx(np.quantile(x, 0.05), abs=0.06)


def test_aci_rejim_degisiminde_kapsamayi_korur():
    """Oynaklık yarıda 2 katına çıkıyor, FHS'nin σ'sı bunu bilmiyor: sabit seviye kapsamı kaçırır, ACI tutturur."""
    rng = np.random.default_rng(1)
    n = 4000
    r = rng.normal(size=n) * np.r_[np.ones(n // 2), 2 * np.ones(n // 2)]
    z = [rng.normal(size=2000)]
    mu, sigma, blok = np.zeros(n), np.ones(n), np.zeros(n, int)
    var, seviye = risk.aci(r, mu, sigma, z, blok, 0.05, gamma=0.005)
    sabit = mu + sigma * np.quantile(z[0], 0.05)
    assert abs((r < var).mean() - 0.05) <= (1 + 0.005) / (0.005 * n) + 1e-12      # teorik sınır
    assert abs((r < var).mean() - 0.05) < 0.01 and (r < sabit).mean() > 0.08
    assert seviye[-1] < 0.05                               # yüksek oynaklıkta seviye düştü


def test_garch_sigmasi_ileriye_bakmaz():
    rng = np.random.default_rng(2)
    r = rng.standard_t(6, 1500) * 1.2
    b = Blok(0, 999, 1030, 1200)
    g1 = risk.garch_blok(r, b)
    r2 = r.copy()
    r2[1100] = 25.0                                        # test içinde bir şok
    g2 = risk.garch_blok(r2, b)
    k = 1100 - b.test_bas
    assert np.allclose(g1.sigma[: k + 1], g2.sigma[: k + 1])   # σ_1100 r_1100'den önce bilinir
    assert g2.sigma[k + 1] > g1.sigma[k + 1]
    assert g1.mu == g2.mu and len(g1.z) == 1000


def test_var_tahminleri_duman():
    rng = np.random.default_rng(3)
    t = pd.bdate_range("2014-01-01", "2019-06-30")
    d = risk.var_tahminleri(pd.Series(rng.standard_t(5, len(t)), index=t))
    assert d.index[0] >= pd.Timestamp(ayarlar.TEST_BASLANGIC)
    for a in ayarlar.RISK_ALFALAR:
        for m in risk.VAR_MODELLERI:
            assert d[f"{m}_{a}"].notna().all() and (d[f"{m}_{a}"] < 0).all()
    assert (d["V1_0.01"] < d["V1_0.05"]).all()


def _iki_rejim(n=1500, tohum=4):
    rng = np.random.default_rng(tohum)
    z = np.convolve(rng.normal(size=n + 20), np.ones(20) / np.sqrt(20), "valid")[:n]
    s, r = np.zeros(n, int), np.zeros(n)
    for t in range(1, n):
        p_gergin = 1 / (1 + np.exp(-(-3 + 2.5 * z[t - 1] + 4 * s[t - 1])))
        s[t] = rng.random() < p_gergin
        r[t] = rng.normal(0, 3 if s[t] else 0.8)
    return r, z, s


def test_tvtp_isareti_ve_filtre_nedenselligi():
    r, z, s = _iki_rejim()
    zl = np.r_[0.0, z[:-1]]
    prm = rejim.kestir(r[:1200], zl[:1200], 0, arama=5)
    f = rejim.filtrele(r, zl, prm)
    assert np.sqrt(f.s2[f.gergin]) > 2 and np.sqrt(f.s2[1 - f.gergin]) < 1.2
    assert np.corrcoef(f.filtre[:, f.gergin], s)[0, 1] > 0.7
    ad = rejim._model(r[:10], np.zeros(10)).param_names
    b = prm[ad.index(f"p[{f.gergin}->0].tvtp1")]
    assert (-b if f.gergin == 1 else b) > 0                 # z yükselince gergin rejim kalıcılaşır
    r2 = r.copy()
    r2[1300] += 20
    f2 = rejim.filtrele(r2, zl, prm)
    assert np.allclose(f.ongoru[:1301], f2.ongoru[:1301])   # π_{t|t−1}, r_t'yi görmez
    assert np.allclose(f.filtre[:1300], f2.filtre[:1300])
    assert np.isfinite(rejim.log_skor(r, f)).all()


def test_topolojik_secim_yalniz_egitimle():
    rng = np.random.default_rng(5)
    t = pd.bdate_range("2015-01-01", periods=1200)
    r = pd.Series(rng.normal(size=1200), index=t)
    v = rejim.gelecek_oynaklik(r)
    topo = pd.DataFrame({"gurultu": rng.normal(size=1200), "bilgili": v.fillna(0) + 0.3 * rng.normal(size=1200)},
                        index=t)
    assert rejim.topolojik_sec(topo, v, t[:800])[0] == "bilgili"
    topo.loc[t[900]:, "gurultu"] = v.loc[t[900]:].fillna(0) * 100   # yalnız testte bilgili olan özellik
    assert rejim.topolojik_sec(topo, v, t[:800])[0] == "bilgili"


def test_rejim_calistir_duman(monkeypatch):
    monkeypatch.setattr(ayarlar, "REJIM_ARAMA", 2)
    r, z, _ = _iki_rejim(1400, 6)
    t = pd.bdate_range("2013-01-01", periods=1400)
    while t[-1] < pd.Timestamp("2018-09-01"):
        t = t.append(pd.bdate_range(t[-1] + pd.Timedelta(days=1), periods=1))
    r = np.r_[r, _iki_rejim(len(t) - 1400, 7)[0]]
    rs = pd.Series(r, index=t)
    topo = pd.DataFrame({"a": np.random.default_rng(8).normal(size=len(t)),
                         "b": rs.abs().rolling(10).mean().bfill()}, index=t)
    ov = np.log(rs.rolling(20).std()).bfill()
    s = rejim.calistir(rs, topo, ov, kayit=lambda m: None)
    assert s.tablo.index[0] >= pd.Timestamp(ayarlar.TEST_BASLANGIC)
    for k in rejim.REJIM_MODELLERI:
        g = s.tablo[f"gergin_{k}"]
        assert s.tablo[f"LS_{k}"].notna().all() and g.between(0, 1).all(), (g.min(), g.max())
    assert {"R2_ozellik", "R1_b_gergin", "R2_b_gergin"} <= set(s.bloklar[0])

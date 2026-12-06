"""Topolojik özetlerin matematiği: kapalı formlar bağımsız uygulamalarla (persim) karşılaştırılır."""

import numpy as np
import pandas as pd
import pytest

from bist_tda import ayarlar, egrilik, mapper, ozellikler, topoloji


def _rastgele_diyagram(rng, n):
    b = rng.uniform(0, 1, n)
    return np.column_stack([b, b + rng.exponential(0.3, n)])


# --- landscape, entropi, Betti ---------------------------------------------------------------------

@pytest.mark.parametrize("p", [1, 2])
def test_landscape_kapali_form_persim_ile_ayni(p):
    from persim.landscapes import PersLandscapeExact
    dgm = _rastgele_diyagram(np.random.default_rng(1), 12)
    beklenen = PersLandscapeExact(dgms=[np.empty((0, 2)), dgm], hom_deg=1).p_norm(p=p)
    assert topoloji.landscape_normu(dgm, p) == pytest.approx(beklenen, rel=1e-9)


def test_landscape_L1_omur_karesi_bolu_dort():
    dgm = np.array([[0.0, 2.0], [1.0, 1.5]])
    assert topoloji.landscape_normu(dgm, 1) == pytest.approx((4 + 0.25) / 4)


def test_entropi_olcekten_bagimsiz_ve_esit_omurde_ln_n():
    dgm = _rastgele_diyagram(np.random.default_rng(2), 8)
    assert topoloji.kalici_entropi(dgm) == pytest.approx(topoloji.kalici_entropi(7.3 * dgm))
    esit = np.column_stack([np.arange(5.0), np.arange(5.0) + 1])
    assert topoloji.kalici_entropi(esit) == pytest.approx(np.log(5))
    assert topoloji.kalici_entropi(np.empty((0, 2))) == 0.0


def test_betti_maks_izgarayla_uyumlu():
    dgm = _rastgele_diyagram(np.random.default_rng(3), 30)
    izgara = np.unique(dgm.ravel())  # β yalnızca olay noktalarında değişir
    assert topoloji.betti_maks(dgm) == topoloji.betti_egrisi(dgm, izgara).max()
    # [b, d) yarı açık: biri öldüğü anda diğeri doğuyorsa aynı anda yaşamazlar
    assert topoloji.betti_maks(np.array([[0.0, 1.0], [1.0, 2.0]])) == 1


def test_cember_tek_belirgin_h1_cubugu_verir():
    aci = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    X = np.column_stack([np.cos(aci), np.sin(aci)])
    h0, h1 = topoloji.diyagramlar(X)
    assert len(h1) >= 1
    assert topoloji.omurler(h1).max() > 1.0  # yarıçap 1'lik döngü uzun yaşar
    assert len(h0) == 59                     # 60 nokta → 59 sonlu H0 çubuğu


# --- Wasserstein -----------------------------------------------------------------------------------

def test_wasserstein_oklid_zeminde_persim_ile_ayni():
    import persim  # persim: W_1, Öklid zemin metriği
    rng = np.random.default_rng(4)
    A, B = _rastgele_diyagram(rng, 9), _rastgele_diyagram(rng, 6)
    assert topoloji.wasserstein(A, B, p=1, zemin=2) == pytest.approx(persim.wasserstein(A, B), rel=1e-9)


def test_wasserstein_tek_nokta_elle():
    A, B = np.array([[0.0, 1.0]]), np.array([[0.2, 1.5]])
    # eşleme maliyeti max(0.2, 0.5)=0.5; ikisini de köşegene atmak 0.5 + 0.65 → eşleme kazanır
    assert topoloji.wasserstein(A, B, p=1) == pytest.approx(0.5)
    assert topoloji.wasserstein(A, np.empty((0, 2)), p=1) == pytest.approx(0.5)


def test_wasserstein_temel_ozellikler():
    rng = np.random.default_rng(5)
    A, B = _rastgele_diyagram(rng, 7), _rastgele_diyagram(rng, 4)
    bos = np.empty((0, 2))
    assert topoloji.wasserstein(A, A) == pytest.approx(0, abs=1e-12)
    assert topoloji.wasserstein(A, B) == pytest.approx(topoloji.wasserstein(B, A))
    beklenen = np.sqrt(((topoloji.omurler(A) / 2) ** 2).sum())  # her nokta köşegene
    assert topoloji.wasserstein(A, bos) == pytest.approx(beklenen)
    assert topoloji.wasserstein(bos, bos) == 0.0


# --- gömme, korelasyon uzaklığı, Forman–Ricci --------------------------------------------------------

def test_takens_gomme():
    E = topoloji.takens(np.arange(6.0), boyut=3, gecikme=2)
    assert E.tolist() == [[4, 2, 0], [5, 3, 1]]  # (x_t, x_{t−2}, x_{t−4})


def test_korelasyon_uzakligi():
    rng = np.random.default_rng(6)
    z = rng.normal(size=100)
    R = np.column_stack([z, 2 * z + 1, -z, rng.normal(size=100)])
    rho, D = topoloji.korelasyon_uzakligi(R)
    assert D[0, 1] == pytest.approx(0, abs=1e-7)   # ρ = 1
    assert D[0, 2] == pytest.approx(2)             # ρ = −1
    assert np.allclose(D, D.T) and np.all(np.diag(D) == 0)


def test_forman_esit_agirlikta_4_eksi_dereceler():
    n = 6
    rho = np.full((n, n), 0.8)
    np.fill_diagonal(rho, 1)
    sonuc = egrilik.forman_ricci(rho, esik=0.5)    # tam graf K6: deg = 5
    assert sonuc["forman_ort"] == pytest.approx(4 - 5 - 5)
    assert sonuc["forman_yogunluk"] == 1.0
    assert np.isnan(egrilik.forman_ricci(rho, esik=0.9)["forman_ort"])  # kenar yok


# --- kayan pencere: sızıntı yok -------------------------------------------------------------------

def _sentetik_getiri(n=130, tohum=7):
    rng = np.random.default_rng(tohum)
    sutunlar = list(dict.fromkeys([*ayarlar.NOKTA_BULUTU_ENDEKSLERI, *ayarlar.AG_ENDEKSLERI, "USDTRY"]))
    ortak = rng.normal(0, 0.01, (n, 1))
    veri = ortak + rng.normal(0, 0.01, (n, len(sutunlar)))
    tarih = pd.bdate_range("2014-09-01", periods=n)  # analiz başlangıcından önce ~85 gün var
    return pd.DataFrame(veri, index=tarih, columns=sutunlar)


def test_gelecekteki_getiriler_bugunku_ozellikleri_degistirmez():
    g = _sentetik_getiri()
    t0 = g.index[100]
    once = ozellikler.hesapla(g, kayit=lambda _: None).ozellikler

    bozuk = g.copy()
    bozuk.loc[bozuk.index > t0] *= 50  # t0'dan sonrası tamamen değişiyor
    sonra = ozellikler.hesapla(bozuk, kayit=lambda _: None).ozellikler

    pd.testing.assert_frame_equal(once.loc[:t0], sonra.loc[:t0])
    assert not np.allclose(once.loc[g.index[110], "nb_ham_h1_L1"], sonra.loc[g.index[110], "nb_ham_h1_L1"])


def test_ozellik_tablosu_ve_diyagram_tablosu_tutarli():
    g = _sentetik_getiri()
    sonuc = ozellikler.hesapla(g, kayit=lambda _: None)
    oz = sonuc.ozellikler
    assert oz.index[0] == g.index[ayarlar.PENCERE - 1]     # ilk tam pencere
    assert oz["hiz_nb_ham_h1"].isna().sum() == 1           # yalnızca ilk günün öncesi yok
    t = oz.index[20]
    h1 = ozellikler.diyagram_oku(sonuc.diyagramlar, t, "nb_ham", 1)
    assert oz.loc[t, "nb_ham_h1_L1"] == pytest.approx(topoloji.landscape_normu(h1, 1))
    assert 0 < sonuc.forman_esigi < 1


# --- Mapper ---------------------------------------------------------------------------------------

def test_mapper_ayri_kumeleri_ayri_tutar():
    rng = np.random.default_rng(8)
    X = np.r_[rng.normal(0, 0.1, (100, 2)), rng.normal([5, 0], 0.1, (100, 2))]
    g = mapper.mapper(X, lens=X[:, 0], n_aralik=6, ortusme=0.3, eps=0.5)
    sol = {i for i, d in enumerate(g.dugumler) if d.max() < 100}
    sag = {i for i, d in enumerate(g.dugumler) if d.min() >= 100}
    assert sol and sag and len(sol | sag) == len(g.dugumler)
    assert not any((i in sol) != (j in sol) for i, j in g.kenarlar)


def test_mapper_iki_boyutlu_mercek_ve_bilesenler():
    rng = np.random.default_rng(9)
    X = np.r_[rng.normal(0, 0.1, (150, 2)), rng.normal([5, 5], 0.1, (150, 2))]
    g = mapper.mapper(X, lens=X, n_aralik=4, ortusme=0.3, eps=0.5)
    gruplar = mapper.bilesenler(len(g.dugumler), g.kenarlar)
    assert len(gruplar) == 2                       # iki ayrı küme → iki bileşen
    assert all(len(e) == 2 for e in g.eleman)      # örtü elemanları dikdörtgen

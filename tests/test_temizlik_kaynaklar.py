"""Temizlik kuralları ve kaynak çözümleyicileri (ağ kullanmaz)."""

import json

import numpy as np
import pandas as pd
import pytest

from bist_tda import ham_depo, temizlik
from bist_tda.kaynaklar import KaynakHatasi, cboe, cds, isyatirim, yahoo


# --- temizlik ---------------------------------------------------------------------------------

def test_hafta_sonu_satiri_atilir():
    s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2015-11-27", "2015-11-28", "2015-11-30"]))
    temiz, atilan = temizlik.hafta_sonu_at(s)
    assert list(atilan.strftime("%Y-%m-%d")) == ["2015-11-28"]  # cumartesi
    assert len(temiz) == 2


@pytest.mark.parametrize("saat_utc, atilir", [("12:00", True), ("15:45", False)])
def test_bist_bugun_satiri_kapanis_kesinlesmeden_atilir(saat_utc, atilir):
    # İstanbul = UTC+3: 12:00 UTC = 15:00 (seans içi), 15:45 UTC = 18:45 (kesin)
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-03", "2026-12-04"]))
    simdi = pd.Timestamp(f"2026-12-04 {saat_utc}", tz="UTC")
    _, atilan = temizlik.tamamlanmamis_gunleri_at(s, simdi, bist=True)
    assert (len(atilan) == 1) is atilir


def test_makro_bugun_satiri_her_zaman_atilir():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2026-12-03", "2026-12-04"]))
    _, atilan = temizlik.tamamlanmamis_gunleri_at(s, pd.Timestamp("2026-12-04 20:00", tz="UTC"),
                                                  bist=False)
    assert len(atilan) == 1


def test_olcek_hatasi_islemi_durdurur():
    g = pd.bdate_range("2014-01-01", periods=4)
    s = pd.Series([1000.0, 1010.0, 10.1, 10.2], index=g)  # 100 kat düşüş = ölçek hatası
    with pytest.raises(ValueError, match="ölçek hatası"):
        temizlik.temizle(s, "XTEST", "test", simdi=pd.Timestamp("2026-01-01", tz="UTC"))


# --- İş Yatırım ---------------------------------------------------------------------------------

def _ms(utc_metin):
    return int(pd.Timestamp(utc_metin, tz="UTC").timestamp() * 1000)


def test_isyatirim_zaman_damgasi_istanbul_gunune_cevrilir():
    ham = json.dumps({"data": [
        [_ms("2014-11-30 22:00"), 861.47],   # 2014-12-01 00:00 +02:00 (2016 öncesi kış saati)
        [_ms("2015-06-30 21:00"), 820.00],   # 2015-07-01 00:00 +03:00 (yaz saati)
        [_ms("2026-12-03 21:00"), 10922.5],  # 2026-12-04 00:00 +03:00
    ]}).encode()
    s = isyatirim.coz(ham)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2014-12-01", "2015-07-01", "2026-12-04"]
    assert s.iloc[-1] == 10922.5


def test_isyatirim_gece_yarisi_olmayan_damga_reddedilir():
    ham = json.dumps({"data": [[_ms("2026-12-04 06:00"), 1.0]]}).encode()  # İstanbul 09:00
    with pytest.raises(KaynakHatasi):
        isyatirim.coz(ham)


# --- Cboe, Yahoo, CDS ------------------------------------------------------------------------------

def test_cboe_coz():
    ham = b"DATE,OPEN,HIGH,LOW,CLOSE\n12/03/2026,18.6,21.9,18.1,18.46\n12/04/2026,21.5,22.4,19.0,21.67\n"
    s = cboe.coz(ham)
    assert s.loc["2026-12-04"] == pytest.approx(21.67)


def _yahoo_ham(tz, utc_damgalar, kapanislar):
    return json.dumps({"chart": {"error": None, "result": [{
        "meta": {"exchangeTimezoneName": tz},
        "timestamp": [int(pd.Timestamp(d, tz="UTC").timestamp()) for d in utc_damgalar],
        "indicators": {"quote": [{"close": kapanislar}]}}]}}).encode()


def test_yahoo_coz_borsa_saat_diliminde_yerel_gunu_kullanir():
    # Londra kışın UTC+0, yazın UTC+1: yaz çubuğu bir önceki günün 23:00 UTC'sinde başlar
    ham = _yahoo_ham("Europe/London",
                     ["2026-07-01 23:00", "2026-12-04 00:00", "2026-12-05 00:00"],
                     [40.1, 50.98, None])
    s = yahoo.coz(ham)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-07-02", "2026-12-04"]  # None atılır
    assert s.loc["2026-12-04"] == pytest.approx(50.98)


def test_yahoo_bist_endeksi_seans_acilisi_damgasi_istanbul_gunu():
    # BIST çubuğu seans açılışıyla damgalanır: 07:00 UTC = 10:00 İstanbul
    ham = _yahoo_ham("Europe/Istanbul", ["2026-12-03 07:00", "2026-12-04 07:00"], [10850.0, 10922.5])
    s = yahoo.coz(ham)
    assert list(s.index.strftime("%Y-%m-%d")) == ["2026-12-03", "2026-12-04"]


def test_cds_ingilizce_ve_turkce_bicim(tmp_path):
    en = tmp_path / "en.csv"
    en.write_text('"Date","Price","Open","High","Low","Change %"\n'
                  '"12/04/2026","1,245.30","1,240.00","1,250.00","1,230.00","0.43%"\n'
                  '"12/03/2026","240.00","239.00","241.00","238.00","-0.20%"\n', encoding="utf-8")
    tr = tmp_path / "tr.csv"
    tr.write_text('"Tarih","Şimdi","Açılış","Yüksek","Düşük","Fark %"\n'
                  '"04.12.2026","1.245,30","1.240,00","1.250,00","1.230,00","0,43%"\n'
                  '"03.12.2026","240,00","239,00","241,00","238,00","-0,20%"\n', encoding="utf-8-sig")
    for yol in (en, tr):
        s = cds.oku(yol)
        assert s.loc["2026-12-04"] == pytest.approx(1245.30)
        assert s.loc["2026-12-03"] == pytest.approx(240.0)


def test_cds_dosyasi_yoksa_none(tmp_path):
    assert cds.oku(tmp_path / "yok.csv") is None


# --- ham depo ------------------------------------------------------------------------------------

def test_ham_depo_kaydet_oku_manifest(tmp_path):
    ham_depo.kaydet("yahoo", "USDTRY=X.json", b"abc", {"sembol": "USDTRY=X"}, kok=tmp_path)
    assert ham_depo.oku("yahoo", "USDTRY=X.json", kok=tmp_path) == b"abc"
    kayit = ham_depo.manifest(tmp_path)["yahoo/USDTRY_X.json"]
    assert kayit["sembol"] == "USDTRY=X" and kayit["bayt"] == 3 and len(kayit["sha256"]) == 64

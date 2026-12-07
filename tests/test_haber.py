"""GDELT kaynağı ve deposu: Türkiye süzgeci, aynen saklama, toplamlar, kaldığı yerden sürme."""

import gzip
import io
import zipfile

import pytest

from bist_tda import haber_depo
from bist_tda.kaynaklar import KaynakHatasi, gdelt


def _satir(yer=b"", a1=b"", a2=b"", bahsedilme=b"3") -> bytes:
    alan = [b"x"] * gdelt.SUTUN_SAYISI
    alan[gdelt.YER_ULKE], alan[gdelt.AKTOR1_ULKE], alan[gdelt.AKTOR2_ULKE] = yer, a1, a2
    alan[gdelt.BAHSEDILME] = bahsedilme
    return b"\t".join(alan) + b"\n"


def _zip(satirlar: list[bytes]) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("20200101.export.CSV", b"".join(satirlar))
    return b.getvalue()


def test_turkiye_suzgeci_satirlari_aynen_saklar_ve_toplamlari_sayar():
    tr1, tr2, tr3 = _satir(yer=b"TU"), _satir(a1=b"TUR", bahsedilme=b"5"), _satir(a2=b"TUR")
    diger = [_satir(yer=b"US", a1=b"USA"), _satir(yer=b"GR", a1=b"GRC", bahsedilme=b"10")]
    oz = gdelt.coz(_zip([tr1, diger[0], tr2, diger[1], tr3]))
    assert gzip.decompress(oz.turkiye_satirlari) == tr1 + tr2 + tr3
    assert (oz.turkiye_satir, oz.toplam_satir, oz.toplam_bahsedilme) == (3, 5, 3 + 3 + 5 + 10 + 3)


def test_bozuk_sema_hata_verir():
    with pytest.raises(KaynakHatasi):
        gdelt.coz(_zip([b"a\tb\tc\n"]))


def test_depo_kaldigi_yerden_surer_ve_yok_gunleri_tekrar_istemez(tmp_path):
    istenen = []

    def sahte(gun):
        istenen.append(gun)
        if gun == "20200102":
            raise gdelt.GunYok(gun)
        if gun == "20200103" and istenen.count(gun) == 1:
            raise KaynakHatasi("geçici")
        return _zip([_satir(yer=b"TU"), _satir(yer=b"US")])

    s1 = haber_depo.indir("2020-01-01", "2020-01-03", bekleme=0, indirici=sahte, k=tmp_path, kayit=lambda m: None)
    assert s1 == {"tamam": 1, "yok": 1, "hata": 1, "atlandi": 0}
    s2 = haber_depo.indir("2020-01-01", "2020-01-03", bekleme=0, indirici=sahte, k=tmp_path, kayit=lambda m: None)
    assert s2 == {"tamam": 1, "yok": 0, "hata": 0, "atlandi": 2}
    assert istenen == ["20200101", "20200102", "20200103", "20200103"]
    m = haber_depo.manifest(tmp_path)
    assert m["20200101"]["toplam_satir"] == 2 and m["20200102"]["durum"] == "yok"
    assert haber_depo.gun_yolu("20200103", tmp_path).exists()

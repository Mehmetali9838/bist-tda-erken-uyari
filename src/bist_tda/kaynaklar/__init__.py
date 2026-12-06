"""Veri kaynakları. Her modülün iki işi vardır:

* ``indir(...) -> bytes``: kaynaktan ham yanıtı alır (ağ erişimi burada, yalnızca burada).
* ``coz(ham) -> pd.Series``: ham yanıtı, indeksi tz'siz günlük tarih (``datetime64[ns]``) olan
  bir kapanış serisine çevirir. Ağ kullanmaz; bu yüzden test edilebilir.
"""


class KaynakHatasi(RuntimeError):
    """Kaynak yanıt vermedi ya da beklenmeyen biçimde yanıt verdi."""

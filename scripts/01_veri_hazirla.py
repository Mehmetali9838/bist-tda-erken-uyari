"""1. adım: veriyi indir, temizle, log getiriye çevir, hedefi oluştur.

Kullanım (proje kökünde):
    uv run python scripts/01_veri_hazirla.py              # ham depo varsa onu kullanır, eksikleri indirir
    uv run python scripts/01_veri_hazirla.py --yenile     # tüm kaynakları yeniden indirir
    uv run python scripts/01_veri_hazirla.py --cevrimdisi # yalnızca ham depodan kurar (ağ yok)
"""

from __future__ import annotations

import argparse
import sys

from bist_tda import ayarlar, veri_seti
from bist_tda.kaynaklar import KaynakHatasi


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yenile", action="store_true", help="ham veriyi kaynaklardan yeniden indir")
    ap.add_argument("--cevrimdisi", action="store_true", help="ağa çıkma, yalnızca ham depoyu kullan")
    ap.add_argument("--capraz-kontrol-yok", action="store_true",
                    help="Yahoo XU100 ile çapraz kontrolü atla")
    args = ap.parse_args()

    try:
        vs = veri_seti.olustur(yenile=args.yenile, cevrimdisi=args.cevrimdisi,
                               capraz_kontrol=not args.capraz_kontrol_yok,
                               kayit=lambda m: print(m, flush=True))
    except (KaynakHatasi, FileNotFoundError, ValueError) as hata:
        print(f"\nHATA: {hata}", file=sys.stderr)
        return 1

    yollar = veri_seti.kaydet(vs)
    y = vs.hedef["y"].loc[ayarlar.ANALIZ_BASLANGIC:].dropna()
    print(f"\nBIST paneli: {vs.kapanis.shape[0]} gün × {vs.kapanis.shape[1]} endeks")
    print(f"Makro: {list(vs.makro.columns)}")
    print(f"Ana hedef y ({ayarlar.ANALIZ_BASLANGIC}+): {len(y)} etiketli gün, {int(y.sum())} pozitif "
          f"(%{100 * y.mean():.1f})")
    print("Yazılan dosyalar:")
    for yol in yollar:
        print(f"  {yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

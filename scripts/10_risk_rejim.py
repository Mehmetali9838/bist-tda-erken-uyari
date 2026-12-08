"""8. adım: konformal VaR (24 endeks) ve topolojik Markov rejimi (XU100); rapor reports/08_risk_rejim.md."""

from __future__ import annotations

import pickle

import pandas as pd

from bist_tda import ayarlar, risk_raporu


def main() -> int:
    log = lambda m: print(m, flush=True)  # noqa: E731
    var, rj, etiket = risk_raporu.calistir(log)
    p = ayarlar.ISLENMIS
    with open(p / "risk_rejim_sonucu.pkl", "wb") as f:
        pickle.dump({"var": var, "rejim": rj, "etiket": etiket}, f)
    ol = risk_raporu.olcutler(var, rj, etiket)
    fiyat = pd.read_parquet(p / "bist_kapanis.parquet")[ayarlar.RISK_ANA]
    yol = ayarlar.RAPOR / "08_risk_rejim.md"
    yol.write_text(risk_raporu.olustur(var, rj, ol, fiyat, ayarlar.RAPOR / "figures"), encoding="utf-8")
    print(f"Yazıldı: {yol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import numpy as np, pandas as pd
def load_all(D="."):
    soket = pd.read_csv(f"{D}/sarj_istasyon_soket (2).csv", encoding="utf-8-sig")
    ist = pd.read_csv(f"{D}/existing_chargers_istanbul (1).csv", sep=";", encoding="utf-8-sig", dtype=str)
    fx = lambda s: (lambda r: float(r[:2] + "." + r[2:]))(str(s).replace(".", "").strip())
    ist["lon"] = ist["lon"].map(fx); ist["lat"] = ist["lat"].map(fx)
    ha = ist[ist["hizmet_sekli"] == "HALKA_ACIK"].reset_index(drop=True)
    ad = pd.read_csv(f"{D}/candidate_pois_clean (2).csv", encoding="utf-8-sig")
    t = pd.read_csv(f"{D}/traffic_density_202501.csv (2).csv", encoding="utf-8-sig")
    t = t[t["hours_observed"] >= 100].reset_index(drop=True)
    sk = soket.groupby("ISTASYON_NO")["SOKET_GUCU"].apply(lambda s: np.array(s, float))
    socks = [sk.get(no, np.array([22.0, 22.0])) for no in ha["istasyon_no"]]
    return ha, ad, t, socks
def gunluk_ve_profil(t, D="."):
    idx = {g: j for j, g in enumerate(t["GEOHASH"])}
    G = np.zeros((31, len(t))); hp = np.zeros((2, 24)); nd = np.zeros(2)
    for ch in pd.read_csv(f"{D}/traffic_density_202501.csv", chunksize=300_000, encoding="utf-8-sig",
                          usecols=["DATE_TIME", "GEOHASH", "NUMBER_OF_VEHICLES"]):
        ch = ch[ch["GEOHASH"].isin(idx)]; dt = pd.to_datetime(ch["DATE_TIME"])
        np.add.at(G, (dt.dt.day.values - 1, ch["GEOHASH"].map(idx).values), ch["NUMBER_OF_VEHICLES"].values)
        np.add.at(hp, ((dt.dt.dayofweek >= 5).astype(int).values, dt.dt.hour.values), ch["NUMBER_OF_VEHICLES"].values)
    dow = (pd.Timestamp("2025-01-01").dayofweek + np.arange(31)) % 7
    we = (dow >= 5).astype(int); daily = G.sum(1)
    gun_carpani = np.array([daily[we == 0].mean(), daily[we == 1].mean()]) / daily.mean()
    prof = hp / hp.sum(1, keepdims=True)
    return G, gun_carpani, prof
def saat_oranlari(gun_carpani, prof, gunler):
    """gunler: simüle edilen günlerin haftanın günü (0=Pzt). Çıktı: saat başına aylık talep payı."""
    r = []
    for d in gunler:
        w = int(d >= 5); r.extend(gun_carpani[w] * prof[w] / 30)
    return np.array(r)

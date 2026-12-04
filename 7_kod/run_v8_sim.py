import sys, time, numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, ".")
from prep import load_all, gunluk_ve_profil, saat_oranlari
from sim_core_v8 import simulate, haversine_matrix
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
import os
OPT = "."; OUT = "."
ha, ad, t, socks = load_all()
G, gc, prof = gunluk_ve_profil(t)
v = t.total_vehicles.values.astype(float); D0 = 774717; alpha = D0 / v.sum()
_ep = pd.read_csv("epdk_saatlik_profil.csv")["Oran"].values; _ep = _ep / _ep.sum()   # EPDK saatlik şarj profili, Ağustos–Ekim 2026 ortalaması
_gc = pd.read_csv("epdk_gun_carpani.csv")["Carpan"].values                              # EPDK haftanın günü çarpanı (Pzt..Paz, ortalama 1)
HR = np.concatenate([_gc[d] * _ep / 30 for d in [6, 0, 1, 2, 3, 4, 5, 6]])              # Pazar ısınma + Pzt..Paz
# Eski (trafik profili) için: HR = saat_oranlari(gc, prof, [6, 0, 1, 2, 3, 4, 5, 6])
cxy = t[["lat", "lon"]].values
PRM = dict(R_KM=1.5, BETA_KM=1.5, DELTA_DC=0.5, GAMMA_SOKET=0.5, CV_E=0.75, E_CARPAN_MAKS=3.0,
           E_AC=19.5, E_DC=28.9, AC_ARAC_KW=11, DC_ARAC_KW=130, F_AC=0.692, F_DC=0.593, SABIT_DK=5,
           SABIR_DK=10, BALK_KAT=1, MAKS_DENEME=2, YONLENME_OLAS=0.6, DK_PER_KM=3, WARMUP_SAAT=24, PIK_SAATLER=[17, 18, 19, 20])
ETA = 0.33
ACS, DCS = np.array([22.0, 22, 22, 22]), np.array([120.0, 120, 22, 22])
key = {(round(a, 6), round(b, 6)): i for i, (a, b) in enumerate(zip(ad.lat, ad.lon))}
def plan(tag, col):
    d = pd.read_csv(f"{OPT}/secilen_istasyonlar_v8_{tag}.csv"); d = d[d[col] == 1]
    return [key[(round(a, 6), round(b, 6))] for a, b in zip(d.lat, d.lon)]
TAGS = os.environ.get("TAGS", "AC50,AC200,DC200").split(","); NPROC = int(os.environ.get("NPROC", "2")); SUF = os.environ.get("SUF", "")
DUY = os.environ.get("DUY", "1") == "1"
PLANLAR = {"Sadece mevcut": ([], ACS, 88.0)} if os.environ.get("MEVCUT", "1") == "1" else {}
for tag, nm, sk, kw in [x for x in [("AC50", "P=50 AC", ACS, 88.0), ("AC200", "P=200 AC", ACS, 88.0), ("DC200", "P=200 DC", DCS, 284.0)] if x[0] in TAGS]:
    for col, cn in [("bugun", "Bugün"), ("EV", "EV"), ("RP", "RP")]:
        PLANLAR[f"{nm} | {cn}"] = (plan(tag, col), sk, kw)
BOLGE = t["GEOHASH"].str[:5].astype("category").cat.codes.values; NB = BOLGE.max() + 1
AY = np.array([710354, 921720, 828988, 756309, 692922, 781983, 763038, 774717, 847628]) / D0
def talep_uret(N, tohum, sb=0.30):
    rng = np.random.default_rng(tohum)
    r = rng.triangular(0.26, 0.44, 0.65, N); kap = rng.lognormal(-0.15**2/2, 0.15, N); ay = rng.choice(AY, N)
    eps = rng.lognormal(-sb**2/2, sb, (N, NB)); gun = rng.integers(0, 31, (N, 31))
    Gm = (1 + r) ** 2 * kap * ay
    return alpha * G[gun].sum(1) * Gm[:, None] * eps[:, BOLGE], Gm
W_F, G_F = talep_uret(300, 2024)
SEN = [("Bugün", alpha * v, s) for s in range(3)] + [(f"2028-{i}", W_F[i], 100 + i) for i in range(20)]
def ideal(idx, w, kw):
    xy = np.vstack([ha[["lat", "lon"]].values, ad.loc[idx, ["lat", "lon"]].values]) if idx else ha[["lat", "lon"]].values
    cap = np.concatenate([[s.sum() for s in socks], np.full(len(idx), kw)]) * 16 * ETA / 27.63 * 30
    pr = np.argwhere(haversine_matrix(xy, cxy) <= 1.5); n = len(pr); wv = w[pr[:, 1]]
    A = coo_matrix((np.concatenate([np.ones(n), wv]), (np.concatenate([pr[:, 1], len(w) + pr[:, 0]]), np.concatenate([np.arange(n)] * 2))),
                   shape=(len(w) + len(xy), n)).tocsr()
    return -linprog(-wv, A_ub=A, b_ub=np.concatenate([np.ones(len(w)), cap]), bounds=(0, 1), method="highs").fun / w.sum() * 100
def job(a):
    pname, sname, w, seed, prm, dideal = a; idx, sk, kw = PLANLAR[pname]
    sxy = np.vstack([ha[["lat", "lon"]].values, ad.loc[idx, ["lat", "lon"]].values]) if idx else ha[["lat", "lon"]].values
    out, util, en = simulate(w, cxy, sxy, socks + [sk] * len(idx), HR, prm, seed)
    nk = len(socks)
    out.update(plan=pname, senaryo=sname, tohum=seed, talep_carpani=w.sum() / D0,
               yeni_ist_doluluk_yuzde=float(util[nk:].mean() * 100) if idx else np.nan, mevcut_ist_doluluk_yuzde=float(util[:nk].mean() * 100),
               yeni_ist_enerji_mwh_yil=float(en[nk:].sum() / 1000 * 365 / 7) if idx else np.nan)
    if dideal: out["ideal_karsilanan_yuzde"] = ideal(idx, w, kw)
    return out
if __name__ == "__main__":
    T0 = time.time(); print({k: len(x[0]) for k, x in PLANLAR.items()}, flush=True)
    jobs = [(p, s, w, sd, PRM, sd == 0 or sd >= 100) for p in PLANLAR for (s, w, sd) in SEN]
    with Pool(NPROC) as pool:
        res = []
        for i, r in enumerate(pool.imap_unordered(job, jobs)):
            res.append(r)
            if i % 25 == 0: print(f"[{time.time()-T0:.0f}s] {i+1}/{len(jobs)}", flush=True)
    pd.DataFrame(res).to_csv(f"{OUT}/sim_v8{SUF}.csv", index=False, encoding="utf-8-sig"); print("ana deney bitti", flush=True)
    if not DUY: sys.exit(0)
    # Duyarlılık: 5 senaryo (2028-0..4), temel planlar
    DP = [p for p in ["Sadece mevcut", "P=200 AC | Bugün", "P=200 AC | EV", "P=200 AC | RP", "P=200 DC | Bugün", "P=200 DC | EV", "P=200 DC | RP"] if p in PLANLAR]
    VAR = [("Sabır 20 dk", {"SABIR_DK": 20}), ("Yönlenme yok", {"YONLENME_OLAS": 0.0}), ("Her zaman yönlenme", {"YONLENME_OLAS": 1.0}),
           ("Enerji CV 0,5", {"CV_E": 0.5}), ("β = 0,5", {"BETA_KM": 0.5}), ("β = 3", {"BETA_KM": 3.0})]
    dj = [(p, f"{nm}|2028-{i}", W_F[i], 100 + i, {**PRM, **ch}, False) for nm, ch in VAR for i in range(5) for p in DP]
    for sb in [0.15, 0.45]:
        Ws, _ = talep_uret(300, 2024, sb)
        dj += [(p, f"Bölge σ {sb}|2028-{i}", Ws[i], 100 + i, PRM, False) for i in range(5) for p in DP]
    with Pool(NPROC) as pool:
        dres = []
        for i, r in enumerate(pool.imap_unordered(job, dj)):
            dres.append(r)
            if i % 50 == 0: print(f"[{time.time()-T0:.0f}s] duy {i+1}/{len(dj)}", flush=True)
    pd.DataFrame(dres).to_csv(f"{OUT}/sim_v8_duyarlilik{SUF}.csv", index=False, encoding="utf-8-sig"); print(f"bitti {time.time()-T0:.0f}s", flush=True)

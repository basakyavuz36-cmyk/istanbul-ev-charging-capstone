import builtins,functools; print=functools.partial(builtins.print,flush=True)
# Kullanım: python v8_opt.py <medyan|DC> <P> <ETIKET> <kararlilik 0|1>   örn: python v8_opt.py DC 200 DC200 0
# 1. AYARLAR
D_IST = 774_717            # bugünkü İstanbul aylık halka açık seans (EPDK 2026 medyanı)
E_SEANS = 27.63            # kWh/seans (EPDK Ağustos 2026)
T_OPERASYON, ETA, GUN = 16, 0.33, 30   # η: EPDK Temmuz 2026 (25,8 kW / 78,6 kW)
R_KM = 1.5
import sys
YENI_TIP = sys.argv[1]        # "medyan" (88 kW) veya "DC" (284 kW, çok yavaş)
P_LISTESI = [int(sys.argv[2])]
ETIKET = sys.argv[3]      # 400 de denendi: 200 ile neredeyse aynı (kapsanabilir tavan)

# Monte Carlo
N_MC, S_SENARYO, N_OOS = 1000, 10, 300
UFUK_YIL = 2
R_MIN, R_MOD, R_MAX = 0.26, 0.44, 0.65   # EPDK 2026 projeksiyonu (düşük/orta) + gerçekleşen üst     # yıllık EV filosu büyümesi (üçgen)
SIGMA_KAPPA = 0.15                          # EV başına seans değişimi
SIGMA_BOLGE = 0.30                          # geohash-5 bölge çarpanı
AYLIK_ISTANBUL = [710_354, 921_720, 828_988, 756_309, 692_922, 781_983, 763_038, 774_717, 847_628]  # EPDK 2026 (Tablo 1)
TOHUM, TOHUM_OOS = 42, 2024
KARARLILIK = (sys.argv[4] == "1")           # RP'yi 3 farklı tohumla daha çöz (P=200 için ~10 dk ekler)
KARARLILIK_TOHUMLARI = [7, 99, 123]

ZAMAN_LIMITI, GAP = 2400, 1e-4

DOSYA_TRAFIK_AYLIK = "traffic_density_202501.csv (2).csv"
DOSYA_TRAFIK_SAATLIK = "traffic_density_202501.csv"     # İBB ham saatlik dosya (~140 MB)
DOSYA_SOKET    = "sarj_istasyon_soket (2).csv"
DOSYA_ISTASYON = "existing_chargers_istanbul (1).csv"
DOSYA_POI      = "candidate_pois_clean (2).csv"

# 2. Veriler (v4 ile aynı)
import time, json
import numpy as np, pandas as pd

soket = pd.read_csv(DOSYA_SOKET, encoding="utf-8-sig")
ist = pd.read_csv(DOSYA_ISTASYON, sep=";", encoding="utf-8-sig", dtype=str)
def koordinat_duzelt(s):
    r = str(s).replace(".", "").strip(); return float(r[:2] + "." + r[2:])
ist["lon"] = ist["lon"].map(koordinat_duzelt); ist["lat"] = ist["lat"].map(koordinat_duzelt)
halka_acik = ist[ist["hizmet_sekli"] == "HALKA_ACIK"].reset_index(drop=True)
adaylar_df = pd.read_csv(DOSYA_POI, encoding="utf-8-sig")
talep = pd.read_csv(DOSYA_TRAFIK_AYLIK, encoding="utf-8-sig")
talep = talep[talep["hours_observed"] >= 100].reset_index(drop=True)
v = talep["total_vehicles"].values.astype(float)
ALPHA = D_IST / v.sum()

g = soket.groupby("ISTASYON_NO").agg(p=("SOKET_GUCU", "sum"), dc=("SOKET_TIPI", lambda s: (s == "DC").any()))
profil = g[g.index.isin(set(halka_acik["istasyon_no"]))]
P_MED, P_DC = profil["p"].median(), profil.loc[profil["dc"], "p"].median()
halka_acik["guc_kw"] = halka_acik["istasyon_no"].map(profil["p"]).fillna(P_MED)
kapasite = lambda kw: kw * T_OPERASYON * ETA / E_SEANS * GUN
C_YENI = kapasite(P_MED if YENI_TIP == "medyan" else P_DC)
C_MEVCUT = kapasite(halka_acik["guc_kw"].values)
print(f"|J|={len(talep)}, |I|={len(adaylar_df)}, mevcut={len(halka_acik)}, alpha={ALPHA:.6f}")
print(f"Yeni istasyon C = {C_YENI:.0f} seans/ay ({YENI_TIP}), mevcut ağ toplam = {C_MEVCUT.sum():,.0f}")

# 3. İBB ham saatlik veri → hücre × gün matrisi (gün bootstrap'i için) ve saatlik profil (ileride simülasyon için)
hucre = {gh: j for j, gh in enumerate(talep["GEOHASH"])}
GUNLUK = np.zeros((31, len(talep))); parcalar = []
for ch in pd.read_csv(DOSYA_TRAFIK_SAATLIK, chunksize=300_000, encoding="utf-8-sig",
                      usecols=["DATE_TIME", "GEOHASH", "NUMBER_OF_VEHICLES"]):
    ch = ch[ch["GEOHASH"].isin(hucre)]
    dt = pd.to_datetime(ch["DATE_TIME"])
    np.add.at(GUNLUK, (dt.dt.day.values - 1, ch["GEOHASH"].map(hucre).values), ch["NUMBER_OF_VEHICLES"].values)
    parcalar.append(pd.DataFrame({"hafta_sonu": (dt.dt.dayofweek >= 5).values, "saat": dt.dt.hour.values,
                                  "gun": dt.dt.day.values, "arac": ch["NUMBER_OF_VEHICLES"].values}))
assert np.allclose(GUNLUK.sum(0), v), "Saatlik toplamlar aylık dosyayla tutmuyor"
s = pd.concat(parcalar)
gun_sayisi = s.drop_duplicates("gun").groupby("hafta_sonu").size()
saatlik_profil = s.groupby(["hafta_sonu", "saat"])["arac"].sum().unstack(0) / gun_sayisi
saatlik_profil = saatlik_profil / saatlik_profil.sum()       # her gün tipi için saat payları
saatlik_profil.columns = ["hafta_ici", "hafta_sonu"]
saatlik_profil.to_csv("saatlik_profil.csv")
gt = GUNLUK.sum(1)
print(f"Saatlik toplam = aylık toplam ✓  |  günlük şehir toplamı: min {gt.min()/gt.mean():.2f}×, maks {gt.max()/gt.mean():.2f}× ortalama")
print("Hafta içi en yoğun saatler:", saatlik_profil["hafta_ici"].nlargest(3).index.tolist())

# 4. Kapsama matrisleri
def haversine_matrix(o, d):
    lat1, lon1 = np.radians(o[:, 0])[:, None], np.radians(o[:, 1])[:, None]
    lat2, lon2 = np.radians(d[:, 0])[None, :], np.radians(d[:, 1])[None, :]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))
TJ = talep[["lat", "lon"]].values
A = haversine_matrix(adaylar_df[["lat", "lon"]].values, TJ) <= R_KM
B = haversine_matrix(halka_acik[["lat", "lon"]].values, TJ) <= R_KM
CIFT_YENI, CIFT_MEV = np.argwhere(A), np.argwhere(B)
print(f"Aday–talep çifti: {len(CIFT_YENI):,}  |  mevcut–talep çifti: {len(CIFT_MEV):,}")

# 5. Model fonksiyonları
import pulp
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

def stokastik_cmclp(W, p, P):
    # W: (S, J) senaryo talepleri, p: olasılıklar. Mevcut istasyonlar sabit açık.
    m = pulp.LpProblem("SCMCLP", pulp.LpMaximize)
    x = [pulp.LpVariable(f"x{i}", cat="Binary") for i in range(A.shape[0])]
    m += pulp.lpSum(x) <= P
    amac = []
    for s in range(len(W)):
        w = W[s]
        z = {(i, j): pulp.LpVariable(f"z{s}_{i}_{j}", 0, 1) for i, j in CIFT_YENI if w[j] > 0}
        u = {(k, j): pulp.LpVariable(f"u{s}_{k}_{j}", 0, 1) for k, j in CIFT_MEV if w[j] > 0}
        by_j, by_i, by_k = {}, {}, {}
        for (i, j), q in z.items(): by_j.setdefault(j, []).append(q); by_i.setdefault(i, []).append((j, q))
        for (k, j), q in u.items(): by_j.setdefault(j, []).append(q); by_k.setdefault(k, []).append((j, q))
        for j, qs in by_j.items(): m += pulp.lpSum(qs) <= 1                                  # talep en fazla 1 kez
        for i, lst in by_i.items():
            m += pulp.lpSum(w[j] * q for j, q in lst) <= C_YENI * x[i]                       # yeni istasyon kapasitesi
            for j, q in lst: m += q <= x[i]
        for k, lst in by_k.items(): m += pulp.lpSum(w[j] * q for j, q in lst) <= C_MEVCUT[k]  # mevcut kapasite
        amac.append(p[s] * (pulp.lpSum(w[j] * q for (i, j), q in z.items()) + pulp.lpSum(w[j] * q for (k, j), q in u.items())))
    m += pulp.lpSum(amac)
    t0 = time.time(); m.solve(pulp.HiGHS(msg=False, timeLimit=ZAMAN_LIMITI, gapRel=GAP)); sure = time.time() - t0
    xv = np.array([1 if (q.value() or 0) > 0.5 else 0 for q in x])
    return xv, pulp.value(m.objective), dict(durum=pulp.LpStatus[m.status], sure=round(sure, 1), zaman_limiti=sure >= 0.97 * ZAMAN_LIMITI)

def karsilanan(xv, w):
    # Yerleşim sabitken tek senaryoda karşılanan talep (2. aşama LP)
    acik = np.where(xv > 0.5)[0]
    pn = CIFT_YENI[np.isin(CIFT_YENI[:, 0], acik)]; pn = pn[w[pn[:, 1]] > 0]; pe = CIFT_MEV[w[CIFT_MEV[:, 1]] > 0]
    nN, nE = len(pn), len(pe); n = nN + nE
    jj = np.concatenate([pn[:, 1], pe[:, 1]]); wv = w[jj]
    sira = {i: r for r, i in enumerate(acik)}
    sat = np.concatenate([jj, len(w) + np.array([sira[i] for i in pn[:, 0]], dtype=int), len(w) + len(acik) + pe[:, 0]])
    sut = np.concatenate([np.arange(n), np.arange(nN), nN + np.arange(nE)])
    deg = np.concatenate([np.ones(n), wv[:nN], wv[nN:]])
    Aub = coo_matrix((deg, (sat, sut)), shape=(len(w) + len(acik) + len(C_MEVCUT), n)).tocsr()
    bub = np.concatenate([np.ones(len(w)), np.full(len(acik), C_YENI), C_MEVCUT])
    return -linprog(-wv, A_ub=Aub, b_ub=bub, bounds=(0, 1), method="highs").fun


from hs_model import stokastik_cmclp_hs
def stokastik_cmclp(W, p, P):
    return stokastik_cmclp_hs(np.atleast_2d(W), p, P, CIFT_YENI, CIFT_MEV, C_YENI, C_MEVCUT, A.shape[0], ZAMAN_LIMITI, GAP)

# 6. Monte Carlo talep üretimi
from sklearn.cluster import KMeans
BOLGE = talep["GEOHASH"].str[:5].astype("category").cat.codes.values; N_BOLGE = BOLGE.max() + 1
AY_CARPAN = np.array(AYLIK_ISTANBUL) / D_IST

def talep_uret(N, tohum):
    rng = np.random.default_rng(tohum)
    r     = rng.triangular(R_MIN, R_MOD, R_MAX, N)
    kappa = rng.lognormal(-SIGMA_KAPPA**2 / 2, SIGMA_KAPPA, N)
    ay    = rng.choice(AY_CARPAN, N)
    eps   = rng.lognormal(-SIGMA_BOLGE**2 / 2, SIGMA_BOLGE, (N, N_BOLGE))
    gunler = rng.integers(0, 31, (N, 31))
    G = (1 + r) ** UFUK_YIL * kappa * ay
    W = ALPHA * GUNLUK[gunler].sum(1) * G[:, None] * eps[:, BOLGE]
    return W, G

def senaryo_azalt(W, S=S_SENARYO):
    km = KMeans(S, n_init=10, random_state=0).fit(W)
    return km.cluster_centers_, np.bincount(km.labels_, minlength=S) / len(W)

W_MC, G_MC = talep_uret(N_MC, TOHUM)
W_S, P_S = senaryo_azalt(W_MC)
W_ORT = W_MC.mean(0)
print(f"Büyüme çarpanı G: ortalama {G_MC.mean():.2f}, %5 {np.percentile(G_MC, 5):.2f}, %95 {np.percentile(G_MC, 95):.2f}")
print(f"Beklenen toplam talep: {W_MC.sum(1).mean():,.0f} seans/ay (bugün {D_IST:,})")
print(pd.DataFrame({"olasilik": P_S, "toplam_talep": W_S.sum(1).round(0)}).sort_values("toplam_talep").to_string())

# 7. Çözüm ve değerlendirme
W_OOS, G_OOS = talep_uret(N_OOS, TOHUM_OOS)
X0 = np.zeros(A.shape[0], dtype=int)
SONUC, OOS, SECIM = [], {}, {}
beklenen = lambda xv: sum(P_S[s] * karsilanan(xv, W_S[s]) for s in range(len(W_S)))
for P in P_LISTESI:
    t0 = time.time()
    import os
    def onbellek(ad, fn):
        # DİKKAT: parametre (η, büyüme, P, tip...) değiştirirseniz önce x_<ETIKET>_*.npz dosyalarını silin, yoksa eski çözüm yeniden kullanılır
        f = f"x_{ETIKET}_{ad}.npz"
        if os.path.exists(f):
            z = np.load(f, allow_pickle=True); return z["x"], float(z["obj"]), z["d"].item()
        r = fn(); np.savez(f, x=r[0], obj=r[1], d=np.array(r[2], dtype=object)); return r
    x_bugun, _, d1 = onbellek('bugun', lambda: stokastik_cmclp((ALPHA * v)[None, :], [1.0], P))
    x_ev,    _, d2 = onbellek('EV', lambda: stokastik_cmclp(W_ORT[None, :], [1.0], P))
    x_rp, rp_amac, d3 = onbellek('RP', lambda: stokastik_cmclp(W_S, P_S, P))
    print("cozumler:", d1, d2, d3)
    RP, EEV, E_BUGUN, BAZ = beklenen(x_rp), beklenen(x_ev), beklenen(x_bugun), beklenen(X0)
    _zl = ZAMAN_LIMITI; ZAMAN_LIMITI = 300   # WS: senaryo başına 5 dk sınırı (EVPI yaklaşık)
    WS = 0.0
    for s_ in range(len(W_S)):
        WS += P_S[s_] * onbellek(f"WS{s_}", lambda: stokastik_cmclp(W_S[s_][None, :], [1.0], P))[1]; print("WS", s_, flush=True)
    ZAMAN_LIMITI = _zl
    TOPLAM = float((W_S * P_S[:, None]).sum())
    SONUC.append({"P": P, "beklenen_talep": TOPLAM, "mevcut_tek_basina": BAZ, "E[bugun]": E_BUGUN, "EEV": EEV, "RP": RP, "WS": WS,
                  "VSS": RP - EEV, "EVPI": WS - RP, "RP_eksi_bugun": RP - E_BUGUN, "yeni_katki_RP": RP - BAZ,
                  "acilan_bugun": int(x_bugun.sum()), "acilan_EV": int(x_ev.sum()), "acilan_RP": int(x_rp.sum()),
                  "ortak_RP_EV": int((x_rp & x_ev).sum()), "ortak_RP_bugun": int((x_rp & x_bugun).sum()),
                  "RP_durum": d3["durum"], "RP_sure_sn": d3["sure"], "zaman_limiti": any(d["zaman_limiti"] for d in (d1, d2, d3))})
    satir = []
    for s in range(N_OOS):
        w = W_OOS[s]; tot = w.sum()
        satir.append({"G": G_OOS[s], "Sadece mevcut": karsilanan(X0, w) / tot * 100, "Bugün": karsilanan(x_bugun, w) / tot * 100,
                      "EV": karsilanan(x_ev, w) / tot * 100, "RP (stokastik)": karsilanan(x_rp, w) / tot * 100})
    OOS[P] = pd.DataFrame(satir)
    sayac = x_rp.copy()
    if KARARLILIK:
        for td in KARARLILIK_TOHUMLARI:
            Wk, _ = talep_uret(N_MC, td); Wsk, Psk = senaryo_azalt(Wk)
            sayac += stokastik_cmclp(Wsk, Psk, P)[0]
    SONUC[-1]["her_tohumda_secilen"] = int((sayac == len(KARARLILIK_TOHUMLARI) + 1).sum()) if KARARLILIK else None
    SECIM[P] = pd.DataFrame({"ad": adaylar_df["ad"], "kategori": adaylar_df["kategori"], "lat": adaylar_df["lat"], "lon": adaylar_df["lon"],
                             "bugun": x_bugun, "EV": x_ev, "RP": x_rp, "secilme_sayisi": sayac})
    r = SONUC[-1]
    print(f"P={P}: RP={RP:,.0f}  EEV={EEV:,.0f}  bugün={E_BUGUN:,.0f}  WS={WS:,.0f}  → VSS={r['VSS']:,.0f}, RP−bugün={r['RP_eksi_bugun']:,.0f}  [{time.time()-t0:.0f} sn]")

# 8. Özet tablolar
ozet = pd.DataFrame(SONUC)
yuzde = lambda c: (ozet[c] / ozet["beklenen_talep"] * 100).round(2)
tablo = pd.DataFrame({"P": ozet["P"], "Sadece mevcut %": yuzde("mevcut_tek_basina"), "Bugün %": yuzde("E[bugun]"),
                      "EV %": yuzde("EEV"), "RP %": yuzde("RP"), "WS %": yuzde("WS"),
                      "VSS (seans/ay)": ozet["VSS"].round(0), "VSS / yeni katkı %": (ozet["VSS"] / ozet["yeni_katki_RP"] * 100).round(1),
                      "RP − bugün (seans/ay)": ozet["RP_eksi_bugun"].round(0), "EVPI (seans/ay)": ozet["EVPI"].round(0)})
print("Beklenen karşılanan talep (10 senaryo üzerinden, beklenen talebin yüzdesi):")
print(tablo.to_string(index=False))
print("\nAçılan istasyon ve ortaklık:")
print(ozet[["P", "acilan_bugun", "acilan_EV", "acilan_RP", "ortak_RP_EV", "ortak_RP_bugun", "her_tohumda_secilen", "RP_sure_sn", "zaman_limiti"]].to_string(index=False))
for P, df in OOS.items():
    print(f"\nÖrneklem dışı ({N_OOS} yeni senaryo), P={P} — karşılanan talep %:")
    print(df.drop(columns="G").describe(percentiles=[.05, .5, .95]).loc[["mean", "std", "5%", "50%", "95%"]].round(2).to_string())
ozet.to_csv(f"stokastik_ozet_v8_{ETIKET}.csv", index=False, encoding="utf-8-sig")
pd.concat([d.assign(P=P) for P, d in OOS.items()]).to_csv(f"orneklem_disi_v8_{ETIKET}.csv", index=False, encoding="utf-8-sig")
pd.concat([d[(d[["bugun", "EV", "RP"]].sum(1) + d["secilme_sayisi"]) > 0].assign(P=P) for P, d in SECIM.items()]).to_csv(f"secilen_istasyonlar_v8_{ETIKET}.csv", index=False, encoding="utf-8-sig")
print(f"\nKaydedildi: stokastik_ozet_v8_{ETIKET}.csv, orneklem_disi_v8_{ETIKET}.csv, secilen_istasyonlar_v8_{ETIKET}.csv")

# 9. Grafik: örneklem dışı performans (ortalama ve %5–%95 aralığı)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
RENK = {"Sadece mevcut": "#9a9a92", "Bugün": "#eb6834", "EV": "#eda100", "RP (stokastik)": "#2a78d6"}
fig, axes = plt.subplots(1, len(OOS), figsize=(5.2 * len(OOS), 3.2), sharex=True)
axes = np.atleast_1d(axes)
for ax, (P, df) in zip(axes, OOS.items()):
    for y, (ad, renk) in enumerate(RENK.items()):
        d = df[ad]; lo, hi, ort = np.percentile(d, 5), np.percentile(d, 95), d.mean()
        ax.plot([lo, hi], [y, y], color=renk, lw=2, solid_capstyle="round")
        ax.plot(ort, y, "o", color=renk, ms=8, mec="white", mew=2)
        ax.text(hi + 0.25, y, f"{ort:.1f}", va="center", fontsize=9, color="#3a3a36")
    ax.set_yticks(range(len(RENK))); ax.set_yticklabels(list(RENK)); ax.invert_yaxis()
    ax.set_title(f"P = {P} yeni istasyon", fontsize=11, loc="left")
    ax.grid(axis="x", color="#e6e5e0", lw=0.8); ax.set_axisbelow(True)
    for sp in ["top", "right", "left"]: ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes[0].set_xlabel("Karşılanan talep (%) — nokta: ortalama, çizgi: %5–%95"); 
if len(axes) > 1: axes[1].set_xlabel("Karşılanan talep (%)")
fig.suptitle(f"{N_OOS} yeni senaryoda performans (2 yıl sonrası talep)", x=0.01, ha="left", fontsize=12)
fig.tight_layout(); fig.savefig(f"orneklem_disi_{ETIKET}.png", dpi=160, bbox_inches="tight"); 
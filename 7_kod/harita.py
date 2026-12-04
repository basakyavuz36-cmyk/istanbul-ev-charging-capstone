import sys, numpy as np, pandas as pd, matplotlib.pyplot as plt, folium
sys.path.insert(0, "."); import os
from prep import load_all; from sim_core_v8 import haversine_matrix
ha, ad, t, socks = load_all(); OUT = "."
v = t.total_vehicles.values.astype(float); w = 774717 / v.sum() * v
cxy = t[["lat", "lon"]].values
A = haversine_matrix(ad[["lat", "lon"]].values, cxy) <= 1.5; B = haversine_matrix(ha[["lat", "lon"]].values, cxy) <= 1.5
disi = ~(A.any(0) | B.any(0)); print("kapsama dışı hücre", disi.sum(), "talep %", w[disi].sum() / w.sum() * 100)
def plan(tag, col):
    d = pd.read_csv(f"secilen_istasyonlar_v8_{tag}.csv"); return d[d[col] == 1][["ad", "kategori", "lat", "lon"]]
rp, bg, acrp = plan("DC200", "RP"), plan("DC200", "bugun"), plan("AC200", "RP")
k = lambda d: set(zip(d.lat.round(6), d.lon.round(6)))
ortak = k(rp) & k(bg); print("RP", len(rp), "Bugün", len(bg), "ortak", len(ortak), "AC-RP ile ortak", len(k(rp) & k(acrp)))
yalniz_rp = rp[[x not in ortak for x in zip(rp.lat.round(6), rp.lon.round(6))]]
yalniz_bg = bg[[x not in ortak for x in zip(bg.lat.round(6), bg.lon.round(6))]]
ort = rp[[x in ortak for x in zip(rp.lat.round(6), rp.lon.round(6))]]
pd.concat([ort.assign(grup="ikisinde de"), yalniz_rp.assign(grup="yalnız stokastik (RP)"), yalniz_bg.assign(grup="yalnız bugünkü talep")]).to_csv(f"{OUT}/harita_istasyonlar_DC200.csv", index=False, encoding="utf-8-sig")
print(rp.kategori.value_counts().to_dict())
# --- statik PNG ---
BLUE, ORANGE, GREEN, GRAY, INK = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a92", "#2b2b28"
fig, ax = plt.subplots(figsize=(11, 6.6))
ax.scatter(t.lon, t.lat, s=np.clip(w / w.max() * 60, 1.5, 60), c="#d9d8d2", lw=0, zorder=1)
ax.scatter(ha.lon, ha.lat, s=4, c=GRAY, lw=0, zorder=2)
ax.scatter(t.lon[disi], t.lat[disi], s=14, facecolors="none", edgecolors=INK, lw=0.7, zorder=3)
ax.scatter(ort.lon, ort.lat, s=34, c=GREEN, edgecolors="white", lw=1, zorder=5)
ax.scatter(yalniz_rp.lon, yalniz_rp.lat, s=34, c=BLUE, edgecolors="white", lw=1, zorder=6)
ax.scatter(yalniz_bg.lon, yalniz_bg.lat, s=34, c=ORANGE, edgecolors="white", lw=1, zorder=4, marker="D")
ax.set_xlim(28.45, 29.45); ax.set_ylim(40.80, 41.30); ax.set_aspect(1 / np.cos(np.radians(41.05)))
for sp in ax.spines.values(): sp.set_visible(False)
ax.set_xticks([]); ax.set_yticks([])
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", color=GREEN, mec="white", ms=7, label=f"Her iki planda ({len(ort)})"),
     Line2D([], [], marker="o", ls="", color=BLUE, mec="white", ms=7, label=f"Yalnız stokastik plan ({len(yalniz_rp)})"),
     Line2D([], [], marker="D", ls="", color=ORANGE, mec="white", ms=6, label=f"Yalnız bugünkü talebe göre plan ({len(yalniz_bg)})"),
     Line2D([], [], marker="o", ls="", color=GRAY, ms=3, label=f"Mevcut halka açık istasyon ({len(ha)})"),
     Line2D([], [], marker="o", ls="", mfc="none", mec=INK, ms=5, label=f"1,5 km içinde istasyon/aday yok ({disi.sum()} hücre, talebin %{w[disi].sum()/w.sum()*100:.1f}'i)"),
     Line2D([], [], marker="o", ls="", color="#d9d8d2", ms=7, label="Talep hücresi (boyut ∝ talep)")]
ax.legend(handles=h, loc="lower left", fontsize=8.5, frameon=False)
ax.set_title("200 yeni DC istasyon: stokastik plan ve bugünkü talebe göre plan (İstanbul)", loc="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/harita_DC200.png", dpi=200, bbox_inches="tight")
# --- etkileşimli HTML ---
m = folium.Map(location=[41.03, 28.98], zoom_start=10, tiles="OpenStreetMap")
def katman(ad_, df, renk, r=5, acik=True, popup=True):
    fg = folium.FeatureGroup(name=ad_, show=acik)
    for _, s in df.iterrows():
        folium.CircleMarker([s.lat, s.lon], radius=r, color="white", weight=1, fill=True, fill_color=renk, fill_opacity=0.95,
                            tooltip=f"{s.get('ad', '')} ({s.get('kategori', '')})" if popup else None).add_to(fg)
    fg.add_to(m)
fgt = folium.FeatureGroup(name="Talep hücreleri", show=False)
for la, lo, ww in zip(t.lat, t.lon, w):
    folium.CircleMarker([la, lo], radius=float(np.clip(ww / w.max() * 9, 1.5, 9)), color=None, fill=True, fill_color="#9a9a92", fill_opacity=0.35, weight=0).add_to(fgt)
fgt.add_to(m)
fgm = folium.FeatureGroup(name=f"Mevcut halka açık istasyon ({len(ha)})", show=True)
for la, lo in zip(ha.lat, ha.lon): folium.CircleMarker([la, lo], radius=1.5, color=GRAY, weight=0, fill=True, fill_opacity=0.8).add_to(fgm)
fgm.add_to(m)
fgd = folium.FeatureGroup(name=f"Kapsama dışı talep hücresi ({disi.sum()})", show=True)
for la, lo in zip(t.lat[disi], t.lon[disi]): folium.CircleMarker([la, lo], radius=3, color=INK, weight=1, fill=False).add_to(fgd)
fgd.add_to(m)
katman(f"DC: her iki planda ({len(ort)})", ort, GREEN)
katman(f"DC: yalnız stokastik plan ({len(yalniz_rp)})", yalniz_rp, BLUE)
katman(f"DC: yalnız bugünkü talebe göre plan ({len(yalniz_bg)})", yalniz_bg, ORANGE)
katman(f"AC: stokastik plan ({len(acrp)})", acrp, "#eda100", acik=False)
folium.LayerControl(collapsed=False).add_to(m)
m.save(f"{OUT}/harita_v8.html"); print("ok")

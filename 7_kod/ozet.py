import pandas as pd, numpy as np, json
S="."; O="."; D0=774717
d=pd.concat([pd.read_csv(f"{S}/sim_v8_{x}.csv") for x in ["dc","ac200","ac50"]],ignore_index=True)
d.to_csv("sim_v8.csv",index=False,encoding="utf-8-sig")
du=pd.concat([pd.read_csv(f"{S}/sim_v8_duyarlilik_{x}.csv") for x in ["dc","ac200"]],ignore_index=True)
du.to_csv("sim_v8_duyarlilik.csv",index=False,encoding="utf-8-sig")
d["donem"]=np.where(d.senaryo.str.startswith("2028"),"2028","Bugün")
SIRA=["Sadece mevcut","P=50 AC | Bugün","P=50 AC | EV","P=50 AC | RP","P=200 AC | Bugün","P=200 AC | EV","P=200 AC | RP","P=200 DC | Bugün","P=200 DC | EV","P=200 DC | RP"]
cols=["karsilanan_yuzde","ideal_karsilanan_yuzde","kuyruk_kaybi_yuzde","kapsama_disi_yuzde","ort_bekleme_dk","p95_bekleme_dk","yeni_ist_doluluk_yuzde","mevcut_ist_doluluk_yuzde"]
pd.set_option("display.width",250)
for g in ["Bugün","2028"]:
    print("==",g); print(d[d.donem==g].groupby("plan")[cols].mean().reindex(SIRA).round(2).to_string())
f=d[d.donem=="2028"].pivot(index="senaryo",columns="plan",values="karsilanan_yuzde")
tc=d[d.donem=="2028"].groupby("senaryo").talep_carpani.first()
rows=[]
for a,b in [("P=200 AC | RP","P=200 AC | Bugün"),("P=200 AC | RP","P=200 AC | EV"),("P=200 DC | RP","P=200 DC | Bugün"),("P=200 DC | RP","P=200 DC | EV"),("P=50 AC | RP","P=50 AC | Bugün"),("P=200 DC | RP","P=200 AC | RP"),("P=200 DC | RP","Sadece mevcut")]:
    x=f[a]-f[b]; rows.append(dict(karsilastirma=f"{a} − {b}",ort=x.mean(),min=x.min(),maks=x.max(),pozitif=f"{int((x>0).sum())}/20",seans_ay=(x/100*tc*D0).mean()))
F=pd.DataFrame(rows); print(F.round(2).to_string(index=False)); F.to_csv("sim_farklar_v8.csv",index=False,encoding="utf-8-sig")
du["varyant"]=du.senaryo.str.split("|").str[0]
P=du.pivot_table(index="varyant",columns="plan",values="karsilanan_yuzde",aggfunc="mean")
P["AC: RP−Bugün"]=P["P=200 AC | RP"]-P["P=200 AC | Bugün"]; P["AC: RP−EV"]=P["P=200 AC | RP"]-P["P=200 AC | EV"]
P["DC: RP−Bugün"]=P["P=200 DC | RP"]-P["P=200 DC | Bugün"]; P["DC: RP−EV"]=P["P=200 DC | RP"]-P["P=200 DC | EV"]
# temel (aynı 5 senaryo) ekle
b=d[d.senaryo.isin([f"2028-{i}" for i in range(5)])].pivot_table(index="senaryo",columns="plan",values="karsilanan_yuzde").mean()
P.loc["Temel (aynı 5 senaryo)"]=[b.get(c,np.nan) if c in b else np.nan for c in P.columns]
P.loc["Temel (aynı 5 senaryo)","AC: RP−Bugün"]=b["P=200 AC | RP"]-b["P=200 AC | Bugün"]; P.loc["Temel (aynı 5 senaryo)","AC: RP−EV"]=b["P=200 AC | RP"]-b["P=200 AC | EV"]
P.loc["Temel (aynı 5 senaryo)","DC: RP−Bugün"]=b["P=200 DC | RP"]-b["P=200 DC | Bugün"]; P.loc["Temel (aynı 5 senaryo)","DC: RP−EV"]=b["P=200 DC | RP"]-b["P=200 DC | EV"]
print(P.round(2).to_string()); P.round(3).to_csv("sim_duyarlilik_ozet_v8.csv",encoding="utf-8-sig")
# İdeal (optimizasyon atamasıyla) − simülasyon farkı: aynı 20 senaryo üzerinde eşleştirilmiş
q=d[(d.donem=="2028")&d.ideal_karsilanan_yuzde.notna()]
I=q.groupby("plan")[["karsilanan_yuzde","ideal_karsilanan_yuzde"]].mean().reindex(SIRA); I["fark"]=I.ideal_karsilanan_yuzde-I.karsilanan_yuzde
print("Ideal − simülasyon (", q.senaryo.nunique(), "senaryo):"); print(I.round(2).to_string())
# CO2
E_=27.63; EF=0.438; Y=166217/265270;   # Y: EPDK Ağu–Eki 2026 yeşil şarj istasyonu tüketim payı (%62,66)
km=E_/0.21; ice=km*0.1628; evy=E_*EF*(1-Y); net=ice-evy
g=d[d.donem=="2028"].copy(); g["kars"]=g.karsilanan_yuzde/100*g.talep_carpani*D0; g["kayip"]=g.talep_carpani*D0-g.kars
c=g.groupby("plan")[["kars","kayip"]].mean().reindex(SIRA)
c["net_t_ay"]=c.kars*net/1000; c["kacirilan_t_ay"]=c.kayip*net/1000; c["ek_t_yil"]=(c.net_t_ay-c.loc["Sadece mevcut","net_t_ay"])*12
print(c.round(0).to_string()); c.round(1).to_csv("co2_v8.csv",encoding="utf-8-sig")
x=(f["P=200 DC | RP"]-f["P=200 DC | Bugün"])/100*tc*D0*net/1000*12; y=(f["P=200 AC | RP"]-f["P=200 AC | Bugün"])/100*tc*D0*net/1000*12
z=(f["P=200 DC | RP"]-f["P=200 AC | RP"])/100*tc*D0*net/1000*12
print("CO2 t/yıl RP−Bugün AC",round(y.mean()),"DC",round(x.mean()),"DC−AC",round(z.mean()))
opt={t:pd.read_csv(f"{O}/stokastik_ozet_v8_{t}.csv").iloc[0].to_dict() for t in ["AC50","AC200","DC200"]}
json.dump(opt,open("opt_ozet_v8.json","w"),indent=1,default=float)
# Güneş kanopisi: istasyon başına 4 park yeri × 2,75 kWp = 11 kWp, verim 1.075–1.500 kWh/kWp·yıl
if "yeni_ist_enerji_mwh_yil" in d.columns:
    e=d[(d.donem=="2028")&d.yeni_ist_enerji_mwh_yil.notna()].groupby("plan").yeni_ist_enerji_mwh_yil.mean()
    n=pd.Series({p:(50 if p.startswith("P=50") else 200) for p in e.index})
    pv_lo, pv_hi = 11*1075/1000, 11*1500/1000                       # MWh/yıl/istasyon
    gn=pd.DataFrame({"yeni_ist_enerji_mwh_yil":e,"istasyon_basi_mwh_yil":e/n,"pv_pay_alt_%":pv_lo/(e/n)*100,"pv_pay_ust_%":pv_hi/(e/n)*100,
                     "pv_toplam_gwh_alt":n*pv_lo/1000,"pv_toplam_gwh_ust":n*pv_hi/1000})
    print(gn.round(2).to_string()); gn.round(3).to_csv("gunes_v8.csv",encoding="utf-8-sig")

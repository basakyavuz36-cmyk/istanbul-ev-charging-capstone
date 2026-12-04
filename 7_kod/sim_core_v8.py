import heapq, numpy as np, pandas as pd
from collections import deque

def haversine_matrix(o, d):
    lat1, lon1 = np.radians(o[:, 0])[:, None], np.radians(o[:, 1])[:, None]
    lat2, lon2 = np.radians(d[:, 0])[None, :], np.radians(d[:, 1])[None, :]
    a = np.sin((lat2-lat1)/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin((lon2-lon1)/2)**2
    return 6371 * 2 * np.arcsin(np.sqrt(a))

def simulate(W_month, cells_xy, st_xy, st_sockets, hour_rate, prm, seed):
    """
    W_month   : (J,) aylık seans talebi (hücre)
    st_sockets: list of arrays, her istasyonun soket güçleri (kW); DC = güç > 22
    hour_rate : (H,) her simülasyon saati için 'aylık talebin o saate düşen payı'
    prm       : dict parametreler
    """
    rng = np.random.default_rng(seed)
    J, K, H = len(W_month), len(st_xy), len(hour_rate)
    D = haversine_matrix(cells_xy, st_xy)
    # Hücre başına seçim kümesi ve logit olasılıkları
    nsock = np.array([len(s) for s in st_sockets]); has_dc = np.array([(s > 22).any() for s in st_sockets])
    choice = []
    for j in range(J):
        k = np.where(D[j] <= prm["R_KM"])[0]
        if len(k) == 0: choice.append(None); continue
        u = -prm["BETA_KM"] * D[j, k] + prm["DELTA_DC"] * has_dc[k] + prm["GAMMA_SOKET"] * np.log(nsock[k])
        p = np.exp(u - u.max()); choice.append((k, p / p.sum(), D[j, k]))
    # Gelişler: hücre × saat Poisson
    lam = np.outer(hour_rate, W_month)                       # (H,J)
    cnt = rng.poisson(lam)
    hh, jj = np.nonzero(cnt); reps = cnt[hh, jj]
    t_arr = np.repeat(hh, reps) + rng.random(reps.sum())
    j_arr = np.repeat(jj, reps)
    order = np.argsort(t_arr); t_arr, j_arr = t_arr[order], j_arr[order]
    N = len(t_arr)
    energy = np.minimum(rng.gamma(1/prm["CV_E"]**2, prm["CV_E"]**2, N), prm["E_CARPAN_MAKS"])   # ortalaması 1 olan çarpan
    patience = rng.exponential(prm["SABIR_DK"] / 60, N)
    u_retry = rng.random(N)
    # Durum
    free = [list(np.sort(s)[::-1]) for s in st_sockets]      # boş soketler (güç)
    queue = [deque() for _ in range(K)]
    busy_h = np.zeros(K)                                     # warm-up sonrası dolu soket-saat
    enerji = np.zeros(K)                                     # warm-up sonrası gelenlere verilen enerji (kWh)
    WARM = prm["WARMUP_SAAT"]
    res_state = np.zeros(N, dtype=np.int8)   # 0 bekliyor/yolda, 1 servis, 2 kayıp
    wait = np.full(N, np.nan); served_at = np.full(N, -1)
    tried = [None]*N; nattempt = np.zeros(N, dtype=np.int8); t_join = np.zeros(N)
    lost_reason = np.zeros(N, dtype=np.int8)  # 1 kapsama yok, 2 kuyruk/vazgeçme
    ev = []; seq = 0
    def service_time(pw, u):
        # EPDK'ya kalibre: AC/DC seans enerjisi ve etkin güç (takılı kalma süresi dahil)
        if pw <= 22: return prm["E_AC"] * u / (min(pw, prm["AC_ARAC_KW"]) * prm["F_AC"]) + prm["SABIT_DK"] / 60
        return prm["E_DC"] * u / (min(pw, prm["DC_ARAC_KW"]) * prm["F_DC"]) + prm["SABIT_DK"] / 60
    def start(n, k, pw, t):
        nonlocal seq
        res_state[n] = 1; served_at[n] = k; wait[n] = t - t_join[n]
        d = service_time(pw, energy[n]); te = t + d
        if t_arr[n] >= WARM: enerji[k] += (prm["E_AC"] if pw <= 22 else prm["E_DC"]) * energy[n]
        lo, hi = max(t, WARM), min(te, H)
        if hi > lo: busy_h[k] += hi - lo
        heapq.heappush(ev, (te, seq, 1, k, pw)); seq += 1
    def go_to(n, t, j):
        nonlocal seq
        ks, p, d = choice[j]
        mask = np.ones(len(ks), bool)
        if tried[n] is not None: mask[[np.where(ks == x)[0][0] for x in tried[n]]] = False
        if not mask.any(): res_state[n] = 2; lost_reason[n] = 2; return
        pp = p * mask; pp /= pp.sum()
        i = rng.choice(len(ks), p=pp); k = ks[i]
        tried[n] = (tried[n] or []) + [k]; nattempt[n] += 1
        t_at = t + (prm["DK_PER_KM"] * d[i] / 60 if nattempt[n] > 1 else 0.0)
        heapq.heappush(ev, (t_at, seq, 0, n, k)); seq += 1
    def arrive_station(n, k, t):
        nonlocal seq
        if res_state[n] != 0: return
        if nattempt[n] == 1: t_join[n] = t
        if free[k]:
            pw = free[k].pop(0); start(n, k, pw, t)
        elif len(queue[k]) < prm["BALK_KAT"] * len(st_sockets[k]):
            queue[k].append(n); heapq.heappush(ev, (t + patience[n], seq, 2, n, k)); seq += 1
        else:
            give_up(n, t)
    def give_up(n, t):
        if nattempt[n] < prm["MAKS_DENEME"] and u_retry[n] < prm["YONLENME_OLAS"]:
            go_to(n, t, j_arr[n])
        else:
            res_state[n] = 2; lost_reason[n] = 2
    def depart(k, pw, t):
        while queue[k]:
            n = queue[k].popleft()
            if res_state[n] == 0 and served_at[n] == -1 and k == tried[n][-1]:
                start(n, k, pw, t); return
        free[k].append(pw); free[k].sort(reverse=True)
    def process_until(T):
        while ev and ev[0][0] <= T:
            t, _, typ, a, b = heapq.heappop(ev)
            if typ == 0: arrive_station(a, b, t)
            elif typ == 1: depart(a, b, t)
            else:  # vazgeçme kontrolü
                n, k = a, b
                if res_state[n] == 0 and tried[n][-1] == k and n in queue[k]:
                    queue[k].remove(n); give_up(n, t)
    for n in range(N):
        t = t_arr[n]; process_until(t)
        if choice[j_arr[n]] is None: res_state[n] = 2; lost_reason[n] = 1; continue
        go_to(n, t, j_arr[n])
    process_until(H + 48)
    # Sonuçlar (warm-up sonrası gelenler)
    m = t_arr >= WARM
    tot = m.sum(); srv = (res_state == 1) & m
    w = wait[srv] * 60
    hour = np.floor(t_arr).astype(int) % 24
    pk = srv & np.isin(hour, prm["PIK_SAATLER"])
    sock_h = np.array([len(s) for s in st_sockets]) * (H - WARM)
    util = busy_h / sock_h
    out = dict(talep=int(tot), karsilanan_yuzde=srv.sum()/tot*100,
               kapsama_disi_yuzde=((lost_reason == 1) & m).sum()/tot*100,
               kuyruk_kaybi_yuzde=((lost_reason == 2) & m).sum()/tot*100,
               ort_bekleme_dk=float(w.mean()), p95_bekleme_dk=float(np.percentile(w, 95)),
               bekleyen_15dk_ustu_yuzde=float((w > 15).mean()*100),
               pik_ort_bekleme_dk=float((wait[pk]*60).mean()),
               yonlenen_yuzde=float(((nattempt > 1) & m).sum()/tot*100),
               ort_doluluk_yuzde=float(np.average(util, weights=sock_h)*100),
               doluluk_80_ustu_istasyon_yuzde=float((util > 0.8).mean()*100))
    return out, util, enerji

# Aynı iki aşamalı stokastik CMCLP, PuLP yerine highspy + seyrek matris (bellek dostu)
import numpy as np, time, highspy
from scipy.sparse import coo_matrix
def stokastik_cmclp_hs(W, p, P, CIFT_YENI, CIFT_MEV, C_YENI, C_MEVCUT, nI, ZAMAN_LIMITI, GAP):
    S, J = W.shape
    cols_cost = [np.zeros(nI)]; lb = [np.zeros(nI)]; ub = [np.ones(nI)]
    rows, cols, vals, rlo, rhi = [], [], [], [], []
    r = 0; c0 = nI
    # sum x <= P
    rows.append(np.zeros(nI, int)); cols.append(np.arange(nI)); vals.append(np.ones(nI)); rlo.append([-np.inf]); rhi.append([P]); r += 1
    for s in range(S):
        w = W[s]
        pn = CIFT_YENI[w[CIFT_YENI[:, 1]] > 0]; pe = CIFT_MEV[w[CIFT_MEV[:, 1]] > 0]
        nN, nE = len(pn), len(pe)
        zc = c0 + np.arange(nN); uc = c0 + nN + np.arange(nE); c0 += nN + nE
        cols_cost += [p[s] * w[pn[:, 1]], p[s] * w[pe[:, 1]]]; lb += [np.zeros(nN + nE)]; ub += [np.ones(nN + nE)]
        # talep: her j için sum z + sum u <= 1
        jr = r + np.concatenate([pn[:, 1], pe[:, 1]])
        rows.append(jr); cols.append(np.concatenate([zc, uc])); vals.append(np.ones(nN + nE))
        rlo.append(np.full(J, -np.inf)); rhi.append(np.ones(J)); r += J
        # yeni kapasite: sum w z - C x <= 0
        rows += [r + pn[:, 0], r + np.arange(nI)]; cols += [zc, np.arange(nI)]; vals += [w[pn[:, 1]], np.full(nI, -C_YENI)]
        rlo.append(np.full(nI, -np.inf)); rhi.append(np.zeros(nI)); r += nI
        # mevcut kapasite
        K = len(C_MEVCUT)
        rows.append(r + pe[:, 0]); cols.append(uc); vals.append(w[pe[:, 1]]); rlo.append(np.full(K, -np.inf)); rhi.append(np.asarray(C_MEVCUT, float)); r += K
        # z <= x (sıkılaştırma)
        rr = r + np.arange(nN)
        rows += [rr, rr]; cols += [zc, pn[:, 0]]; vals += [np.ones(nN), -np.ones(nN)]
        rlo.append(np.full(nN, -np.inf)); rhi.append(np.zeros(nN)); r += nN
    ncol = c0
    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, ncol)).tocsc()
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = ncol, r
    lp.col_cost_ = np.concatenate(cols_cost); lp.col_lower_ = np.concatenate(lb); lp.col_upper_ = np.concatenate(ub)
    lp.row_lower_ = np.concatenate(rlo); lp.row_upper_ = np.concatenate(rhi)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    lp.sense_ = highspy.ObjSense.kMaximize
    integ = [highspy.HighsVarType.kInteger] * nI + [highspy.HighsVarType.kContinuous] * (ncol - nI)
    lp.integrality_ = integ
    del A
    h = highspy.Highs(); h.setOptionValue("output_flag", False)
    h.setOptionValue("time_limit", float(ZAMAN_LIMITI)); h.setOptionValue("mip_rel_gap", float(GAP))
    h.passModel(lp); del lp
    t0 = time.time(); h.run(); sure = time.time() - t0
    x = np.array(h.getSolution().col_value[:nI]); xv = (x > 0.5).astype(int)
    info = h.getInfo()
    obj = info.objective_function_value; durum = h.modelStatusToString(h.getModelStatus()); gap = info.mip_gap
    h.clear(); del h; import gc; gc.collect()
    return xv, obj, dict(durum=durum, sure=round(sure, 1),
                                                    zaman_limiti=sure >= 0.97 * ZAMAN_LIMITI, gap=gap)

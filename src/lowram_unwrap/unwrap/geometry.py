"""Sheet assembly and intrinsic (z, s) parameterization: signed GASP partition, flank joining, recruitment, pinch/lateral bridging, island and radial-hook pruning, P-spline surface fitting.

Extracted from the validated research pipeline; the functions are kept numerically identical to the originals."""
import gc
import heapq
import json
import numpy as np
import os
import re
import tifffile
import time
from collections import defaultdict
from collections import defaultdict, deque
from scipy import ndimage as ndi
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree
import logging


_LOGGER = logging.getLogger(__name__)



def _log(*args):
    _LOGGER.debug(' '.join((str(a) for a in args)))


WIN_RE = re.compile('z(-?\\d+)_y(-?\\d+)_x(-?\\d+)')



def solve_gasp(nodes, WIN, E, theta=0.0, cl_mode='parallel', cl_pairs=None):
    par = {i: i for i in nodes}
    wins = {i: {WIN[i]} for i in nodes}
    mems = {i: {i} for i in nodes}
    forbid = {i: set(cl_pairs[i]) for i in nodes} if cl_pairs else {}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    adj = defaultdict(dict)
    for (a, b), w in E.items():
        adj[a][b] = [w, 1]
        adj[b][a] = [w, 1]
    hp = [(-w, a, b) for (a, b), w in E.items() if w > theta]
    heapq.heapify(hp)
    merges = 0
    while hp:
        nw, u, v = heapq.heappop(hp)
        ru, rv = (find(u), find(v))
        if ru == rv or rv not in adj[ru]:
            continue
        s, n = adj[ru][rv]
        mean = s / n
        if mean <= theta or abs(mean + nw) > 1e-09:
            continue
        if cl_mode == 'win' and wins[ru] & wins[rv]:
            continue
        if cl_mode == 'parallel' and forbid[ru] & mems[rv]:
            continue
        if len(mems[ru]) < len(mems[rv]):
            ru, rv = (rv, ru)
        par[rv] = ru
        wins[ru] |= wins[rv]
        mems[ru] |= mems[rv]
        if cl_mode == 'parallel':
            forbid[ru] |= forbid[rv]
        merges += 1
        for x, (s2, n2) in list(adj[rv].items()):
            if x == ru:
                continue
            if x in adj[ru]:
                adj[ru][x][0] += s2
                adj[ru][x][1] += n2
            else:
                adj[ru][x] = [s2, n2]
            adj[x][ru] = adj[ru][x]
            adj[x].pop(rv, None)
        adj.pop(rv, None)
        adj[ru].pop(rv, None)
        for x, (s2, n2) in adj[ru].items():
            if s2 / n2 > theta:
                heapq.heappush(hp, (-(s2 / n2), ru, x))
    return ({i: find(i) for i in nodes}, merges)



def check_local_pca_span_2(verts: np.ndarray, cell_sz: int=48):
    if len(verts) < 200:
        return (0.0, 0.0, 0.0)
    bx = (verts[:, 0] // cell_sz).astype(int)
    by = (verts[:, 1] // cell_sz).astype(int)
    bz = (verts[:, 2] // cell_sz).astype(int)
    cells = defaultdict(list)
    for idx_pt, kc in enumerate(zip(bx, by, bz)):
        cells[kc].append(idx_pt)
    spans = []
    for idxs_c in cells.values():
        if len(idxs_c) >= 30:
            pts_c = verts[idxs_c]
            ctr = pts_c - pts_c.mean(axis=0)
            _, evecs = np.linalg.eigh(ctr.T @ ctr / len(pts_c))
            q10, q90 = np.percentile(ctr @ evecs[:, 0], (10, 90))
            spans.append(float(q90 - q10))
    if not spans:
        return (0.0, 0.0, 0.0)
    return (float(max(spans)), float(np.percentile(spans, 95)), float(np.median(spans)))



def _diff_mat(k, order):
    D = np.eye(k)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D



class SmoothCylSurface:

    def __init__(self, z0, z1, th0, th1, dth_deg, R_grid, cos_a_grid):
        self.z0 = float(z0)
        self.z1 = float(z1)
        self.th0 = float(th0)
        self.th1 = float(th1)
        self.dth_deg = float(dth_deg)
        self.R_grid = R_grid
        self.cos_a_grid = cos_a_grid
        self.nz, self.nth = R_grid.shape

    def eval_R_and_cosa(self, z: np.ndarray, th_deg: np.ndarray):
        iz = np.clip(z - self.z0, 0.0, self.nz - 1.0)
        it = np.clip((th_deg - self.th0) / self.dth_deg, 0.0, self.nth - 1.0)
        R_hat = ndi.map_coordinates(self.R_grid, [iz, it], order=1, mode='nearest')
        cos_a = ndi.map_coordinates(self.cos_a_grid, [iz, it], order=1, mode='nearest')
        return (R_hat, cos_a)

    def normal_residuals(self, z: np.ndarray, th_deg: np.ndarray, R: np.ndarray) -> np.ndarray:
        R_hat, cos_a = self.eval_R_and_cosa(z, th_deg)
        return (R - R_hat) * cos_a



def _greedy_cl_free(scored, base_set, CL_par):
    chosen = []
    cset = set(base_set)
    for _, s in sorted(scored):
        if any((nb in cset for nb in CL_par.get(s, ()))):
            continue
        chosen.append(s)
        cset.add(s)
    return chosen



def _enforce_span48_cap_v2(s_base, rec_scored, SH, max_p95=7.0, base_p95=7.0, cell_sz=48):
    rec_map = {s: sc for sc, s in rec_scored}
    rec = [s for _, s in rec_scored]
    cap_all = max(max_p95, base_p95 + 0.15)
    while len(rec) >= 10:
        pts_top = np.concatenate([SH[s] for s in rec])
        _, p95_t, _ = check_local_pca_span_2(pts_top, cell_sz=cell_sz)
        pts_all = np.concatenate([SH[s] for s in list(s_base) + rec])
        _, p95_a, _ = check_local_pca_span_2(pts_all, cell_sz=cell_sz)
        if p95_t <= max_p95 and p95_a <= cap_all:
            break
        worst = max(rec, key=lambda s: rec_map[s])
        rec.remove(worst)
    return rec



def check_local_pca_span(verts: np.ndarray, cell_sz: int=48):
    if len(verts) < 200:
        return (0.0, 0.0, 0.0)
    bx = (verts[:, 0] // cell_sz).astype(np.int32)
    by = (verts[:, 1] // cell_sz).astype(np.int32)
    bz = (verts[:, 2] // cell_sz).astype(np.int32)
    cells = defaultdict(list)
    for idx_pt, kc in enumerate(zip(bx.tolist(), by.tolist(), bz.tolist())):
        cells[kc].append(idx_pt)
    spans = []
    for idxs_c in cells.values():
        if len(idxs_c) >= 30:
            pts_c = np.asarray(verts[idxs_c], dtype=np.float64)
            ctr = pts_c - pts_c.mean(axis=0)
            _, evecs = np.linalg.eigh(ctr.T @ ctr / len(pts_c))
            q10, q90 = np.percentile(ctr @ evecs[:, 0], (10, 90))
            spans.append(float(q90 - q10))
    if not spans:
        return (0.0, 0.0, 0.0)
    return (float(max(spans)), float(np.percentile(spans, 95)), float(np.median(spans)))



def precompute_sheet_polar(SH: dict, uz_u, ux_u, uy_u, th_med_global: float):
    pol = {}
    for sid, v in SH.items():
        z64 = np.asarray(v[:, 2], dtype=np.float64)
        x64 = np.asarray(v[:, 0], dtype=np.float64)
        y64 = np.asarray(v[:, 1], dtype=np.float64)
        xu = np.interp(z64, uz_u, ux_u)
        yu = np.interp(z64, uz_u, uy_u)
        dx, dy = (x64 - xu, y64 - yu)
        R64 = np.hypot(dx, dy)
        th_raw = np.arctan2(dy, dx)
        th_unw = th_med_global + np.angle(np.exp(1j * (th_raw - th_med_global)))
        th_deg = np.degrees(th_unw)
        pol[sid] = (np.ascontiguousarray(z64, dtype=np.float32), np.ascontiguousarray(th_deg, dtype=np.float32), np.ascontiguousarray(R64, dtype=np.float32))
    return pol



class SmoothCylSurfaceF64(SmoothCylSurface):

    def eval_R_and_cosa(self, z: np.ndarray, th_deg: np.ndarray):
        z64 = np.asarray(z, dtype=np.float64)
        t64 = np.asarray(th_deg, dtype=np.float64)
        iz = np.clip(z64 - self.z0, 0.0, self.nz - 1.0)
        it = np.clip((t64 - self.th0) / self.dth_deg, 0.0, self.nth - 1.0)
        R_hat = ndi.map_coordinates(self.R_grid, [iz, it], order=1, mode='nearest')
        cos_a = ndi.map_coordinates(self.cos_a_grid, [iz, it], order=1, mode='nearest')
        return (R_hat, cos_a)

    def normal_residuals(self, z: np.ndarray, th_deg: np.ndarray, R: np.ndarray) -> np.ndarray:
        R_hat, cos_a = self.eval_R_and_cosa(z, th_deg)
        return (np.asarray(R, dtype=np.float64) - R_hat) * cos_a



def auto_branch_center(SH: dict, uz_u: np.ndarray, ux_u: np.ndarray, uy_u: np.ndarray) -> float:
    sample_v = np.concatenate([v[::10] for v in SH.values()]).astype(np.float64)
    xu_s = np.interp(sample_v[:, 2], uz_u, ux_u)
    yu_s = np.interp(sample_v[:, 2], uz_u, uy_u)
    th_s = np.sort(np.arctan2(sample_v[:, 1] - yu_s, sample_v[:, 0] - xu_s))
    gaps = np.diff(np.concatenate([th_s, [th_s[0] + 2.0 * np.pi]]))
    i_max = int(np.argmax(gaps))
    gap_mid = th_s[i_max] + 0.5 * gaps[i_max]
    center = float((gap_mid + 2.0 * np.pi) % (2.0 * np.pi) - np.pi)
    _log(f'auto_branch_center : largest empty sector={np.degrees(gaps[i_max]):.1f} deg around {np.degrees(gap_mid):.1f} deg -> center={np.degrees(center):.1f} deg')
    return center


VOXEL_UM = 9.362



def _fit_pspline_2d_huber_sparse(z, th_deg, R, z_rng, th_rng, *, dz_knot=72.0, dth_knot=7.5, lam_z=0.0003, lam_th=0.0003, lam_mix=0.0008, delta=2.0, n_iter=8, max_pts=40000):
    z0, z1 = (float(z_rng[0]), float(z_rng[1]))
    t0, t1 = (float(th_rng[0]), float(th_rng[1]))
    step = max(1, len(z) // max_pts)
    zs = np.asarray(z[::step], dtype=np.float64)
    ts = np.asarray(th_deg[::step], dtype=np.float64)
    Rs = np.asarray(R[::step], dtype=np.float64)
    n = len(zs)
    nz_int = max(2, int(round((z1 - z0) / dz_knot)))
    nt_int = max(3, int(round((t1 - t0) / dth_knot)))
    tz = np.concatenate([np.full(4, z0), np.linspace(z0, z1, nz_int + 2)[1:-1], np.full(4, z1)])
    tt = np.concatenate([np.full(4, t0), np.linspace(t0, t1, nt_int + 2)[1:-1], np.full(4, t1)])
    Bz = BSpline.design_matrix(np.clip(zs, z0, z1), tz, 3).tocsr()
    Bt = BSpline.design_matrix(np.clip(ts, t0, t1), tt, 3).tocsr()
    kz, kt = (Bz.shape[1], Bt.shape[1])
    m = kz * kt
    if Bz.nnz == 4 * n and Bt.nnz == 4 * n:
        iz = Bz.indices.reshape(n, 4)
        vz = Bz.data.reshape(n, 4)
        it = Bt.indices.reshape(n, 4)
        vt = Bt.data.reshape(n, 4)
        cols = (iz[:, :, None] * kt + it[:, None, :]).reshape(-1)
        vals = (vz[:, :, None] * vt[:, None, :]).reshape(-1)
        indptr = np.arange(0, (n + 1) * 16, 16, dtype=np.int32)
        A = sparse.csr_matrix((vals, cols, indptr), shape=(n, m))
    else:
        rows_l, cols_l, vals_l = ([], [], [])
        for i in range(n):
            cz_i = Bz.indices[Bz.indptr[i]:Bz.indptr[i + 1]]
            vz_i = Bz.data[Bz.indptr[i]:Bz.indptr[i + 1]]
            ct_i = Bt.indices[Bt.indptr[i]:Bt.indptr[i + 1]]
            vt_i = Bt.data[Bt.indptr[i]:Bt.indptr[i + 1]]
            cc = (cz_i[:, None] * kt + ct_i[None, :]).ravel()
            vv = (vz_i[:, None] * vt_i[None, :]).ravel()
            rows_l.append(np.full(len(cc), i, dtype=np.int32))
            cols_l.append(cc)
            vals_l.append(vv)
        A = sparse.csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, m))
    At = A.T.tocsr()
    Dz2 = sparse.csr_matrix(_diff_mat(kz, 2))
    Dt2 = sparse.csr_matrix(_diff_mat(kt, 2))
    Dz1 = sparse.csr_matrix(_diff_mat(kz, 1))
    Dt1 = sparse.csr_matrix(_diff_mat(kt, 1))
    Pz = sparse.kron(Dz2.T @ Dz2, sparse.eye(kt, format='csr'), format='csr')
    Pt = sparse.kron(sparse.eye(kz, format='csr'), Dt2.T @ Dt2, format='csr')
    Pmix = sparse.kron(Dz1.T @ Dz1, Dt1.T @ Dt1, format='csr')
    sc = max(n / float(m), 1.0)
    P = (sc * (lam_z * Pz + lam_th * Pt + lam_mix * Pmix) + 1e-06 * sparse.eye(m, format='csr')).tocsc()
    w = np.ones(n, dtype=np.float64)
    c = np.zeros(m, dtype=np.float64)
    for it_i in range(n_iter):
        H = (At @ sparse.diags(w, format='csr') @ A).tocsc() + P
        rhs = At @ (w * Rs)
        c = spsolve(H, rhs)
        res = np.abs(Rs - A @ c)
        if it_i < 2:
            w = np.where(res <= 3.0, 1.0, 3.0 / np.maximum(res, 1e-06))
        else:
            w = np.where(res <= delta, 1.0, np.where(res <= 6.0, delta / np.maximum(res, 1e-06), 0.02))
    return (c.reshape(kz, kt), tz, tt)



def fit_robust_cyl_surface(sids: list, POL: dict, *, z_bounds: tuple, th_bounds: tuple, dth_deg: float=0.25, dz_knot: float=72.0, dth_knot: float=7.5, lam_z: float=0.0003, lam_th: float=0.0003, lam_mix: float=0.0008) -> SmoothCylSurfaceF64:
    z = np.concatenate([POL[s][0] for s in sids])
    th_deg = np.concatenate([POL[s][1] for s in sids])
    R = np.concatenate([POL[s][2] for s in sids])
    z0, z1 = (int(np.floor(z_bounds[0])), int(np.ceil(z_bounds[1])))
    th0 = float(np.floor(th_bounds[0] / dth_deg) * dth_deg)
    th1 = float(np.ceil(th_bounds[1] / dth_deg) * dth_deg)
    nz = z1 - z0 + 1
    nth = int(round((th1 - th0) / dth_deg)) + 1
    C, tz, tt = _fit_pspline_2d_huber_sparse(z, th_deg, R, (z0, z1), (th0, th1), dz_knot=dz_knot, dth_knot=dth_knot, lam_z=lam_z, lam_th=lam_th, lam_mix=lam_mix)
    z_vec = z0 + np.arange(nz, dtype=np.float64)
    th_vec = th0 + np.arange(nth, dtype=np.float64) * dth_deg
    Bz_g = BSpline.design_matrix(np.clip(z_vec, z0, z1), tz, 3)
    Bt_g = BSpline.design_matrix(np.clip(th_vec, th0, th1), tt, 3)
    R_grid = (Bt_g @ (Bz_g @ C).T).T
    dR_dz = np.gradient(R_grid, 1.0, axis=0)
    dR_dth = np.gradient(R_grid, np.radians(dth_deg), axis=1)
    cos_a_grid = 1.0 / np.sqrt(1.0 + (dR_dth / np.maximum(R_grid, 50.0)) ** 2 + dR_dz ** 2)
    return SmoothCylSurfaceF64(z0, z1, th0, th1, dth_deg, np.ascontiguousarray(R_grid, dtype=np.float32), np.ascontiguousarray(cos_a_grid, dtype=np.float32))



def _support_tree_3d(sids, SH: dict, stride: int=8) -> cKDTree:
    pts = np.concatenate([SH[s][::stride] for s in sids]).astype(np.float32, copy=False)
    return cKDTree(pts)



def _sheet_xyz_medians(SH: dict) -> dict:
    return {s: np.median(v[::8], axis=0).astype(np.float32) for s, v in SH.items()}



def _contact_normal_jump_3d(va: np.ndarray, tr_a: cKDTree, vb: np.ndarray, iab: np.ndarray, m5a: np.ndarray, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, max_pts: int=200, k_pca: int=32) -> np.ndarray:
    c_idx = np.where(m5a)[0]
    n_c = len(c_idx)
    if n_c == 0:
        return np.empty(0, dtype=np.float64)
    if n_c > max_pts:
        sel = c_idx[np.linspace(0, n_c - 1, max_pts, dtype=np.int64)]
    else:
        sel = c_idx
    k = min(int(k_pca), len(va))
    pts_a = np.asarray(va[sel], dtype=np.float64)
    pts_b = np.asarray(vb[iab[sel]], dtype=np.float64)
    fx_v = np.interp(pts_a[:, 2], uz_f, fx_f)
    fy_v = np.interp(pts_a[:, 2], uz_f, fy_f)
    out = np.empty(len(sel), dtype=np.float64)
    if k < 3:
        dx = pts_a[:, 0] - fx_v
        dy = pts_a[:, 1] - fy_v
        rn = np.maximum(np.hypot(dx, dy), 1e-09)
        out[:] = ((pts_b[:, 0] - pts_a[:, 0]) * dx + (pts_b[:, 1] - pts_a[:, 1]) * dy) / rn
        return out
    _, nbrs = tr_a.query(va[sel], k=k)
    for i in range(len(sel)):
        nb_pts = np.asarray(va[nbrs[i]], dtype=np.float64)
        ctr = nb_pts - nb_pts.mean(axis=0)
        _, ev = np.linalg.eigh(ctr.T @ ctr / len(nb_pts))
        n_loc = ev[:, 0]
        if n_loc[0] * (pts_a[i, 0] - fx_v[i]) + n_loc[1] * (pts_a[i, 1] - fy_v[i]) < 0.0:
            n_loc = -n_loc
        out[i] = float(np.dot(pts_b[i] - pts_a[i], n_loc))
    return out



def _grid_cells(sids, POL, dz: float=16.0, dth: float=1.5):
    z = np.concatenate([POL[s][0][::4] for s in sids])
    th = np.concatenate([POL[s][1][::4] for s in sids])
    return set(zip((z // dz).astype(int), (th // dth).astype(int)))



def _light_clean_group(sids, POL, prune_thr: float=3.5, dz_knot: float=85.0, dth_knot: float=6.0):
    z = np.concatenate([POL[s][0] for s in sids])
    th = np.concatenate([POL[s][1] for s in sids])
    zb = (float(z.min()), float(z.max()))
    tb = (float(th.min()), float(th.max()))
    if zb[1] - zb[0] < 32.0 or tb[1] - tb[0] < 4.0:
        return list(sids)
    sf = fit_robust_cyl_surface(sids, POL, z_bounds=zb, th_bounds=tb, dth_deg=0.25, dz_knot=dz_knot, dth_knot=dth_knot, lam_z=0.0005, lam_th=0.0005, lam_mix=0.001)
    kept = [s for s in sids if abs(float(np.median(sf.normal_residuals(*POL[s])))) <= prune_thr]
    return kept if len(kept) >= max(10, int(0.6 * len(sids))) else list(sids)



def _eval_pspline_with_local_smooth(sf, z_all, th_all, R_all, sig_z: float=8.0, sig_th_deg: float=1.0):
    z64 = np.asarray(z_all, dtype=np.float64)
    th64 = np.asarray(th_all, dtype=np.float64)
    R64 = np.asarray(R_all, dtype=np.float64)
    R_base, cos_a = sf.eval_R_and_cosa(z64, th64)
    dR = R64 - R_base
    iz = np.clip(np.rint(z64 - sf.z0).astype(np.int32), 0, sf.nz - 1)
    it = np.clip(np.rint((th64 - sf.th0) / sf.dth_deg).astype(np.int32), 0, sf.nth - 1)
    inliers = np.abs(dR * cos_a) <= 3.5
    sum_dr = np.zeros((sf.nz, sf.nth), dtype=np.float64)
    cnt = np.zeros((sf.nz, sf.nth), dtype=np.float64)
    np.add.at(sum_dr, (iz[inliers], it[inliers]), dR[inliers])
    np.add.at(cnt, (iz[inliers], it[inliers]), 1.0)
    sig = (sig_z, sig_th_deg / sf.dth_deg)
    num = ndi.gaussian_filter(sum_dr, sigma=sig, mode='nearest')
    den = ndi.gaussian_filter(cnt, sigma=sig, mode='nearest')
    dR_loc = np.where(den > 0.0001, num / np.maximum(den, 0.0001), 0.0)
    R_new = np.ascontiguousarray(np.asarray(sf.R_grid, dtype=np.float64) + dR_loc, dtype=np.float32)
    return SmoothCylSurfaceF64(sf.z0, sf.z1, sf.th0, sf.th1, sf.dth_deg, R_new, sf.cos_a_grid)



def _fit_local_smooth_surface(s_list, POL, dz_knot: float=110.0, dth_knot: float=5.0, sig_z: float=8.0, sig_th_deg: float=1.0):
    zf = np.concatenate([POL[s][0] for s in s_list])
    thf = np.concatenate([POL[s][1] for s in s_list])
    Rf = np.concatenate([POL[s][2] for s in s_list])
    sf = fit_robust_cyl_surface(s_list, POL, z_bounds=(float(zf.min()), float(zf.max())), th_bounds=(float(thf.min()), float(thf.max())), dth_deg=0.25, dz_knot=dz_knot, dth_knot=dth_knot, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
    return _eval_pspline_with_local_smooth(sf, zf, thf, Rf, sig_z=sig_z, sig_th_deg=sig_th_deg)



def decontaminate_cross_spire_3d(reconstructed: list, SH: dict, POL: dict, claimed: set, refit_fn, *, min_major_sheets: int=200, d3_close_vox: float=3.8, d3_hard_nonseed_vox: float=2.5, res_margin_vox: float=0.5, dz_knot: float=110.0, dth_knot: float=5.0):
    maj = [sp for sp in reconstructed if len(sp['sids']) >= min_major_sheets]
    if len(maj) < 2:
        return []
    tr_by_gid = {}
    pts_by_gid = {}
    for sp in maj:
        pts = np.concatenate([SH[s][::4] for s in sp['sids']]).astype(np.float32, copy=False)
        pts_by_gid[sp['seed_gid']] = pts
        tr_by_gid[sp['seed_gid']] = cKDTree(pts)
    suspects_by_gid = {}
    for sp in maj:
        g = sp['seed_gid']
        other_gids = [o['seed_gid'] for o in maj if o['seed_gid'] != g]
        tr_other_all = cKDTree(np.concatenate([pts_by_gid[og] for og in other_gids]))
        susp = {}
        for s in sp['sids']:
            p4 = SH[s][::4]
            d_all = float(np.median(tr_other_all.query(p4)[0]))
            if d_all < d3_close_vox:
                best_og, best_d = (None, 1000000000.0)
                for og in other_gids:
                    do = float(np.median(tr_by_gid[og].query(p4)[0]))
                    if do < best_d:
                        best_d = do
                        best_og = og
                if best_d < d3_close_vox:
                    susp[s] = (best_og, best_d)
        suspects_by_gid[g] = susp
        del tr_other_all
        gc.collect()
    del tr_by_gid, pts_by_gid
    gc.collect()
    sf_clean_by_gid = {}
    for sp in maj:
        g = sp['seed_gid']
        seed_core = sp.get('seed_core_sids', set())
        susp_nonseed = {s for s in suspects_by_gid[g] if s not in seed_core}
        clean_sids = [s for s in sp['sids'] if s not in susp_nonseed]
        if len(clean_sids) < 20:
            clean_sids = sp['sids']
        sf_clean_by_gid[g] = _fit_local_smooth_surface(clean_sids, POL, dz_knot=dz_knot, dth_knot=dth_knot)
    removals_by_gid = defaultdict(list)
    decontam_log = []
    for sp in maj:
        g = sp['seed_gid']
        seed_core = sp.get('seed_core_sids', set())
        sf_self = sf_clean_by_gid[g]
        for s, (og, d3_o) in suspects_by_gid[g].items():
            in_seed = s in seed_core
            if not in_seed and d3_o < d3_hard_nonseed_vox:
                res_self = abs(float(np.median(sf_self.normal_residuals(*POL[s]))))
                res_other = abs(float(np.median(sf_clean_by_gid[og].normal_residuals(*POL[s]))))
                removals_by_gid[g].append(s)
                decontam_log.append({'spire_gid': int(g), 'sid': int(s), 'in_seed': False, 'other_gid': int(og), 'd3_med_vox': round(d3_o, 2), 'res_self_vox': round(res_self, 2), 'res_other_vox': round(res_other, 2), 'reason': 'nonseed_d3_lt_2p5'})
                continue
            sf_other = sf_clean_by_gid[og]
            res_self = abs(float(np.median(sf_self.normal_residuals(*POL[s]))))
            res_other = abs(float(np.median(sf_other.normal_residuals(*POL[s]))))
            if res_other <= res_self + res_margin_vox:
                removals_by_gid[g].append(s)
                decontam_log.append({'spire_gid': int(g), 'sid': int(s), 'in_seed': bool(in_seed), 'other_gid': int(og), 'd3_med_vox': round(d3_o, 2), 'res_self_vox': round(res_self, 2), 'res_other_vox': round(res_other, 2), 'reason': 'd3_lt_3p8_and_res_other_le_self_plus_0p5'})
    del sf_clean_by_gid
    gc.collect()
    n_refit = 0
    for sp in maj:
        g = sp['seed_gid']
        rem = set(removals_by_gid.get(g, ()))
        if not rem:
            continue
        kept = [s for s in sp['sids'] if s not in rem]
        if len(kept) < 30:
            continue
        claimed.difference_update(rem)
        refit_fn(sp, kept)
        n_refit += 1
        _log(f"  DECONTAM_3D g{g:5d}: removed {len(rem):2d} sheet(s) ({len(sp['sids']) + len(rem)}f -> {len(kept)}f) | p95={sp['span48_p95_vox']:.2f} | sids={sorted(rem)[:10]}")
    _log(f'decontaminate_cross_spire_3d : {len(decontam_log)} sheets removed over {n_refit} major wrap(s)')
    return decontam_log



def _bridge_single_pass_v3_wavefront(out_main, lab_par, SH, POL, CL_par, sh_xyz_med, *, sides=('top', 'bottom'), min_target_sheets=200, min_stop_gap_vox=200.0, anchor_height_vox=600.0, guide_min_ext_sheets=45, guide_min_anc_sheets=30, guide_dn_range=(7.0, 28.0), guide_max_ext_p95=8.0, guide_sup_dist_3d_vox=55.0, gasp_min_group_sheets=8, gasp_dn_tol_vox=4.5, max_group_cl_frac=0.1, sheet_dn_band_vox=(5.5, 24.0), min_3d_clear_vox=4.5, prune_med_vox=3.5, prune_p90_vox=5.5, recruit_med_vox=3.0, recruit_p90_vox=5.0, local_sup_dist_3d_vox=95.0, min_bridge_gain=18, max_span48_p95=7.0, dz_knot=110.0, dth_knot=5.0):
    out_sids = {k: list(v) for k, v in out_main.items()}
    s_zmed = {s: float(np.median(POL[s][0])) for s in POL}
    s_thmed = {s: float(np.median(POL[s][1])) for s in POL}
    all_z_claimed = [s_zmed[s] for sl in out_sids.values() for s in sl]
    z_col_min, z_col_max = (float(min(all_z_claimed)), float(max(all_z_claimed)))
    _log(f'BRIDGE_PINCHED_V3_3D (1-hop wavefront): column z=[{z_col_min:.0f}, {z_col_max:.0f}], wraps={len(out_sids)}')
    sf_cache, tr_cache = ({}, {})

    def get_sf(tag):
        if tag not in sf_cache:
            sf_cache[tag] = _fit_local_smooth_surface(out_sids[tag], POL, dz_knot=dz_knot, dth_knot=dth_knot)
        return sf_cache[tag]

    def get_tr(tag):
        if tag not in tr_cache:
            tr_cache[tag] = _support_tree_3d(out_sids[tag], SH, stride=8)
        return tr_cache[tag]
    g_pref = float(guide_sup_dist_3d_vox) + 230.0
    l_pref = float(local_sup_dist_3d_vox) + 230.0
    bridge_log = []
    for side in sides:
        bridged_side = set()
        failed_states = set()
        while True:
            wave_cands = []
            for tag in list(out_sids.keys()):
                if tag in bridged_side:
                    continue
                s_target = list(out_sids[tag])
                if len(s_target) < min_target_sheets:
                    continue
                zs_t = np.array([s_zmed[s] for s in s_target])
                if side == 'top':
                    z_p = float(np.percentile(zs_t, 1.0))
                    if z_p <= z_col_min + min_stop_gap_vox:
                        continue
                    in_ext = lambda z, zp=z_p: z_col_min - 64.0 <= z <= zp + 64.0
                    in_ext_strict = lambda z, zp=z_p: z < zp
                    in_anc = lambda z, zp=z_p: zp <= z <= zp + anchor_height_vox
                    in_loc = lambda z, zp=z_p: z <= zp + anchor_height_vox
                else:
                    z_p = float(np.percentile(zs_t, 99.0))
                    if z_p >= z_col_max - min_stop_gap_vox:
                        continue
                    in_ext = lambda z, zp=z_p: zp - 64.0 <= z <= z_col_max + 64.0
                    in_ext_strict = lambda z, zp=z_p: z > zp
                    in_anc = lambda z, zp=z_p: zp - anchor_height_vox <= z <= zp
                    in_loc = lambda z, zp=z_p: z >= zp - anchor_height_vox
                anchor_s = [s for s in s_target if in_anc(s_zmed[s])]
                if len(anchor_s) < 20:
                    continue
                guides = []
                for ntag, nsl in out_sids.items():
                    if ntag == tag:
                        continue
                    n_ext = sum((1 for s in nsl if in_ext_strict(s_zmed[s])))
                    n_anc = sum((1 for s in nsl if in_anc(s_zmed[s])))
                    if n_ext < guide_min_ext_sheets or n_anc < guide_min_anc_sheets:
                        continue
                    sf_n = get_sf(ntag)
                    dns = [float(np.median(sf_n.normal_residuals(*POL[s]))) for s in anchor_s]
                    dmed = float(np.median(dns))
                    if not guide_dn_range[0] <= abs(dmed) <= guide_dn_range[1]:
                        continue
                    ext_s = [s for s in nsl if in_ext(s_zmed[s])]
                    if len(ext_s) < 10:
                        continue
                    _, p95_g, _ = check_local_pca_span(np.concatenate([SH[s] for s in ext_s]), cell_sz=48)
                    if p95_g <= guide_max_ext_p95:
                        guides.append((abs(dmed) > 19.0, abs(dmed), -n_ext, p95_g, dmed, ntag, sf_n, get_tr(ntag)))
                if not guides:
                    continue
                guides.sort()
                _, abs_d, neg_next, p95_g, dmed0, g_tag, sf_g, tr_g = guides[0]
                state_key = (tag, g_tag, len(out_sids[g_tag]))
                if state_key in failed_states:
                    continue
                wave_cands.append((abs_d, neg_next, -len(s_target), tag, z_p, dmed0, g_tag, sf_g, tr_g, p95_g, in_ext, in_loc))
            if not wave_cands:
                break
            wave_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            abs_d, neg_next, _, tag, z_p, dmed0, g_tag, sf_g, tr_g, p95_g, in_ext, in_loc = wave_cands[0]
            state_key = (tag, g_tag, len(out_sids[g_tag]))
            s_target = list(out_sids[tag])
            sgn = 1.0 if dmed0 > 0 else -1.0
            other_pts = np.concatenate([SH[s][::4] for otag, osl in out_sids.items() if otag != tag for s in osl]).astype(np.float32, copy=False)
            tr_other_3d = cKDTree(other_pts)
            del other_pts
            d3_cache = {}

            def d3_other(s):
                if s not in d3_cache:
                    d3_cache[s] = float(np.median(tr_other_3d.query(SH[s][::4])[0]))
                return d3_cache[s]
            all_claimed = {s for sl in out_sids.values() for s in sl}
            target_set = set(s_target)
            uncl_ext = []
            uncl_by_g = defaultdict(list)
            s_dn_g = {}
            for s in SH:
                if s in all_claimed:
                    continue
                zm = s_zmed[s]
                if not in_ext(zm):
                    continue
                if float(tr_g.query(sh_xyz_med[s])[0]) > g_pref:
                    continue
                if float(np.median(tr_g.query(SH[s][::8])[0])) > guide_sup_dist_3d_vox:
                    continue
                dn = float(np.median(sf_g.normal_residuals(*POL[s])))
                s_dn_g[s] = dn
                uncl_ext.append(s)
                uncl_by_g[lab_par[s]].append(s)
            c1_scored = []
            picked_groups = []
            for g, sl in sorted(uncl_by_g.items(), key=lambda kv: -len(kv[1])):
                if len(sl) < gasp_min_group_sheets:
                    continue
                n_cl_g = sum((1 for s in sl if any((nb in target_set for nb in CL_par.get(s, ())))))
                if n_cl_g / len(sl) > max_group_cl_frac:
                    continue
                g_dn = float(np.median([s_dn_g[s] for s in sl]))
                if abs(g_dn - dmed0) <= gasp_dn_tol_vox:
                    picked_groups.append({'gasp_id': int(g), 'n_uncl': len(sl), 'n_cl_border': int(n_cl_g), 'med_dn_vs_guide': round(g_dn, 2)})
                    for s in sl:
                        if sheet_dn_band_vox[0] <= sgn * s_dn_g[s] <= sheet_dn_band_vox[1] and d3_other(s) >= min_3d_clear_vox:
                            c1_scored.append((abs(s_dn_g[s] - dmed0), s))
            rec = _greedy_cl_free(c1_scored, target_set, CL_par)
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            s_loc = [s for s in s_target if in_loc(s_zmed[s])]
            c2_scored = []
            for _ in range(2):
                sf_j = _fit_local_smooth_surface(s_loc + rec, POL, dz_knot=dz_knot, dth_knot=dth_knot)
                tr_j = _support_tree_3d(s_loc + rec, SH, stride=8)
                rset = set(rec)
                c2_scored = []
                for s in uncl_ext:
                    if float(tr_j.query(sh_xyz_med[s])[0]) > l_pref:
                        continue
                    if float(np.median(tr_j.query(SH[s][::8])[0])) > local_sup_dist_3d_vox:
                        continue
                    dn = np.abs(sf_j.normal_residuals(*POL[s]))
                    med, p90 = (float(np.median(dn)), float(np.percentile(dn, 90)))
                    tm, tp = (prune_med_vox, prune_p90_vox) if s in rset else (recruit_med_vox, recruit_p90_vox)
                    if med <= tm and p90 <= tp and (d3_other(s) >= min_3d_clear_vox):
                        c2_scored.append((med, s))
                del tr_j
                rec = _greedy_cl_free(c2_scored, target_set, CL_par)
                if len(rec) < min_bridge_gain:
                    break
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            _, base_p95, _ = check_local_pca_span(np.concatenate([SH[s] for s in s_target]), cell_sz=48)
            score_map = {s: sc for sc, s in c2_scored}
            rec = _enforce_span48_cap_v2(s_target, [(score_map.get(s, 0.0), s) for s in rec], SH, max_p95=max_span48_p95, base_p95=float(base_p95))
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            joint = list(s_target) + list(rec)
            jset = set(joint)
            n_cl = sum((1 for s in jset for nb in CL_par.get(s, ()) if nb in jset)) // 2
            _, p95_ext, med_ext = check_local_pca_span(np.concatenate([SH[s] for s in rec]), cell_sz=48)
            _, p95_all, med_all = check_local_pca_span(np.concatenate([SH[s] for s in joint]), cell_sz=48)
            min_d3_rec = float(min((d3_other(s) for s in rec)))
            med_d3_rec = float(np.median([d3_other(s) for s in rec]))
            z_ext = [s_zmed[s] for s in rec]
            th_ext = [s_thmed[s] for s in rec]
            del tr_other_3d
            gc.collect()
            out_sids[tag] = joint
            sf_cache.pop(tag, None)
            tr_cache.pop(tag, None)
            bridged_side.add(tag)
            failed_states.clear()
            rec_entry = {'tag': tag, 'side': side, 'guide_tag': g_tag, 'guide_n_ext': int(-neg_next), 'guide_ext_p95': round(float(p95_g), 2), 'dmed0_vs_guide_vox': round(float(dmed0), 2), 'z_pinch_vox': round(float(z_p), 1), 'n_orig': len(s_target), 'n_added': len(rec), 'n_total': len(joint), 'z_added_range': [round(float(min(z_ext)), 1), round(float(max(z_ext)), 1)], 'th_added_range': [round(float(min(th_ext)), 1), round(float(max(th_ext)), 1)], 'picked_gasp_groups': picked_groups, 'cl_par_after': int(n_cl), 'span48_ext_med': round(float(med_ext), 2), 'span48_ext_p95': round(float(p95_ext), 2), 'span48_full_med': round(float(med_all), 2), 'span48_full_p95': round(float(p95_all), 2), 'd3_other_min_vox': round(min_d3_rec, 2), 'd3_other_med_vox': round(med_d3_rec, 2)}
            bridge_log.append(rec_entry)
            _log(f'  BRIDGE_V3_3D [{side}] {tag} via {g_tag} (dn0={dmed0:+.2f}): {len(s_target)}f -> {len(joint)}f (+{len(rec)}f) | z_add=[{min(z_ext):.0f},{max(z_ext):.0f}] th=[{min(th_ext):.0f},{max(th_ext):.0f}] | ext p95={p95_ext:.2f} full p95={p95_all:.2f} | d3_min={min_d3_rec:.2f} | CL_par={n_cl}')
    del sf_cache, tr_cache
    gc.collect()
    return (out_sids, bridge_log)



def bridge_pinched_spire_from_neighbors_v3(spires_sids: dict, lab_par: dict, SH: dict, POL: dict, CL_par: dict, *, sides=('top', 'bottom'), cap_max_sheets: int=250, cap_max_zspan_vox: float=2200.0, n_passes: int=2, max_group_cl_frac: float=0.1, **kwargs):
    s_zmed = {s: float(np.median(POL[s][0])) for s in POL}
    sh_xyz_med = _sheet_xyz_medians(SH)
    main_sids, cap_sids = ({}, {})
    for tag, sl in spires_sids.items():
        zs = np.array([s_zmed[s] for s in sl])
        z_span = float(np.percentile(zs, 99.0) - np.percentile(zs, 1.0)) if len(zs) >= 5 else 0.0
        if len(sl) < cap_max_sheets and z_span < cap_max_zspan_vox:
            cap_sids[tag] = list(sl)
        else:
            main_sids[tag] = list(sl)
    _log(f'BRIDGE_V3_3D: {len(main_sids)} main columns, {len(cap_sids)} detached caps released ({sum((len(v) for v in cap_sids.values()))}f)')
    out_main = {k: list(v) for k, v in main_sids.items()}
    all_logs = []
    for ipass in range(1, n_passes + 1):
        _log(f'--- BRIDGE_V3_3D pass {ipass}/{n_passes} ---')
        out_main, plog = _bridge_single_pass_v3_wavefront(out_main, lab_par, SH, POL, CL_par, sh_xyz_med, sides=sides, max_group_cl_frac=max_group_cl_frac, **kwargs)
        for entry in plog:
            entry['bridge_pass'] = ipass
        all_logs.extend(plog)
        if not plog:
            break
    claimed_main = {s for sl in out_main.values() for s in sl}
    out_all = dict(out_main)
    kept_caps = []
    for tag, sl in cap_sids.items():
        rem = [s for s in sl if s not in claimed_main]
        if len(rem) >= 50:
            out_all[tag] = rem
            kept_caps.append(f'{tag}({len(rem)}/{len(sl)}f)')
    del sh_xyz_med
    gc.collect()
    _log(f'BRIDGE_V3_3D done: {len(all_logs)} bridges, residual caps kept: {kept_caps}')
    return (out_all, all_logs)



def prune_detached_geodesic_islands_3d(spires_sids: dict, SH: dict, *, min_spire_sheets: int=200, edge_dist_vox: float=95.0, max_island_sheets: int=8, min_sep_vox: float=140.0):
    out = {}
    island_log = []
    for tag, sl in spires_sids.items():
        if len(sl) < min_spire_sheets:
            out[tag] = list(sl)
            continue
        sids = list(sl)
        n = len(sids)
        pts_3d = [SH[s][::4] for s in sids]
        centers = np.array([np.median(p, axis=0) for p in pts_3d], dtype=np.float64)
        trs = [cKDTree(p) for p in pts_3d]
        tr_c = cKDTree(centers)
        adj = [[] for _ in range(n)]
        for i, j in tr_c.query_pairs(r=360.0):
            if float(np.min(trs[i].query(pts_3d[j])[0])) <= edge_dist_vox:
                adj[i].append(j)
                adj[j].append(i)
        vis = [False] * n
        comps = []
        for i in range(n):
            if vis[i]:
                continue
            q = deque([i])
            vis[i] = True
            comp = []
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        q.append(v)
            comps.append(comp)
        if len(comps) <= 1:
            out[tag] = sids
            continue
        comps.sort(key=len, reverse=True)
        main_comp = comps[0]
        tr_main = cKDTree(np.concatenate([pts_3d[i] for i in main_comp]))
        drop_idx = set()
        for comp in comps[1:]:
            if len(comp) < max_island_sheets:
                c_pts = np.concatenate([pts_3d[i] for i in comp])
                d_min = float(np.min(tr_main.query(c_pts)[0]))
                if d_min > min_sep_vox:
                    drop_idx.update(comp)
                    rem_sids = [int(sids[i]) for i in comp]
                    z_rng = [round(float(c_pts[:, 2].min()), 1), round(float(c_pts[:, 2].max()), 1)]
                    island_log.append({'tag': tag, 'n_removed': len(comp), 'd_min_main_3d_vox': round(d_min, 1), 'z_range': z_rng, 'sids': rem_sids})
        if drop_idx:
            kept = [sids[i] for i in range(n) if i not in drop_idx]
            out[tag] = kept
            _log(f'  ISLAND_PRUNE_3D {tag}: removed {len(drop_idx)} sheet(s) in detached island(s) ({n}f -> {len(kept)}f)')
        else:
            out[tag] = sids
    _log(f'prune_detached_geodesic_islands_3d : {len(island_log)} island(s) removed')
    return (out, island_log)



def _recruit_one_pass_3d_vec(cur_sids, surf, zb, tb, SH, POL, sh_meta, sh_xyz_med, CL_par, claimed, recruit_med_thr, recruit_p90_thr, max_recruit_gap_vox, tr_other_3d=None, min_3d_clear_vox=4.5):
    kept_set = set(cur_sids)
    forbid_set = set()
    for s in cur_sids:
        forbid_set |= CL_par.get(s, set())
    tr_cur_3d = _support_tree_3d(cur_sids, SH, stride=8)
    pref_thr = float(max_recruit_gap_vox) + 230.0
    L = []
    for s in SH:
        if s in claimed or s in kept_set or s in forbid_set:
            continue
        zm, thm, _, _, _, _, _ = sh_meta[s]
        if zm < zb[0] or zm > zb[1] or thm < tb[0] or (thm > tb[1]):
            continue
        L.append(s)
    cands = []
    n_blocked_3d = 0
    if L:
        d_pref = tr_cur_3d.query(np.stack([sh_xyz_med[s] for s in L]), workers=-1)[0]
        L = [s for s, d in zip(L, d_pref) if not float(d) > pref_thr]
    if L:
        pts = [SH[s][::8] for s in L]
        lens = np.array([len(p) for p in pts])
        dall = tr_cur_3d.query(np.concatenate(pts), workers=-1)[0]
        meds = [float(np.median(seg)) for seg in np.split(dall, np.cumsum(lens)[:-1])]
        L = [s for s, m in zip(L, meds) if not m > max_recruit_gap_vox]
    for s in L:
        z_f, th_f, R_f = POL[s]
        in_dom = (z_f >= zb[0]) & (z_f <= zb[1]) & (th_f >= tb[0]) & (th_f <= tb[1])
        if float(np.mean(in_dom)) < 0.7:
            continue
        dn_f = surf.normal_residuals(z_f[in_dom], th_f[in_dom], R_f[in_dom])
        med_abs = abs(float(np.median(dn_f)))
        p90_abs = float(np.percentile(np.abs(dn_f), 90))
        if med_abs <= recruit_med_thr and p90_abs <= recruit_p90_thr:
            if tr_other_3d is not None:
                d3_med = float(np.median(tr_other_3d.query(SH[s][::4])[0]))
                if d3_med < min_3d_clear_vox:
                    n_blocked_3d += 1
                    continue
            cands.append((med_abs, p90_abs, s))
    del tr_cur_3d
    cands.sort(key=lambda x: (x[0], x[1]))
    kept = list(cur_sids)
    recruited = []
    for _, _, s in cands:
        if s in forbid_set:
            continue
        kept.append(s)
        kept_set.add(s)
        forbid_set |= CL_par.get(s, set())
        recruited.append(s)
    return (kept, recruited, n_blocked_3d)



def prune_and_recruit_local_z_locked_v3_fast3(G: dict, SH: dict, CL_par: dict, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, min_seed_sheets: int=70, min_sib_sheets: int=20, min_spire_sep_vox: float=7.0, prune_med_thr: float=3.5, recruit_med_thr: float=2.5, recruit_p90_thr: float=4.0, max_recruit_gap_vox: float=140.0, th_margin_per_pass_deg: float=18.0, dz_knot_fixed: float=110.0, dth_knot_fixed: float=5.0, local_z_margin: float=192.0, n_post_absorb_passes: int=6, sub_stride: int=8, real_sup_3d_vox: float=45.0, phase2_sup_3d_vox: float=85.0, min_3d_clear_vox: float=4.5, min_other_sheets_3d: int=120, min_major_sheets_decontam: int=200):
    th_med_global = auto_branch_center(SH, uz_f, fx_f, fy_f)
    th_ref_deg = float(np.degrees(th_med_global))
    POL = precompute_sheet_polar(SH, uz_f, fx_f, fy_f, th_med_global)
    sh_xyz_med = _sheet_xyz_medians(SH)
    all_z = np.concatenate([POL[s][0][::10] for s in SH])
    all_th = np.concatenate([POL[s][1][::10] for s in SH])
    z_glob = (float(np.floor(all_z.min())), float(np.ceil(all_z.max())))
    th_glob = (float(np.floor(all_th.min())), float(np.ceil(all_th.max())))
    sh_meta = {}
    for sid, (z, th, R) in POL.items():
        sh_meta[sid] = (float(np.median(z)), float(np.median(th)), float(np.median(R)), float(z.min()), float(z.max()), float(th.min()), float(th.max()))
    seed_groups = sorted([(gid, mem, sum((len(SH[s]) for s in mem))) for gid, mem in G.items() if len(mem) >= min_sib_sheets], key=lambda x: -x[2])
    claimed = set()
    reconstructed = []
    absorption_log = []
    sib_owner = {}
    total_blocked_3d = {'p1_disc': 0, 'p1_abs': 0, 'p2_abs': 0, 'p3_rec': 0}
    schedule = [(dz_knot_fixed + 20.0, dth_knot_fixed + 2.5, 0.0006, 0.0006, 0.0012), (dz_knot_fixed + 5.0, dth_knot_fixed + 1.0, 0.0003, 0.0003, 0.0008), (dz_knot_fixed, dth_knot_fixed, 0.0002, 0.0002, 0.0005)]
    tree_ver = [0]
    other_tree_cache = {}

    def _get_other_3d_tree(exclude_seed_gid):
        key = (exclude_seed_gid, tree_ver[0])
        if key in other_tree_cache:
            return other_tree_cache[key]
        other_pts_list = [SH[s][::4] for sp in reconstructed if sp['seed_gid'] != exclude_seed_gid and len(sp['sids']) >= min_other_sheets_3d for s in sp['sids']]
        other_tree_cache.clear()
        gc.collect()
        if not other_pts_list:
            other_tree_cache[key] = None
            return None
        tr = cKDTree(np.concatenate(other_pts_list).astype(np.float32, copy=False))
        other_tree_cache[key] = tr
        return tr

    def _refit_host_global(prev, kept_sids):
        z_f = np.concatenate([POL[s][0] for s in kept_sids])
        th_f = np.concatenate([POL[s][1] for s in kept_sids])
        zb_f = (float(np.percentile(z_f, 0.2)), float(np.percentile(z_f, 99.8)))
        tb_f = (float(np.percentile(th_f, 0.2)), float(np.percentile(th_f, 99.8)))
        sf_fin = fit_robust_cyl_surface(kept_sids, POL, z_bounds=zb_f, th_bounds=tb_f, dth_deg=0.25, dz_knot=dz_knot_fixed, dth_knot=dth_knot_fixed, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
        verts_f = np.concatenate([SH[s] for s in kept_sids])
        max_sp, p95_sp, med_sp = check_local_pca_span(verts_f, cell_sz=48)
        R_at_ref, _ = sf_fin.eval_R_and_cosa(np.array([8160.0]), np.array([th_ref_deg]))
        prev['sids'] = [int(s) for s in kept_sids]
        prev['n_sheets_final'] = len(kept_sids)
        prev['n_verts_final'] = int(len(verts_f))
        prev['surf'] = sf_fin
        prev['sup_tree_3d'] = _support_tree_3d(kept_sids, SH, stride=8)
        prev['R_at_z8160_ref'] = round(float(R_at_ref[0]), 1)
        prev['th_span_deg'] = [round(float(tb_f[0]), 1), round(float(tb_f[1]), 1)]
        prev['z_span'] = [round(float(zb_f[0]), 1), round(float(zb_f[1]), 1)]
        prev['span48_med_vox'] = round(med_sp, 2)
        prev['span48_p95_vox'] = round(p95_sp, 2)
        prev['span48_max_vox'] = round(max_sp, 2)
        tree_ver[0] += 1
        other_tree_cache.clear()
        gc.collect()
        return p95_sp

    def try_absorb_into_local_z(prev, sib_gid, avail_sib, phase_tag='p1'):
        if len(avail_sib) < min_sib_sheets:
            return False
        if sib_gid in sib_owner and sib_owner[sib_gid] != prev['seed_gid']:
            return False
        z_sib_min = min((sh_meta[s][3] for s in avail_sib))
        z_sib_max = max((sh_meta[s][4] for s in avail_sib))
        z_lo, z_hi = (z_sib_min - local_z_margin, z_sib_max + local_z_margin)
        host_loc = [s for s in prev['sids'] if sh_meta[s][4] >= z_lo and sh_meta[s][3] <= z_hi]
        if len(host_loc) < 15:
            return False
        zh_l = np.concatenate([POL[s][0] for s in host_loc])
        thh_l = np.concatenate([POL[s][1] for s in host_loc])
        ps_loc = fit_robust_cyl_surface(host_loc, POL, z_bounds=(float(np.percentile(zh_l, 0.2)), float(np.percentile(zh_l, 99.8))), th_bounds=(float(np.percentile(thh_l, 0.2)), float(np.percentile(thh_l, 99.8))), dth_deg=0.25, dz_knot=dz_knot_fixed, dth_knot=dth_knot_fixed, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
        tr_sup_3d = _support_tree_3d(host_loc, SH, stride=8)
        sib_in = []
        for s in avail_sib:
            z_f, th_f, R_f = POL[s]
            in_d = (z_f >= ps_loc.z0) & (z_f <= ps_loc.z1) & (th_f >= ps_loc.th0) & (th_f <= ps_loc.th1)
            if in_d.any():
                ds_3d = tr_sup_3d.query(SH[s][in_d][::4])[0]
                frac_sup = float(np.mean(ds_3d <= real_sup_3d_vox)) * float(np.mean(in_d))
            else:
                frac_sup = 0.0
            if frac_sup >= 0.45:
                dn = ps_loc.normal_residuals(z_f[in_d], th_f[in_d], R_f[in_d])
                if abs(float(np.median(dn))) <= 4.8:
                    sib_in.append(s)
            else:
                sib_in.append(s)
        del tr_sup_3d
        if len(sib_in) < min(15, min_sib_sheets):
            return False
        sib_clean = _light_clean_group(sib_in, POL, prune_thr=3.5, dz_knot=85.0, dth_knot=6.0)
        if len(sib_clean) < min(15, min_sib_sheets):
            return False
        v_sib_full = np.concatenate([SH[s] for s in sib_clean])
        _, p95_sib, _ = check_local_pca_span(v_sib_full, cell_sz=48)
        if p95_sib > 7.0:
            sib_clean = [s for s in sib_clean if abs(float(np.median(ps_loc.normal_residuals(*POL[s])))) <= prune_med_thr]
            if len(sib_clean) < min(15, min_sib_sheets):
                return False
            v_sib_full = np.concatenate([SH[s] for s in sib_clean])
            _, p95_sib, _ = check_local_pca_span(v_sib_full, cell_sz=48)
            if p95_sib > 7.0:
                return False
        v_prev = np.concatenate([SH[s] for s in host_loc])[::sub_stride]
        v_sib = v_sib_full[::sub_stride]
        tr_prev = cKDTree(v_prev)
        tr_sib = cKDTree(v_sib)
        d_sp, i_sp = tr_prev.query(v_sib)
        d_ps, i_ps = tr_sib.query(v_prev)
        n5 = int((d_sp <= 5.0).sum()) * sub_stride
        if n5 < 25:
            return False
        p05_min = min(float(np.percentile(d_sp, 5)), float(np.percentile(d_ps, 5)))
        if p05_min > 2.8:
            return False
        m5s, m5p = (d_sp <= 5.0, d_ps <= 5.0)
        dn_sp = _contact_normal_jump_3d(v_sib, tr_sib, v_prev, i_sp, m5s, uz_f, fx_f, fy_f)
        dn_ps = _contact_normal_jump_3d(v_prev, tr_prev, v_sib, i_ps, m5p, uz_f, fx_f, fy_f)
        dn_vals = np.concatenate([dn_sp, -dn_ps])
        if len(dn_vals) == 0:
            return False
        med_dn3d = float(np.median(dn_vals))
        if abs(med_dn3d) > 2.2:
            return False
        prev_set = set(prev['sids'])
        prev_forbid = set()
        for s in prev['sids']:
            prev_forbid |= CL_par.get(s, set())
        tr_other_3d = _get_other_3d_tree(prev['seed_gid'])
        n_blk_sib = 0
        sib_ok = []
        for s in sib_clean:
            if s in prev_set or s in prev_forbid:
                continue
            if tr_other_3d is not None:
                if float(np.median(tr_other_3d.query(SH[s][::4])[0])) < min_3d_clear_vox:
                    n_blk_sib += 1
                    continue
            sib_ok.append(s)
        n_cl = len([s for s in sib_clean if s in prev_forbid])
        if n_cl > max(8, int(0.1 * min(len(host_loc), len(sib_clean)))) or len(sib_ok) < 10:
            return False
        s_loc_union = list(host_loc) + sib_ok
        zl_u = np.concatenate([POL[s][0] for s in s_loc_union])
        thl_u = np.concatenate([POL[s][1] for s in s_loc_union])
        zb_l = (max(z_glob[0], float(np.percentile(zl_u, 0.2)) - 64.0), min(z_glob[1], float(np.percentile(zl_u, 99.8)) + 64.0))
        tb_l = (max(th_glob[0], float(np.percentile(thl_u, 0.2)) - th_margin_per_pass_deg), min(th_glob[1], float(np.percentile(thl_u, 99.8)) + th_margin_per_pass_deg))
        sf_loc = fit_robust_cyl_surface(s_loc_union, POL, z_bounds=zb_l, th_bounds=tb_l, dth_deg=0.25, dz_knot=dz_knot_fixed, dth_knot=dth_knot_fixed, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
        sib_kept = []
        for s in sib_ok:
            dn_s = sf_loc.normal_residuals(*POL[s])
            if abs(float(np.median(dn_s))) <= prune_med_thr and float(np.percentile(np.abs(dn_s), 90)) <= 5.5:
                sib_kept.append(s)
        if len(sib_kept) < 10:
            return False
        _, p95_loc, _ = check_local_pca_span(np.concatenate([SH[s] for s in host_loc + sib_kept]), cell_sz=48)
        if p95_loc > 7.0:
            sib_kept = [s for s in sib_kept if abs(float(np.median(sf_loc.normal_residuals(*POL[s])))) <= 2.5 and float(np.percentile(np.abs(sf_loc.normal_residuals(*POL[s])), 90)) <= 4.5]
            if len(sib_kept) < 10:
                return False
            _, p95_loc, _ = check_local_pca_span(np.concatenate([SH[s] for s in host_loc + sib_kept]), cell_sz=48)
            if p95_loc > 7.0:
                return False
        kept_all = list(prev['sids']) + sib_kept
        _, p95_full, _ = check_local_pca_span(np.concatenate([SH[s] for s in kept_all]), cell_sz=48)
        if p95_full > 7.0:
            return False
        n_before = len(prev['sids'])
        claimed_tmp = set(claimed) | set(kept_all)
        kept_rec, rec_extra, n_blk_rec = _recruit_one_pass_3d_vec(kept_all, sf_loc, zb_l, tb_l, SH, POL, sh_meta, sh_xyz_med, CL_par, claimed_tmp, recruit_med_thr, recruit_p90_thr, max_recruit_gap_vox, tr_other_3d=tr_other_3d, min_3d_clear_vox=min_3d_clear_vox)
        bkey = 'p1_abs' if phase_tag.startswith('p1') else 'p2_abs'
        total_blocked_3d[bkey] += n_blk_sib + n_blk_rec
        _, p95_rec, _ = check_local_pca_span(np.concatenate([SH[s] for s in kept_rec]), cell_sz=48)
        if p95_rec > 7.0:
            kept_rec = kept_all
            rec_extra = []
        claimed.update(kept_rec)
        sib_owner[sib_gid] = prev['seed_gid']
        p95_sp = _refit_host_global(prev, kept_rec)
        prev.setdefault('absorbed_siblings', []).append(int(sib_gid))
        rec = {'phase': phase_tag, 'host_seed_gid': prev['seed_gid'], 'sib_gid': int(sib_gid), 'z_band_loc': [round(z_lo, 1), round(z_hi, 1)], 'n_host_before': n_before, 'n_host_loc': len(host_loc), 'n_sib_avail': len(avail_sib), 'n_sib_inlier_pre': len(sib_in), 'n_sib_absorbed': len(sib_kept), 'n_cl_skipped': n_cl, 'n_blocked_3d_sib': int(n_blk_sib), 'n_blocked_3d_rec': int(n_blk_rec), 'n_recruited_extra': len(rec_extra), 'n_host_after': len(kept_rec), 'p05_3d_vox': round(p05_min, 2), 'med_dn3d_vox': round(med_dn3d, 2), 'span48_p95_loc': round(p95_loc, 2), 'span48_p95_after': round(p95_sp, 2), 'th_span_after': prev['th_span_deg']}
        absorption_log.append(rec)
        _log(f"  ABSORB_V3[{phase_tag}] g{sib_gid:5d} ({len(sib_kept):3d}/{len(avail_sib)}f, cl={n_cl}, blk3d={n_blk_sib}+{n_blk_rec}) -> host g{prev['seed_gid']:5d} ({n_before}f -> {len(kept_rec)}f, +rec={len(rec_extra)}) | p05={p05_min:.2f} | dn3d={med_dn3d:+.2f} | p95_loc={p95_loc:.2f} full={p95_sp:.2f}")
        return True
    for gid, seed_mem, _ in seed_groups:
        avail_seed = [s for s in seed_mem if s not in claimed]
        if len(avail_seed) < min_sib_sheets:
            continue
        pts_sd = np.concatenate([SH[s][::4] for s in avail_seed])
        z_sd = np.concatenate([POL[s][0][::4] for s in avail_seed])
        th_sd = np.concatenate([POL[s][1][::4] for s in avail_seed])
        R_sd = np.concatenate([POL[s][2][::4] for s in avail_seed])
        best_prev = None
        best_dn = 1000000000.0
        for prev in reconstructed:
            if gid in sib_owner and sib_owner[gid] != prev['seed_gid']:
                continue
            ps = prev['surf']
            in_box = (z_sd >= ps.z0) & (z_sd <= ps.z1) & (th_sd >= ps.th0) & (th_sd <= ps.th1)
            if int(in_box.sum()) >= 80:
                ds_prev = prev['sup_tree_3d'].query(pts_sd[in_box], distance_upper_bound=real_sup_3d_vox + 1e-06)[0]
                in_real = ds_prev <= real_sup_3d_vox
                if int(in_real.sum()) >= 80:
                    dn_prev = float(np.median(np.abs(ps.normal_residuals(z_sd[in_box][in_real], th_sd[in_box][in_real], R_sd[in_box][in_real]))))
                    if dn_prev < best_dn:
                        best_dn = dn_prev
                        best_prev = prev
        if best_prev is not None and best_dn < min_spire_sep_vox:
            try_absorb_into_local_z(best_prev, gid, avail_seed, phase_tag='p1')
            continue
        if len(seed_mem) < min_seed_sheets or len(avail_seed) < max(15, int(0.4 * len(seed_mem))):
            continue
        cur_sids = list(avail_seed)
        tr_other_disc = _get_other_3d_tree(gid)
        history = []
        surf = None
        for it_idx, (dz_k, dth_k, lz, lt, lm) in enumerate(schedule):
            z_cur = np.concatenate([POL[s][0] for s in cur_sids])
            th_cur = np.concatenate([POL[s][1] for s in cur_sids])
            zb = (max(z_glob[0], float(np.percentile(z_cur, 0.2)) - 64.0), min(z_glob[1], float(np.percentile(z_cur, 99.8)) + 64.0))
            tb = (max(th_glob[0], float(np.percentile(th_cur, 0.2)) - th_margin_per_pass_deg), min(th_glob[1], float(np.percentile(th_cur, 99.8)) + th_margin_per_pass_deg))
            surf = fit_robust_cyl_surface(cur_sids, POL, z_bounds=zb, th_bounds=tb, dth_deg=0.25, dz_knot=dz_k, dth_knot=dth_k, lam_z=lz, lam_th=lt, lam_mix=lm)
            kept, pruned = ([], [])
            for s in cur_sids:
                if abs(float(np.median(surf.normal_residuals(*POL[s])))) <= prune_med_thr:
                    kept.append(s)
                else:
                    pruned.append(s)
            if len(kept) < 10:
                kept, pruned = (cur_sids, [])
            kept, recruited, n_blk = _recruit_one_pass_3d_vec(kept, surf, zb, tb, SH, POL, sh_meta, sh_xyz_med, CL_par, claimed, recruit_med_thr, recruit_p90_thr, max_recruit_gap_vox, tr_other_3d=tr_other_disc, min_3d_clear_vox=min_3d_clear_vox)
            total_blocked_3d['p1_disc'] += n_blk
            cur_sids = kept
            history.append({'iter': it_idx, 'pruned': len(pruned), 'recruited': len(recruited), 'blocked_3d': n_blk, 'total_sheets': len(cur_sids)})
        z_cur = np.concatenate([POL[s][0] for s in cur_sids])
        th_cur = np.concatenate([POL[s][1] for s in cur_sids])
        zb = (float(np.percentile(z_cur, 0.2)), float(np.percentile(z_cur, 99.8)))
        tb = (float(np.percentile(th_cur, 0.2)), float(np.percentile(th_cur, 99.8)))
        surf = fit_robust_cyl_surface(cur_sids, POL, z_bounds=zb, th_bounds=tb, dth_deg=0.25, dz_knot=dz_knot_fixed, dth_knot=dth_knot_fixed, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
        dup_prev = None
        pts_c4 = np.concatenate([SH[s][::4] for s in cur_sids])
        zc4 = np.concatenate([POL[s][0][::4] for s in cur_sids])
        tc4 = np.concatenate([POL[s][1][::4] for s in cur_sids])
        rc4 = np.concatenate([POL[s][2][::4] for s in cur_sids])
        for prev in reconstructed:
            ps = prev['surf']
            in_box = (zc4 >= ps.z0) & (zc4 <= ps.z1) & (tc4 >= ps.th0) & (tc4 <= ps.th1)
            if int(in_box.sum()) >= 50:
                in_real = prev['sup_tree_3d'].query(pts_c4[in_box])[0] <= real_sup_3d_vox
                if int(in_real.sum()) >= 50:
                    if float(np.median(np.abs(ps.normal_residuals(zc4[in_box][in_real], tc4[in_box][in_real], rc4[in_box][in_real])))) < min_spire_sep_vox:
                        dup_prev = prev
                        break
        if dup_prev is not None:
            try_absorb_into_local_z(dup_prev, gid, cur_sids, phase_tag='p1_dup')
            continue
        claimed |= set(cur_sids)
        verts_f = np.concatenate([SH[s] for s in cur_sids])
        max_sp, p95_sp, med_sp = check_local_pca_span(verts_f, cell_sz=48)
        R_at_ref, _ = surf.eval_R_and_cosa(np.array([8160.0]), np.array([th_ref_deg]))
        reconstructed.append({'seed_gid': int(gid), 'seed_core_sids': set((int(s) for s in seed_mem)), 'n_sheets_seed': len(seed_mem), 'n_sheets_final': len(cur_sids), 'n_verts_final': int(len(verts_f)), 'sids': [int(s) for s in cur_sids], 'surf': surf, 'sup_tree_3d': _support_tree_3d(cur_sids, SH, stride=8), 'R_at_z8160_ref': round(float(R_at_ref[0]), 1), 'th_span_deg': [round(float(tb[0]), 1), round(float(tb[1]), 1)], 'z_span': [round(float(zb[0]), 1), round(float(zb[1]), 1)], 'span48_med_vox': round(med_sp, 2), 'span48_p95_vox': round(p95_sp, 2), 'span48_max_vox': round(max_sp, 2), 'absorbed_siblings': [], 'history': history})
        tree_ver[0] += 1
        other_tree_cache.clear()
        gc.collect()
    p2_pref_thr = float(phase2_sup_3d_vox) + 230.0
    for p_idx in range(1, n_post_absorb_passes + 1):
        n_abs_pass = 0
        for gid, seed_mem, _ in seed_groups:
            avail = [s for s in seed_mem if s not in claimed]
            if len(avail) < min_sib_sheets:
                continue
            host_scores = []
            for prev in reconstructed:
                if gid == prev['seed_gid']:
                    continue
                if gid in sib_owner and sib_owner[gid] != prev['seed_gid']:
                    continue
                ps = prev['surf']
                tr3 = prev['sup_tree_3d']
                n_cop = 0
                for s in avail:
                    zm, thm = (sh_meta[s][0], sh_meta[s][1])
                    if ps.z0 - 128.0 <= zm <= ps.z1 + 128.0 and ps.th0 <= thm <= ps.th1:
                        if float(tr3.query(sh_xyz_med[s])[0]) <= p2_pref_thr:
                            if float(np.median(tr3.query(SH[s][::8])[0])) <= phase2_sup_3d_vox:
                                z_f, th_f, R_f = POL[s]
                                if abs(float(np.median(ps.normal_residuals(z_f, th_f, R_f)))) <= 4.8:
                                    n_cop += 1
                if n_cop >= 12:
                    host_scores.append((n_cop, prev))
            host_scores.sort(key=lambda x: -x[0])
            for _, prev in host_scores:
                avail_now = [s for s in seed_mem if s not in claimed]
                if len(avail_now) < min_sib_sheets:
                    break
                if try_absorb_into_local_z(prev, gid, avail_now, phase_tag=f'p2_{p_idx}'):
                    n_abs_pass += 1
                    break
        _log(f'Locked post-absorption v3 pass {p_idx}/{n_post_absorb_passes} : {n_abs_pass} absorptions')
        if n_abs_pass == 0:
            break
    n_final_rec = 0
    for prev in reconstructed:
        ps = prev['surf']
        zb = (max(z_glob[0], ps.z0 - 64.0), min(z_glob[1], ps.z1 + 64.0))
        tb = (max(th_glob[0], ps.th0 - th_margin_per_pass_deg), min(th_glob[1], ps.th1 + th_margin_per_pass_deg))
        tr_other_3d = _get_other_3d_tree(prev['seed_gid'])
        kept_rec, rec_extra, n_blk = _recruit_one_pass_3d_vec(prev['sids'], ps, zb, tb, SH, POL, sh_meta, sh_xyz_med, CL_par, claimed, recruit_med_thr, recruit_p90_thr, max_recruit_gap_vox, tr_other_3d=tr_other_3d, min_3d_clear_vox=min_3d_clear_vox)
        del tr_other_3d
        other_tree_cache.clear()
        gc.collect()
        total_blocked_3d['p3_rec'] += n_blk
        if rec_extra:
            _, p95_new, _ = check_local_pca_span(np.concatenate([SH[s] for s in kept_rec]), cell_sz=48)
            if p95_new <= max(7.0, prev['span48_p95_vox'] + 0.2):
                claimed.update(rec_extra)
                _refit_host_global(prev, kept_rec)
                n_final_rec += len(rec_extra)
    other_tree_cache.clear()
    gc.collect()
    decontam_log = decontaminate_cross_spire_3d(reconstructed, SH, POL, claimed, _refit_host_global, min_major_sheets=min_major_sheets_decontam, d3_close_vox=3.8, d3_hard_nonseed_vox=2.5, res_margin_vox=0.5, dz_knot=dz_knot_fixed, dth_knot=dth_knot_fixed)
    for prev in reconstructed:
        prev.pop('sup_tree_3d', None)
        prev.pop('seed_core_sids', None)
    del POL, sh_xyz_med
    gc.collect()
    reconstructed.sort(key=lambda sp: sp['R_at_z8160_ref'])
    _log(f'prune_and_recruit_local_z_locked_v3 : {len(reconstructed)} wraps, {len(absorption_log)} absorptions, +{n_final_rec} final recruits, blocked_3d={total_blocked_3d}, decontam={len(decontam_log)} sheets')
    return (reconstructed, th_med_global, {'absorptions': absorption_log, 'blocked_3d_counts': total_blocked_3d, 'n_final_recruited': int(n_final_rec), 'decontamination_3d': decontam_log, 'params': {'dth_knot_fixed': dth_knot_fixed, 'dz_knot_fixed': dz_knot_fixed, 'real_sup_3d_vox': real_sup_3d_vox, 'phase2_sup_3d_vox': phase2_sup_3d_vox, 'max_recruit_gap_vox': max_recruit_gap_vox}})



def _weighted_median(vals: np.ndarray, weights: np.ndarray) -> float:
    if len(vals) == 1:
        return float(vals[0])
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cw = np.cumsum(w_s)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v_s[min(idx, len(v_s) - 1)])



def _weighted_pca_tangent(pts: np.ndarray, weights: np.ndarray, t_hint: np.ndarray) -> np.ndarray:
    w = weights / max(float(weights.sum()), 1e-12)
    ctr = (pts * w[:, None]).sum(axis=0)
    d = pts - ctr
    cov = d.T * w @ d
    _, ev = np.linalg.eigh(cov)
    t = ev[:, 1]
    nrm = float(np.hypot(t[0], t[1]))
    if nrm < 1e-09:
        return t_hint.copy()
    t = t / nrm
    if float(np.dot(t, t_hint)) < 0.0:
        t = -t
    return t



def _march_one_side(pts_c: np.ndarray, w_c: np.ndarray, tr_c: cKDTree, p0: np.ndarray, t0: np.ndarray, *, ds_walk: float=16.0, max_steps: int=360, max_turn_deg: float=28.0, visit_radius: float=44.0) -> list:
    cos_max_turn = float(np.cos(np.radians(max_turn_deg)))
    sin_max_turn = float(np.sin(np.radians(max_turn_deg)))
    visited = np.zeros(len(pts_c), dtype=bool)
    idx_init = tr_c.query_ball_point(p0, r=visit_radius)
    if idx_init:
        idx_ia = np.asarray(idx_init, dtype=np.int64)
        u_ia = (pts_c[idx_ia] - p0) @ t0
        visited[idx_ia[u_ia <= 0.25 * ds_walk]] = True
    chain = [p0.copy()]
    p_cur = p0.copy()
    t_cur = t0.copy()
    for _ in range(max_steps):
        n_cur = np.array([t_cur[1], -t_cur[0]], dtype=np.float64)
        idx = tr_c.query_ball_point(p_cur + 0.85 * ds_walk * t_cur, r=42.0)
        sel = []
        if idx:
            idx_a = np.asarray(idx, dtype=np.int64)
            idx_a = idx_a[~visited[idx_a]]
            if len(idx_a) >= 2:
                d = pts_c[idx_a] - p_cur
                u = d @ t_cur
                v = d @ n_cur
                m = (u >= 0.3 * ds_walk) & (u <= 1.85 * ds_walk) & (np.abs(v) <= 20.0)
                if int(m.sum()) >= 2:
                    sel = idx_a[m]
                    u_sel, v_sel, w_sel = (u[m], v[m], w_c[sel])
        if len(sel) < 2:
            idx2 = tr_c.query_ball_point(p_cur + 2.4 * ds_walk * t_cur, r=84.0)
            if idx2:
                idx_a = np.asarray(idx2, dtype=np.int64)
                idx_a = idx_a[~visited[idx_a]]
                if len(idx_a) >= 2:
                    d = pts_c[idx_a] - p_cur
                    u = d @ t_cur
                    v = d @ n_cur
                    m = (u >= 0.3 * ds_walk) & (u <= 4.5 * ds_walk) & (np.abs(v) <= 18.0)
                    if int(m.sum()) >= 2:
                        u_min = float(u[m].min())
                        m2 = m & (u <= u_min + 1.5 * ds_walk)
                        if int(m2.sum()) >= 2:
                            sel = idx_a[m2]
                            u_sel, v_sel, w_sel = (u[m2], v[m2], w_c[sel])
        if len(sel) < 2:
            break
        u_next = float(np.average(u_sel, weights=w_sel))
        v_next = _weighted_median(v_sel, w_sel)
        p_next = p_cur + u_next * t_cur + v_next * n_cur
        step_v = p_next - p_cur
        step_len = float(np.hypot(step_v[0], step_v[1]))
        if step_len < 3.0:
            break
        if len(chain) >= 5:
            prev_arr = np.asarray(chain[:-3], dtype=np.float64)
            d_prev = np.hypot(prev_arr[:, 0] - p_next[0], prev_arr[:, 1] - p_next[1])
            if float(d_prev.min()) < 50.0:
                break
        t_step = step_v / step_len
        for p_mk in (p_cur, 0.5 * (p_cur + p_next)):
            idx_v = tr_c.query_ball_point(p_mk, r=visit_radius)
            if idx_v:
                idx_va = np.asarray(idx_v, dtype=np.int64)
                u_va = (pts_c[idx_va] - p_next) @ t_step
                visited[idx_va[u_va <= 0.25 * ds_walk]] = True
        idx_loc = tr_c.query_ball_point(p_next, r=36.0)
        if len(idx_loc) >= 4:
            t_pca = _weighted_pca_tangent(pts_c[idx_loc], w_c[idx_loc], t_cur)
            t_new = 0.65 * t_step + 0.35 * t_pca
        else:
            t_new = t_step
        nrm = float(np.hypot(t_new[0], t_new[1]))
        if nrm < 1e-09:
            break
        t_new = t_new / nrm
        dot_t = float(np.dot(t_cur, t_new))
        if dot_t < cos_max_turn:
            crs = float(t_cur[0] * t_new[1] - t_cur[1] * t_new[0])
            sgn = 1.0 if crs >= 0.0 else -1.0
            t_new = cos_max_turn * t_cur + sgn * sin_max_turn * np.array([-t_cur[1], t_cur[0]], dtype=np.float64)
            t_new = t_new / max(float(np.hypot(t_new[0], t_new[1])), 1e-09)
        chain.append(p_next)
        p_cur = p_next
        t_cur = t_new
    return chain



def _trace_slice_centerline(xy: np.ndarray, fx_z: float, fy_z: float, th_ref_rad: float, *, cell_sz: float=4.0, ds_walk: float=16.0, ds_rib: float=8.0):
    if len(xy) < 120:
        return None
    qx = np.floor(xy[:, 0] / cell_sz).astype(np.int64)
    qy = np.floor(xy[:, 1] / cell_sz).astype(np.int64)
    keys = qx << 32 | qy & 4294967295
    uniq, inv, cnts = np.unique(keys, return_inverse=True, return_counts=True)
    n_u = len(uniq)
    if n_u < 12:
        return None
    sx = np.bincount(inv, weights=xy[:, 0], minlength=n_u)
    sy = np.bincount(inv, weights=xy[:, 1], minlength=n_u)
    pts_c = np.column_stack([sx / cnts, sy / cnts])
    w_c = cnts.astype(np.float64)
    tr_c = cKDTree(pts_c)
    ang = np.arctan2(pts_c[:, 1] - fy_z, pts_c[:, 0] - fx_z)
    dang = np.abs(np.angle(np.exp(1j * (ang - th_ref_rad))))
    i_anc = int(np.argmin(dang))
    idx_a = tr_c.query_ball_point(pts_c[i_anc], r=24.0)
    if len(idx_a) >= 2:
        p0 = np.average(pts_c[idx_a], axis=0, weights=w_c[idx_a])
    else:
        p0 = pts_c[i_anc].copy()
    idx_t = tr_c.query_ball_point(p0, r=48.0)
    if len(idx_t) < 4:
        _, idx_t = tr_c.query(p0, k=min(12, n_u))
    t_cw_hint = np.array([-(p0[1] - fy_z), p0[0] - fx_z], dtype=np.float64)
    t_cw_hint /= max(float(np.hypot(t_cw_hint[0], t_cw_hint[1])), 1e-09)
    t0 = _weighted_pca_tangent(pts_c[idx_t], w_c[idx_t], t_cw_hint)
    ch_right = _march_one_side(pts_c, w_c, tr_c, p0, t0, ds_walk=ds_walk)
    ch_left = _march_one_side(pts_c, w_c, tr_c, p0, -t0, ds_walk=ds_walk)
    pts_line = np.asarray(ch_left[:0:-1] + ch_right, dtype=np.float64)
    if len(pts_line) < 6:
        return None
    i_p0 = len(ch_left) - 1
    seg = np.hypot(np.diff(pts_line[:, 0]), np.diff(pts_line[:, 1]))
    s_raw = np.concatenate([[0.0], np.cumsum(seg)])
    s_raw = s_raw - s_raw[i_p0]
    s_lo = float(np.ceil(s_raw[0] / ds_rib) * ds_rib)
    s_hi = float(np.floor(s_raw[-1] / ds_rib) * ds_rib)
    if s_hi - s_lo < 6.0 * ds_rib:
        return None
    s_u = np.arange(s_lo, s_hi + 0.5 * ds_rib, ds_rib, dtype=np.float64)
    x_u = np.interp(s_u, s_raw, pts_line[:, 0])
    y_u = np.interp(s_u, s_raw, pts_line[:, 1])
    if len(s_u) >= 7:
        x_u = ndi.gaussian_filter1d(x_u, sigma=1.2, mode='nearest')
        y_u = ndi.gaussian_filter1d(y_u, sigma=1.2, mode='nearest')
    return (s_u, x_u, y_u)



def _fit_pspline_2d_weighted_sparse(z: np.ndarray, s: np.ndarray, val: np.ndarray, w_prior: np.ndarray, z_rng: tuple, s_rng: tuple, *, dz_knot: float=180.0, ds_knot: float=160.0, lam_z: float=0.002, lam_s: float=0.002, lam_mix: float=0.005, delta: float=5.0, n_iter: int=6, max_pts: int=60000):
    z0, z1 = (float(z_rng[0]), float(z_rng[1]))
    s0, s1 = (float(s_rng[0]), float(s_rng[1]))
    step = max(1, len(z) // max_pts)
    zs = np.asarray(z[::step], dtype=np.float64)
    ss = np.asarray(s[::step], dtype=np.float64)
    vs = np.asarray(val[::step], dtype=np.float64)
    wp = np.asarray(w_prior[::step], dtype=np.float64)
    n = len(zs)
    nz_int = max(2, int(round((z1 - z0) / dz_knot)))
    ns_int = max(3, int(round((s1 - s0) / ds_knot)))
    tz = np.concatenate([np.full(4, z0), np.linspace(z0, z1, nz_int + 2)[1:-1], np.full(4, z1)])
    ts = np.concatenate([np.full(4, s0), np.linspace(s0, s1, ns_int + 2)[1:-1], np.full(4, s1)])
    Bz = BSpline.design_matrix(np.clip(zs, z0, z1), tz, 3).tocsr()
    Bs = BSpline.design_matrix(np.clip(ss, s0, s1), ts, 3).tocsr()
    kz, ks = (Bz.shape[1], Bs.shape[1])
    m = kz * ks
    if Bz.nnz == 4 * n and Bs.nnz == 4 * n:
        iz = Bz.indices.reshape(n, 4)
        vz = Bz.data.reshape(n, 4)
        is_ = Bs.indices.reshape(n, 4)
        vs_ = Bs.data.reshape(n, 4)
        cols = (iz[:, :, None] * ks + is_[:, None, :]).reshape(-1)
        vals = (vz[:, :, None] * vs_[:, None, :]).reshape(-1)
        indptr = np.arange(0, (n + 1) * 16, 16, dtype=np.int32)
        A = sparse.csr_matrix((vals, cols, indptr), shape=(n, m))
    else:
        rows_l, cols_l, vals_l = ([], [], [])
        for i in range(n):
            cz_i = Bz.indices[Bz.indptr[i]:Bz.indptr[i + 1]]
            vz_i = Bz.data[Bz.indptr[i]:Bz.indptr[i + 1]]
            cs_i = Bs.indices[Bs.indptr[i]:Bs.indptr[i + 1]]
            vs_i = Bs.data[Bs.indptr[i]:Bs.indptr[i + 1]]
            cc = (cz_i[:, None] * ks + cs_i[None, :]).ravel()
            vv = (vz_i[:, None] * vs_i[None, :]).ravel()
            rows_l.append(np.full(len(cc), i, dtype=np.int32))
            cols_l.append(cc)
            vals_l.append(vv)
        A = sparse.csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, m))
    At = A.T.tocsr()
    Dz2 = sparse.csr_matrix(_diff_mat(kz, 2))
    Ds2 = sparse.csr_matrix(_diff_mat(ks, 2))
    Dz1 = sparse.csr_matrix(_diff_mat(kz, 1))
    Ds1 = sparse.csr_matrix(_diff_mat(ks, 1))
    Pz = sparse.kron(Dz2.T @ Dz2, sparse.eye(ks, format='csr'), format='csr')
    Ps = sparse.kron(sparse.eye(kz, format='csr'), Ds2.T @ Ds2, format='csr')
    Pmix = sparse.kron(Dz1.T @ Dz1, Ds1.T @ Ds1, format='csr')
    sc = max(float(wp.sum()) / float(m), 1.0)
    P = (sc * (lam_z * Pz + lam_s * Ps + lam_mix * Pmix) + 1e-06 * sparse.eye(m, format='csr')).tocsc()
    w = wp.copy()
    c = np.zeros(m, dtype=np.float64)
    for it_i in range(n_iter):
        H = (At @ sparse.diags(w, format='csr') @ A).tocsc() + P
        rhs = At @ (w * vs)
        c = spsolve(H, rhs)
        res = np.abs(vs - A @ c)
        w_hub = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-06))
        w = wp * w_hub
    return (c.reshape(kz, ks), tz, ts)



class IntrinsicGuideRibbon:

    def __init__(self, z0: float, z1: float, s0: float, s1: float, dz_c: float, ds_c: float, X0_c: np.ndarray, Y0_c: np.ndarray, Tx_c: np.ndarray, Ty_c: np.ndarray, Nx_c: np.ndarray, Ny_c: np.ndarray):
        self.z0 = float(z0)
        self.z1 = float(z1)
        self.s0 = float(s0)
        self.s1 = float(s1)
        self.dz_c = float(dz_c)
        self.ds_c = float(ds_c)
        self.X0_c = np.ascontiguousarray(X0_c, dtype=np.float64)
        self.Y0_c = np.ascontiguousarray(Y0_c, dtype=np.float64)
        self.Tx_c = np.ascontiguousarray(Tx_c, dtype=np.float64)
        self.Ty_c = np.ascontiguousarray(Ty_c, dtype=np.float64)
        self.Nx_c = np.ascontiguousarray(Nx_c, dtype=np.float64)
        self.Ny_c = np.ascontiguousarray(Ny_c, dtype=np.float64)
        self.nz_c, self.ns_c = self.X0_c.shape
        self.s_vec_c = self.s0 + np.arange(self.ns_c, dtype=np.float64) * self.ds_c
        self.z_vec_c = self.z0 + np.arange(self.nz_c, dtype=np.float64) * self.dz_c

    def eval_pointwise(self, z: np.ndarray, s: np.ndarray, order: int=1):
        fz = np.clip((z - self.z0) / self.dz_c, 0.0, self.nz_c - 1.0)
        fs = np.clip((s - self.s0) / self.ds_c, 0.0, self.ns_c - 1.0)
        coords = [fz, fs]
        x0 = ndi.map_coordinates(self.X0_c, coords, order=order, mode='nearest')
        y0 = ndi.map_coordinates(self.Y0_c, coords, order=order, mode='nearest')
        nx = ndi.map_coordinates(self.Nx_c, coords, order=1, mode='nearest')
        ny = ndi.map_coordinates(self.Ny_c, coords, order=1, mode='nearest')
        nn = np.maximum(np.hypot(nx, ny), 1e-09)
        return (x0, y0, nx / nn, ny / nn)

    def project_vertices(self, v64: np.ndarray):
        n = len(v64)
        x, y, z = (v64[:, 0], v64[:, 1], v64[:, 2])
        iz_bin = np.clip(np.rint((z - self.z0) / self.dz_c).astype(np.int32), 0, self.nz_c - 1)
        order = np.argsort(iz_bin)
        iz_sorted = iz_bin[order]
        splits = np.flatnonzero(np.diff(iz_sorted)) + 1
        starts = np.concatenate([[0], splits])
        ends = np.concatenate([splits, [n]])
        s_proj = np.empty(n, dtype=np.float64)
        for st, en in zip(starts, ends):
            iz_k = int(iz_sorted[st])
            idx = order[st:en]
            curve = np.column_stack([self.X0_c[iz_k], self.Y0_c[iz_k]])
            tr = cKDTree(curve)
            _, j_near = tr.query(v64[idx, :2])
            s_init = self.s_vec_c[j_near]
            fz = np.clip((z[idx] - self.z0) / self.dz_c, 0.0, self.nz_c - 1.0)
            fs = j_near.astype(np.float64)
            cx = ndi.map_coordinates(self.X0_c, [fz, fs], order=1, mode='nearest')
            cy = ndi.map_coordinates(self.Y0_c, [fz, fs], order=1, mode='nearest')
            tx = ndi.map_coordinates(self.Tx_c, [fz, fs], order=1, mode='nearest')
            ty = ndi.map_coordinates(self.Ty_c, [fz, fs], order=1, mode='nearest')
            tn = np.maximum(np.hypot(tx, ty), 1e-09)
            ds_sub = np.clip(((x[idx] - cx) * tx + (y[idx] - cy) * ty) / tn, -2.5 * self.ds_c, 2.5 * self.ds_c)
            s_proj[idx] = np.clip(s_init + ds_sub, self.s0, self.s1)
        fz_all = np.clip((z - self.z0) / self.dz_c, 0.0, self.nz_c - 1.0)
        fs_all = np.clip((s_proj - self.s0) / self.ds_c, 0.0, self.ns_c - 1.0)
        cx = ndi.map_coordinates(self.X0_c, [fz_all, fs_all], order=1, mode='nearest')
        cy = ndi.map_coordinates(self.Y0_c, [fz_all, fs_all], order=1, mode='nearest')
        tx = ndi.map_coordinates(self.Tx_c, [fz_all, fs_all], order=1, mode='nearest')
        ty = ndi.map_coordinates(self.Ty_c, [fz_all, fs_all], order=1, mode='nearest')
        tn = np.maximum(np.hypot(tx, ty), 1e-09)
        ds2 = np.clip(((x - cx) * tx + (y - cy) * ty) / tn, -self.ds_c, self.ds_c)
        s_proj = np.clip(s_proj + ds2, self.s0, self.s1)
        x0, y0, nx, ny = self.eval_pointwise(z, s_proj, order=1)
        dn = (x - x0) * nx + (y - y0) * ny
        return (s_proj, dn, x0, y0, nx, ny)

    def outward_normal_at_xyz(self, pts: np.ndarray) -> np.ndarray:
        _, _, _, _, nx, ny = self.project_vertices(np.asarray(pts, dtype=np.float64))
        return np.column_stack([nx, ny])



def build_intrinsic_guide_ribbon(verts: np.ndarray, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, dz_slice: float=96.0, slab_half_z: float=24.0, ds_walk: float=16.0, ds_rib: float=8.0, dz_c: float=4.0, ds_c: float=4.0, dz_knot_rib: float=180.0, ds_knot_rib: float=160.0) -> IntrinsicGuideRibbon:
    v64 = np.asarray(verts, dtype=np.float64)
    x, y, z = (v64[:, 0], v64[:, 1], v64[:, 2])
    z0 = float(np.floor(np.percentile(z, 0.2)))
    z1 = float(np.ceil(np.percentile(z, 99.8)))
    xf_sub = np.interp(z[::16], uz_f, fx_f)
    yf_sub = np.interp(z[::16], uz_f, fy_f)
    ang_sub = np.arctan2(y[::16] - yf_sub, x[::16] - xf_sub)
    th_ref_rad = float(np.arctan2(np.median(np.sin(ang_sub)), np.median(np.cos(ang_sub))))
    n_sl = max(4, int(round((z1 - z0) / dz_slice)) + 1)
    z_stations = np.linspace(z0, z1, n_sl)
    slices = []
    for zc in z_stations:
        zlo_s = max(z0 - 32.0, zc - slab_half_z)
        zhi_s = min(z1 + 32.0, zc + slab_half_z)
        if zc - z0 < 0.5 * slab_half_z:
            zhi_s = max(zhi_s, z0 + 1.4 * slab_half_z)
        if z1 - zc < 0.5 * slab_half_z:
            zlo_s = min(zlo_s, z1 - 1.4 * slab_half_z)
        m = (z >= zlo_s) & (z <= zhi_s)
        if int(m.sum()) < 120:
            continue
        fx_z = float(np.interp(zc, uz_f, fx_f))
        fy_z = float(np.interp(zc, uz_f, fy_f))
        res = _trace_slice_centerline(v64[m, :2], fx_z, fy_z, th_ref_rad, ds_walk=ds_walk, ds_rib=ds_rib)
        if res is not None:
            s_u, x_u, y_u = res
            slices.append({'z': float(zc), 's': s_u, 'x': x_u, 'y': y_u})
    if len(slices) < 2:
        raise RuntimeError(f'build_intrinsic_guide_ribbon: too few traced slices ({len(slices)})')
    k_mid = len(slices) // 2
    c0_i, c1_i = (len(slices) // 3, max(len(slices) // 3 + 1, 2 * len(slices) // 3))
    k_mid = max(range(c0_i, c1_i), key=lambda k: len(slices[k]['s']))

    def align_pair(sl_cur, sl_ref):
        s_a = max(float(sl_cur['s'][0]), float(sl_ref['s'][0]))
        s_b = min(float(sl_cur['s'][-1]), float(sl_ref['s'][-1]))
        if s_b - s_a < 160.0:
            return
        s_ov = np.arange(s_a, s_b + 0.5 * ds_rib, ds_rib)
        xc = np.interp(s_ov, sl_cur['s'], sl_cur['x'])
        yc = np.interp(s_ov, sl_cur['s'], sl_cur['y'])
        xr = np.interp(s_ov, sl_ref['s'], sl_ref['x'])
        yr = np.interp(s_ov, sl_ref['s'], sl_ref['y'])
        tx = np.gradient(xr, ds_rib)
        ty = np.gradient(yr, ds_rib)
        tn = np.maximum(np.hypot(tx, ty), 1e-09)
        tx /= tn
        ty /= tn
        shift = float(np.median((xc - xr) * tx + (yc - yr) * ty))
        shift = float(np.clip(shift, -120.0, 120.0))
        sl_cur['s'] = sl_cur['s'] + shift
    for k in range(k_mid + 1, len(slices)):
        align_pair(slices[k], slices[k - 1])
    for k in range(k_mid - 1, -1, -1):
        align_pair(slices[k], slices[k + 1])
    s_all_min = min((float(sl['s'][0]) for sl in slices))
    s_all_max = max((float(sl['s'][-1]) for sl in slices))
    s0 = float(np.floor((s_all_min - 32.0) / ds_rib) * ds_rib)
    s1 = float(np.ceil((s_all_max + 32.0) / ds_rib) * ds_rib)
    s_full = np.arange(s0, s1 + 0.5 * ds_rib, ds_rib, dtype=np.float64)
    n_k = len(slices)
    n_s = len(s_full)
    X_tab = np.full((n_k, n_s), np.nan, dtype=np.float64)
    Y_tab = np.full((n_k, n_s), np.nan, dtype=np.float64)
    W_tab = np.zeros((n_k, n_s), dtype=np.float64)
    for k, sl in enumerate(slices):
        m_in = (s_full >= sl['s'][0] - 1e-06) & (s_full <= sl['s'][-1] + 1e-06)
        X_tab[k, m_in] = np.interp(s_full[m_in], sl['s'], sl['x'])
        Y_tab[k, m_in] = np.interp(s_full[m_in], sl['s'], sl['y'])
        W_tab[k, m_in] = 1.0
    obs_mask = W_tab > 0.5
    for k in range(n_k):
        obs_j = np.flatnonzero(obs_mask[k])
        if len(obs_j) == 0:
            continue
        j_lo, j_hi = (int(obs_j[0]), int(obs_j[-1]))
        for j in range(j_lo - 1, -1, -1):
            cand_k = np.flatnonzero(obs_mask[:, j])
            if len(cand_k) > 0:
                kn = int(cand_k[np.argmin(np.abs(cand_k - k))])
                if obs_mask[kn, j_lo]:
                    dx_r = X_tab[k, j_lo] - X_tab[kn, j_lo]
                    dy_r = Y_tab[k, j_lo] - Y_tab[kn, j_lo]
                else:
                    dx_r = dy_r = 0.0
                X_tab[k, j] = X_tab[kn, j] + dx_r
                Y_tab[k, j] = Y_tab[kn, j] + dy_r
                W_tab[k, j] = 0.12
            elif j + 2 < n_s and np.isfinite(X_tab[k, j + 1]) and np.isfinite(X_tab[k, j + 2]):
                X_tab[k, j] = 2.0 * X_tab[k, j + 1] - X_tab[k, j + 2]
                Y_tab[k, j] = 2.0 * Y_tab[k, j + 1] - Y_tab[k, j + 2]
                W_tab[k, j] = 0.08
        for j in range(j_hi + 1, n_s):
            cand_k = np.flatnonzero(obs_mask[:, j])
            if len(cand_k) > 0:
                kn = int(cand_k[np.argmin(np.abs(cand_k - k))])
                if obs_mask[kn, j_hi]:
                    dx_r = X_tab[k, j_hi] - X_tab[kn, j_hi]
                    dy_r = Y_tab[k, j_hi] - Y_tab[kn, j_hi]
                else:
                    dx_r = dy_r = 0.0
                X_tab[k, j] = X_tab[kn, j] + dx_r
                Y_tab[k, j] = Y_tab[kn, j] + dy_r
                W_tab[k, j] = 0.12
            elif j - 2 >= 0 and np.isfinite(X_tab[k, j - 1]) and np.isfinite(X_tab[k, j - 2]):
                X_tab[k, j] = 2.0 * X_tab[k, j - 1] - X_tab[k, j - 2]
                Y_tab[k, j] = 2.0 * Y_tab[k, j - 1] - Y_tab[k, j - 2]
                W_tab[k, j] = 0.08
    z_grid_k = np.array([sl['z'] for sl in slices], dtype=np.float64)
    ZZ, SS = np.meshgrid(z_grid_k, s_full, indexing='ij')
    ok = np.isfinite(X_tab) & np.isfinite(Y_tab) & (W_tab > 0.0)
    z_fit, s_fit, x_fit, y_fit, w_fit = (ZZ[ok], SS[ok], X_tab[ok], Y_tab[ok], W_tab[ok])
    Cx, tz_r, ts_r = _fit_pspline_2d_weighted_sparse(z_fit, s_fit, x_fit, w_fit, (z0, z1), (s0, s1), dz_knot=dz_knot_rib, ds_knot=ds_knot_rib, lam_z=0.002, lam_s=0.002, lam_mix=0.005, delta=6.0, n_iter=5)
    Cy, _, _ = _fit_pspline_2d_weighted_sparse(z_fit, s_fit, y_fit, w_fit, (z0, z1), (s0, s1), dz_knot=dz_knot_rib, ds_knot=ds_knot_rib, lam_z=0.002, lam_s=0.002, lam_mix=0.005, delta=6.0, n_iter=5)
    nz_c = int(np.ceil((z1 - z0) / dz_c)) + 1
    ns_c = int(np.ceil((s1 - s0) / ds_c)) + 1
    z_vec_c = z0 + np.arange(nz_c, dtype=np.float64) * dz_c
    s_vec_c = s0 + np.arange(ns_c, dtype=np.float64) * ds_c
    Bz_c = BSpline.design_matrix(np.clip(z_vec_c, z0, z1), tz_r, 3)
    Bs_c = BSpline.design_matrix(np.clip(s_vec_c, s0, s1), ts_r, 3)
    X0_c = (Bs_c @ (Bz_c @ Cx).T).T
    Y0_c = (Bs_c @ (Bz_c @ Cy).T).T
    dx_ds = np.gradient(X0_c, ds_c, axis=1)
    dy_ds = np.gradient(Y0_c, ds_c, axis=1)
    tn = np.maximum(np.hypot(dx_ds, dy_ds), 1e-09)
    Tx_c = dx_ds / tn
    Ty_c = dy_ds / tn
    Nx_c = Ty_c.copy()
    Ny_c = -Tx_c.copy()
    iz_m, is_m = (nz_c // 2, int(np.argmin(np.abs(s_vec_c))))
    fx_m = float(np.interp(z_vec_c[iz_m], uz_f, fx_f))
    fy_m = float(np.interp(z_vec_c[iz_m], uz_f, fy_f))
    if Nx_c[iz_m, is_m] * (X0_c[iz_m, is_m] - fx_m) + Ny_c[iz_m, is_m] * (Y0_c[iz_m, is_m] - fy_m) < 0.0:
        Nx_c = -Nx_c
        Ny_c = -Ny_c
    return IntrinsicGuideRibbon(z0, z1, s0, s1, dz_c, ds_c, X0_c, Y0_c, Tx_c, Ty_c, Nx_c, Ny_c)



def parameterize_spire_intrinsic_zs(name: str, seed_gid: int, verts: np.ndarray, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, out_dir: str, *, dz_knot: float=110.0, ds_knot: float=85.0, sig_z1: float=8.0, sig_s1: float=18.0, outlier_thr: float=3.0, sig_z2: float=8.0, sig_s2: float=15.0, max_hole_vox: float=35.0, border_pad_valid: float=4.0, border_pad_strict: float=3.0, max_proj_dn_vox: float=45.0):
    t0 = time.time()
    v64 = np.asarray(verts, dtype=np.float64)
    z = v64[:, 2]
    ribbon = build_intrinsic_guide_ribbon(v64, uz_f, fx_f, fy_f)
    s_proj, dn_v, _, _, _, _ = ribbon.project_vertices(v64)
    ok_proj = np.abs(dn_v) <= max_proj_dn_vox
    z0 = int(np.floor(np.percentile(z[ok_proj], 0.2)))
    z1 = int(np.ceil(np.percentile(z[ok_proj], 99.8)))
    s_lo = float(np.floor(np.percentile(s_proj[ok_proj], 0.1)))
    s_hi = float(np.ceil(np.percentile(s_proj[ok_proj], 99.9)))
    nz = z1 - z0 + 1
    ns = int(round(s_hi - s_lo)) + 1
    iz = np.rint(z - z0).astype(np.int32)
    is_ = np.rint(s_proj - s_lo).astype(np.int32)
    in_g = ok_proj & (iz >= 0) & (iz < nz) & (is_ >= 0) & (is_ < ns)
    C_dn, tz_dn, ts_dn = _fit_pspline_2d_huber_sparse(z[in_g], s_proj[in_g], dn_v[in_g], (z0, z1), (s_lo, s_hi), dz_knot=dz_knot, dth_knot=ds_knot, lam_z=0.0003, lam_th=0.0003, lam_mix=0.0008)
    z_vec_g = z0 + np.arange(nz, dtype=np.float64)
    s_vec_g = s_lo + np.arange(ns, dtype=np.float64)
    Bz_g = BSpline.design_matrix(np.clip(z_vec_g, z0, z1), tz_dn, 3)
    Bs_g = BSpline.design_matrix(np.clip(s_vec_g, s_lo, s_hi), ts_dn, 3)
    dn_base_grid = (Bs_g @ (Bz_g @ C_dn).T).T
    dn_base_pts = ndi.map_coordinates(dn_base_grid, [np.clip(z - z0, 0.0, nz - 1.0), np.clip(s_proj - s_lo, 0.0, ns - 1.0)], order=1, mode='nearest')
    ddn = dn_v - dn_base_pts
    ddn_dz = np.gradient(dn_base_grid, 1.0, axis=0)
    ddn_ds = np.gradient(dn_base_grid, 1.0, axis=1)
    cos_n_grid = 1.0 / np.sqrt(1.0 + ddn_ds ** 2 + ddn_dz ** 2)

    def smooth_pass(mask_pts, sz, ss):
        sum_d = np.zeros((nz, ns), dtype=np.float64)
        cnt = np.zeros((nz, ns), dtype=np.float64)
        np.add.at(sum_d, (iz[mask_pts], is_[mask_pts]), ddn[mask_pts])
        np.add.at(cnt, (iz[mask_pts], is_[mask_pts]), 1.0)
        num = ndi.gaussian_filter(sum_d, sigma=(sz, ss), mode='nearest')
        den = ndi.gaussian_filter(cnt, sigma=(sz, ss), mode='nearest')
        d_hat = np.where(den > 1e-06, num / np.maximum(den, 1e-06), np.nan)
        return (dn_base_grid + d_hat, d_hat, den)
    _, d1, _ = smooth_pass(in_g, sig_z1, sig_s1)
    d1_fill = np.where(np.isfinite(d1), d1, 0.0)
    dn_pred1 = dn_base_pts + ndi.map_coordinates(d1_fill, [np.clip(z - z0, 0.0, nz - 1.0), np.clip(s_proj - s_lo, 0.0, ns - 1.0)], order=1, mode='nearest')
    cos_n_pts = cos_n_grid[np.clip(iz, 0, nz - 1), np.clip(is_, 0, ns - 1)]
    inliers = in_g & (np.abs((dn_v - dn_pred1) * cos_n_pts) <= outlier_thr)
    inlier_rate = float(inliers.sum() / max(int(in_g.sum()), 1))
    _, d2, den2 = smooth_pass(inliers, sig_z2, sig_s2)
    _, d2_wide, den_wide = smooth_pass(inliers, sig_z2 * 3.0, sig_s2 * 3.0)
    d_final = np.where(den2 > 0.0001, d2, np.where(den_wide > 1e-06, d2_wide, 0.0))
    d_final = ndi.gaussian_filter(d_final, sigma=(1.5, 1.5), mode='nearest')
    dn_final = dn_base_grid + d_final
    dn_pred2 = ndi.map_coordinates(dn_final, [np.clip(z[inliers] - z0, 0.0, nz - 1.0), np.clip(s_proj[inliers] - s_lo, 0.0, ns - 1.0)], order=1, mode='nearest')
    res2_in = np.abs((dn_v[inliers] - dn_pred2) * cos_n_pts[inliers])
    fz_g = np.clip((z_vec_g - ribbon.z0) / ribbon.dz_c, 0.0, ribbon.nz_c - 1.0)
    fs_g = np.clip((s_vec_g - ribbon.s0) / ribbon.ds_c, 0.0, ribbon.ns_c - 1.0)
    FZ = np.broadcast_to(fz_g[:, None], (nz, ns))
    FS = np.broadcast_to(fs_g[None, :], (nz, ns))
    X0_fine = ndi.map_coordinates(ribbon.X0_c, [FZ, FS], order=3, mode='nearest')
    Y0_fine = ndi.map_coordinates(ribbon.Y0_c, [FZ, FS], order=3, mode='nearest')
    tx_f = np.gradient(X0_fine, axis=1)
    ty_f = np.gradient(Y0_fine, axis=1)
    tn_f = np.maximum(np.hypot(tx_f, ty_f), 1e-09)
    Nx_fine = ty_f / tn_f
    Ny_fine = -tx_f / tn_f
    nx_chk = ndi.map_coordinates(ribbon.Nx_c, [FZ[nz // 2:nz // 2 + 1, :], FS[nz // 2:nz // 2 + 1, :]], order=1, mode='nearest')
    ny_chk = ndi.map_coordinates(ribbon.Ny_c, [FZ[nz // 2:nz // 2 + 1, :], FS[nz // 2:nz // 2 + 1, :]], order=1, mode='nearest')
    if float(np.median(Nx_fine[nz // 2] * nx_chk[0] + Ny_fine[nz // 2] * ny_chk[0])) < 0.0:
        Nx_fine = -Nx_fine
        Ny_fine = -Ny_fine
    X_raw = X0_fine + dn_final * Nx_fine
    Y_raw = Y0_fine + dn_final * Ny_fine
    del X0_fine, Y0_fine, tx_f, ty_f, tn_f, Nx_fine, Ny_fine, dn_base_grid, d_final, dn_final
    ds_mat = np.hypot(np.gradient(X_raw, axis=1), np.gradient(Y_raw, axis=1))
    ds_col = np.empty(ns, dtype=np.float64)
    for j in range(ns):
        m_sup = den_wide[:, j] > 1e-05
        if int(m_sup.sum()) >= 20:
            ds_col[j] = float(np.median(ds_mat[m_sup, j]))
        else:
            ds_col[j] = float(np.median(ds_mat[:, j]))
    ds_col = np.clip(ndi.gaussian_filter1d(ds_col, sigma=20.0, mode='nearest'), 0.25, 4.0)
    s_cum = np.zeros(ns, dtype=np.float64)
    s_cum[1:] = np.cumsum(0.5 * (ds_col[:-1] + ds_col[1:]))
    W_s = int(np.floor(s_cum[-1])) + 1
    s_iso_grid = np.arange(W_s, dtype=np.float64)
    col_idx = np.interp(s_iso_grid, s_cum, np.arange(ns, dtype=np.float64))
    iz_iso = np.broadcast_to(np.arange(nz, dtype=np.float64)[:, None], (nz, W_s))
    ic_iso = np.broadcast_to(col_idx[None, :], (nz, W_s))
    X_iso = ndi.map_coordinates(X_raw, [iz_iso, ic_iso], order=1, mode='nearest').astype(np.float32)
    Y_iso = ndi.map_coordinates(Y_raw, [iz_iso, ic_iso], order=1, mode='nearest').astype(np.float32)
    Z_iso = np.broadcast_to(z_vec_g[:, None].astype(np.float32), (nz, W_s)).copy()
    del X_raw, Y_raw, ds_mat, den2, den_wide
    s_in_iso = np.interp(s_proj[inliers] - s_lo, np.arange(ns, dtype=np.float64), s_cum)
    is_in = np.rint(s_in_iso).astype(np.int32)
    iz_in = iz[inliers]
    ok_s = (iz_in >= 0) & (iz_in < nz) & (is_in >= 0) & (is_in < W_s)
    hit_iso = np.zeros((nz, W_s), dtype=bool)
    hit_iso[iz_in[ok_s], is_in[ok_s]] = True
    pad = int(np.ceil(max_hole_vox)) + 2
    hit_pad = np.pad(hit_iso, pad, mode='constant', constant_values=False)
    d1_pad = ndi.distance_transform_edt(~hit_pad)
    outside_pad = d1_pad > max_hole_vox
    d2_pad = ndi.distance_transform_edt(~outside_pad)
    closed_support = d2_pad[pad:-pad, pad:-pad] >= max_hole_vox
    dist_to_inlier = d1_pad[pad:-pad, pad:-pad]
    dist_to_closed = ndi.distance_transform_edt(~closed_support)
    mask_valid = (dist_to_inlier <= max_hole_vox) & (dist_to_closed <= border_pad_valid)
    mask_strict = (dist_to_inlier <= 8.0) & (dist_to_closed <= border_pad_strict)
    del hit_pad, d1_pad, outside_pad, d2_pad, closed_support, dist_to_inlier, dist_to_closed
    os.makedirs(out_dir, exist_ok=True)
    tifffile.imwrite(f'{out_dir}/x.tif', X_iso)
    tifffile.imwrite(f'{out_dir}/y.tif', Y_iso)
    tifffile.imwrite(f'{out_dir}/z.tif', Z_iso)
    tifffile.imwrite(f'{out_dir}/mask_valid.tif', mask_valid.astype(np.uint8) * 255)
    tifffile.imwrite(f'{out_dir}/mask_strict.tif', mask_strict.astype(np.uint8) * 255)
    px_valid, px_strict = (int(mask_valid.sum()), int(mask_strict.sum()))
    area_valid_cm2 = px_valid * (VOXEL_UM * 0.0001) ** 2
    area_strict_cm2 = px_strict * (VOXEL_UM * 0.0001) ** 2
    ds_eff = np.hypot(np.diff(X_iso.astype(np.float64), axis=1), np.diff(Y_iso.astype(np.float64), axis=1))
    m_ds = mask_valid[:, :-1] & mask_valid[:, 1:]
    ds_eff_med = float(np.median(ds_eff[m_ds])) if np.any(m_ds) else 1.0
    del ds_eff, m_ds
    meta = {'name': name, 'seed_gid': int(seed_gid), 'n_vertices_raw': int(len(v64)), 'inlier_rate_perp_le_3vox': round(inlier_rate, 4), 'res_inlier_perp_med_vox': round(float(np.median(res2_in)), 3), 'res_inlier_perp_p95_vox': round(float(np.percentile(res2_in, 95)), 3), 'shape_HW_L0': [int(nz), int(W_s)], 'z_range_L0': [int(z0), int(z1)], 's_ribbon_range_vox': [round(s_lo, 1), round(s_hi, 1)], 'arc_length_vox': round(float(s_cum[-1]), 1), 'ds_eff_med_vox_per_px': round(ds_eff_med, 4), 'dimensions_mm': [round(nz * VOXEL_UM / 1000.0, 2), round(W_s * VOXEL_UM / 1000.0, 2)], 'pixels_valid': px_valid, 'pixels_strict_8vox': px_strict, 'surface_valid_cm2': round(area_valid_cm2, 4), 'surface_strict_cm2': round(area_strict_cm2, 4), 'dz_knot': dz_knot, 'ds_knot': ds_knot, 'max_hole_vox': max_hole_vox, 'border_pad_valid': border_pad_valid, 'border_pad_strict': border_pad_strict, 'mask_mode': 'clamped_euclidean_closing', 'frame': 'intrinsic_curvilinear_zs', 'scale': [1.0, 1.0], 'duration_s': round(time.time() - t0, 2)}
    with open(f'{out_dir}/meta.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    _log(f"  {name:12s} (seed g{seed_gid:5d}): {nz}x{W_s} ({meta['dimensions_mm'][0]:.2f}x{meta['dimensions_mm'][1]:.2f} mm, ds={ds_eff_med:.3f}) | inliers={inlier_rate * 100:.1f}% (perp_med={meta['res_inlier_perp_med_vox']:.2f}, p95={meta['res_inlier_perp_p95_vox']:.2f}) | valid={area_valid_cm2:.3f} cm2 (strict={area_strict_cm2:.3f}) [intrinsic (z,s) ds={ds_knot}, {meta['duration_s']}s]")
    return (X_iso, Y_iso, Z_iso, mask_valid, mask_strict, meta)



def _tangent_plane_normal_residuals_3d(pts_s: np.ndarray, tr_ref: cKDTree, ref_pts: np.ndarray, ribbon_ref: IntrinsicGuideRibbon | None, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, max_pts: int=64, k_pca: int=24) -> np.ndarray:
    n_p = len(pts_s)
    if n_p == 0:
        return np.empty(0, dtype=np.float64)
    if n_p > max_pts:
        sel = np.linspace(0, n_p - 1, max_pts, dtype=np.int64)
        p_sub = np.asarray(pts_s[sel], dtype=np.float64)
    else:
        p_sub = np.asarray(pts_s, dtype=np.float64)
    _, idx_nb = tr_ref.query(p_sub)
    q_pts = np.asarray(ref_pts[idx_nb], dtype=np.float64)
    if ribbon_ref is not None:
        n_orient_2d = ribbon_ref.outward_normal_at_xyz(q_pts)
    else:
        fx_v = np.interp(q_pts[:, 2], uz_f, fx_f)
        fy_v = np.interp(q_pts[:, 2], uz_f, fy_f)
        dx, dy = (q_pts[:, 0] - fx_v, q_pts[:, 1] - fy_v)
        rn = np.maximum(np.hypot(dx, dy), 1e-09)
        n_orient_2d = np.column_stack([dx / rn, dy / rn])
    k = min(int(k_pca), len(ref_pts))
    out = np.empty(len(p_sub), dtype=np.float64)
    if k < 4:
        out[:] = (p_sub[:, 0] - q_pts[:, 0]) * n_orient_2d[:, 0] + (p_sub[:, 1] - q_pts[:, 1]) * n_orient_2d[:, 1]
        return out
    _, nbrs = tr_ref.query(q_pts, k=k)
    for i in range(len(p_sub)):
        nb_p = np.asarray(ref_pts[nbrs[i]], dtype=np.float64)
        ctr = nb_p - nb_p.mean(axis=0)
        _, ev = np.linalg.eigh(ctr.T @ ctr / len(nb_p))
        n_loc = ev[:, 0]
        if n_loc[0] * n_orient_2d[i, 0] + n_loc[1] * n_orient_2d[i, 1] < 0.0:
            n_loc = -n_loc
        out[i] = float(np.dot(p_sub[i] - q_pts[i], n_loc))
    return out



def _safe_normal_residuals(sf: SmoothCylSurfaceF64, s: int, SH: dict, POL: dict, tr_ref: cKDTree, ref_pts: np.ndarray, ribbon_ref: IntrinsicGuideRibbon | None, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, cos_a_min: float=0.35):
    z_f, th_f, R_f = POL[s]
    R_hat, cos_a = sf.eval_R_and_cosa(z_f, th_f)
    if float(np.median(cos_a)) >= cos_a_min:
        return ((R_f - R_hat) * cos_a, False)
    dn_3d = _tangent_plane_normal_residuals_3d(SH[s][::4], tr_ref, ref_pts, ribbon_ref, uz_f, fx_f, fy_f)
    return (dn_3d, True)



def _bridge_lateral_wavefront_core_v3(out_sids, lab_par, SH, POL, CL_par, s_zmed, s_thmed, sh_xyz_med, sf_cache, tr_cache, pts_cache, rib_cache, uz_f, fx_f, fy_f, guard_stats, *, mode_label, z_band, z_pad, sides_theta=('right', 'left'), min_target_sheets=200, min_band_sheets=60, min_anc_sheets=12, min_stop_gap_deg=3.5, pct_edge=98.0, anchor_width_deg=18.0, local_anchor_deg=24.0, guide_min_ext_sheets=18, guide_min_anc_sheets=12, guide_dn_range=(7.0, 28.0), guide_max_ext_p95=8.0, guide_sup_dist_3d_vox=55.0, gasp_min_group_sheets=8, gasp_dn_tol_vox=4.5, max_group_cl_frac=0.1, sheet_dn_band_vox=(5.5, 24.0), min_3d_clear_vox=4.5, prune_med_vox=3.5, prune_p90_vox=5.5, recruit_med_vox=3.0, recruit_p90_vox=5.0, local_sup_dist_3d_vox=95.0, min_bridge_gain=8, max_span48_p95=7.0, dz_knot=110.0, dth_knot=5.0, cos_a_min=0.35):

    def get_sf(tag):
        if tag not in sf_cache:
            sf_cache[tag] = _fit_local_smooth_surface(out_sids[tag], POL, dz_knot=dz_knot, dth_knot=dth_knot)
        return sf_cache[tag]

    def get_tr_pts(tag):
        if tag not in tr_cache:
            pts = np.concatenate([SH[s][::8] for s in out_sids[tag]]).astype(np.float32, copy=False)
            pts_cache[tag] = pts
            tr_cache[tag] = cKDTree(pts)
        return (tr_cache[tag], pts_cache[tag])

    def get_rib(tag):
        if tag not in rib_cache:
            verts = np.concatenate([SH[s][::4] for s in out_sids[tag]])
            rib_cache[tag] = build_intrinsic_guide_ribbon(verts, uz_f, fx_f, fy_f)
        return rib_cache[tag]
    if z_band is None:
        in_z_core = lambda z: True
        in_z_rec = lambda z: True
        in_z_loc = lambda z: True
    else:
        zlo, zhi = z_band
        in_z_core = lambda z, a=zlo, b=zhi: a <= z <= b
        in_z_rec = lambda z, a=zlo - z_pad, b=zhi + z_pad: a <= z <= b
        in_z_loc = lambda z, a=zlo - 192.0, b=zhi + 192.0: a <= z <= b
    all_th_band = [s_thmed[s] for sl in out_sids.values() for s in sl if in_z_core(s_zmed[s])]
    if len(all_th_band) < 30:
        return []
    th_col_min, th_col_max = (float(min(all_th_band)), float(max(all_th_band)))
    g_pref = float(guide_sup_dist_3d_vox) + 230.0
    l_pref = float(local_sup_dist_3d_vox) + 230.0
    bridge_log = []
    for side in sides_theta:
        bridged_side = set()
        failed_states = set()
        while True:
            wave_cands = []
            for tag in list(out_sids.keys()):
                if tag in bridged_side:
                    continue
                s_target = list(out_sids[tag])
                if len(s_target) < min_target_sheets:
                    continue
                s_band = [s for s in s_target if in_z_core(s_zmed[s])]
                if z_band is not None and len(s_band) < min_band_sheets:
                    continue
                ths_t = np.array([s_thmed[s] for s in (s_band if z_band is not None else s_target)])
                if side == 'right':
                    th_p = float(np.percentile(ths_t, pct_edge))
                    if th_p >= th_col_max - min_stop_gap_deg:
                        continue
                    in_ext = lambda th, tp=th_p: tp - 4.0 <= th <= th_col_max + 8.0
                    in_ext_strict = lambda th, tp=th_p: th > tp
                    in_anc = lambda th, tp=th_p: tp - anchor_width_deg <= th <= tp
                    in_loc = lambda th, tp=th_p: th >= tp - local_anchor_deg
                else:
                    th_p = float(np.percentile(ths_t, 100.0 - pct_edge))
                    if th_p <= th_col_min + min_stop_gap_deg:
                        continue
                    in_ext = lambda th, tp=th_p: th_col_min - 8.0 <= th <= tp + 4.0
                    in_ext_strict = lambda th, tp=th_p: th < tp
                    in_anc = lambda th, tp=th_p: tp <= th <= tp + anchor_width_deg
                    in_loc = lambda th, tp=th_p: th <= tp + local_anchor_deg
                anchor_s = [s for s in (s_band if z_band is not None else s_target) if in_anc(s_thmed[s])]
                if len(anchor_s) < min_anc_sheets:
                    continue
                guides = []
                for ntag, nsl in out_sids.items():
                    if ntag == tag:
                        continue
                    nsl_z = [s for s in nsl if in_z_rec(s_zmed[s])]
                    n_ext = sum((1 for s in nsl_z if in_ext_strict(s_thmed[s])))
                    n_anc = sum((1 for s in nsl_z if in_anc(s_thmed[s])))
                    if n_ext < guide_min_ext_sheets or n_anc < guide_min_anc_sheets:
                        continue
                    sf_n = get_sf(ntag)
                    tr_n, pts_n = get_tr_pts(ntag)
                    dns = []
                    for s in anchor_s:
                        _, ca = sf_n.eval_R_and_cosa(POL[s][0], POL[s][1])
                        if float(np.median(ca)) < cos_a_min:
                            dn_v, _ = _safe_normal_residuals(sf_n, s, SH, POL, tr_n, pts_n, get_rib(ntag), uz_f, fx_f, fy_f, cos_a_min=cos_a_min)
                            guard_stats['bridge_anchor_guarded'] += 1
                            dns.append(float(np.median(dn_v)))
                        else:
                            dns.append(float(np.median(sf_n.normal_residuals(*POL[s]))))
                    dmed = float(np.median(dns))
                    if not guide_dn_range[0] <= abs(dmed) <= guide_dn_range[1]:
                        continue
                    ext_s = [s for s in nsl_z if in_ext(s_thmed[s])]
                    if len(ext_s) < 10:
                        continue
                    _, p95_g, _ = check_local_pca_span(np.concatenate([SH[s] for s in ext_s]), cell_sz=48)
                    if p95_g <= guide_max_ext_p95:
                        guides.append((abs(dmed) > 19.0, abs(dmed), -n_ext, p95_g, dmed, ntag, sf_n, tr_n, pts_n))
                if not guides:
                    continue
                guides.sort()
                _, abs_d, neg_next, p95_g, dmed0, g_tag, sf_g, tr_g, pts_g = guides[0]
                state_key = (tag, g_tag, len(out_sids[g_tag]))
                if state_key in failed_states:
                    continue
                wave_cands.append((abs_d, neg_next, -len(s_target), tag, th_p, dmed0, g_tag, sf_g, tr_g, pts_g, p95_g, in_ext, in_loc))
            if not wave_cands:
                break
            wave_cands.sort(key=lambda x: (x[0], x[1], x[2]))
            abs_d, neg_next, _, tag, th_p, dmed0, g_tag, sf_g, tr_g, pts_g, p95_g, in_ext, in_loc = wave_cands[0]
            state_key = (tag, g_tag, len(out_sids[g_tag]))
            s_target = list(out_sids[tag])
            sgn = 1.0 if dmed0 > 0 else -1.0
            other_pts = np.concatenate([SH[s][::4] for otag, osl in out_sids.items() if otag != tag for s in osl]).astype(np.float32, copy=False)
            tr_other_3d = cKDTree(other_pts)
            del other_pts
            d3_cache = {}

            def d3_other(s):
                if s not in d3_cache:
                    d3_cache[s] = float(np.median(tr_other_3d.query(SH[s][::4])[0]))
                return d3_cache[s]
            all_claimed = {s for sl in out_sids.values() for s in sl}
            target_set = set(s_target)
            uncl_ext = []
            uncl_by_g = defaultdict(list)
            s_dn_g = {}
            for s in SH:
                if s in all_claimed:
                    continue
                zm, thm = (s_zmed[s], s_thmed[s])
                if not in_z_rec(zm) or not in_ext(thm):
                    continue
                if float(tr_g.query(sh_xyz_med[s])[0]) > g_pref:
                    continue
                if float(np.median(tr_g.query(SH[s][::8])[0])) > guide_sup_dist_3d_vox:
                    continue
                _, ca = sf_g.eval_R_and_cosa(POL[s][0], POL[s][1])
                if float(np.median(ca)) < cos_a_min:
                    dn_arr, _ = _safe_normal_residuals(sf_g, s, SH, POL, tr_g, pts_g, get_rib(g_tag), uz_f, fx_f, fy_f, cos_a_min=cos_a_min)
                    guard_stats['bridge_guide_guarded'] += 1
                    dn = float(np.median(dn_arr))
                else:
                    dn = float(np.median(sf_g.normal_residuals(*POL[s])))
                s_dn_g[s] = dn
                uncl_ext.append(s)
                uncl_by_g[lab_par[s]].append(s)
            c1_scored = []
            picked_groups = []
            for g, sl in sorted(uncl_by_g.items(), key=lambda kv: -len(kv[1])):
                if len(sl) < gasp_min_group_sheets:
                    continue
                n_cl_g = sum((1 for s in sl if any((nb in target_set for nb in CL_par.get(s, ())))))
                if n_cl_g / len(sl) > max_group_cl_frac:
                    continue
                g_dn = float(np.median([s_dn_g[s] for s in sl]))
                if abs(g_dn - dmed0) <= gasp_dn_tol_vox:
                    picked_groups.append({'gasp_id': int(g), 'n_uncl': len(sl), 'n_cl_border': int(n_cl_g), 'med_dn_vs_guide': round(g_dn, 2)})
                    for s in sl:
                        if sheet_dn_band_vox[0] <= sgn * s_dn_g[s] <= sheet_dn_band_vox[1] and d3_other(s) >= min_3d_clear_vox:
                            c1_scored.append((abs(s_dn_g[s] - dmed0), s))
            rec = _greedy_cl_free(c1_scored, target_set, CL_par)
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            s_loc = [s for s in s_target if in_z_loc(s_zmed[s]) and in_loc(s_thmed[s])]
            if len(s_loc) < 12:
                s_loc = [s for s in s_target if in_loc(s_thmed[s])]
            c2_scored = []
            for _ in range(2):
                sf_j = _fit_local_smooth_surface(s_loc + rec, POL, dz_knot=dz_knot, dth_knot=dth_knot)
                pts_j = np.concatenate([SH[s][::8] for s in s_loc + rec]).astype(np.float32, copy=False)
                tr_j = cKDTree(pts_j)
                rset = set(rec)
                c2_scored = []
                for s in uncl_ext:
                    if float(tr_j.query(sh_xyz_med[s])[0]) > l_pref:
                        continue
                    if float(np.median(tr_j.query(SH[s][::8])[0])) > local_sup_dist_3d_vox:
                        continue
                    _, ca = sf_j.eval_R_and_cosa(POL[s][0], POL[s][1])
                    if float(np.median(ca)) < cos_a_min:
                        dn = np.abs(_tangent_plane_normal_residuals_3d(SH[s][::4], tr_j, pts_j, None, uz_f, fx_f, fy_f))
                        guard_stats['bridge_local_guarded'] += 1
                    else:
                        dn = np.abs(sf_j.normal_residuals(*POL[s]))
                    med, p90 = (float(np.median(dn)), float(np.percentile(dn, 90)))
                    tm, tp = (prune_med_vox, prune_p90_vox) if s in rset else (recruit_med_vox, recruit_p90_vox)
                    if med <= tm and p90 <= tp and (d3_other(s) >= min_3d_clear_vox):
                        c2_scored.append((med, s))
                del tr_j, pts_j
                rec = _greedy_cl_free(c2_scored, target_set, CL_par)
                if len(rec) < min_bridge_gain:
                    break
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            _, base_p95, _ = check_local_pca_span(np.concatenate([SH[s] for s in s_target]), cell_sz=48)
            score_map = {s: sc for sc, s in c2_scored}
            rec = _enforce_span48_cap_v2(s_target, [(score_map.get(s, 0.0), s) for s in rec], SH, max_p95=max_span48_p95, base_p95=float(base_p95))
            if len(rec) < min_bridge_gain:
                del tr_other_3d
                failed_states.add(state_key)
                continue
            joint = list(s_target) + list(rec)
            jset = set(joint)
            n_cl = sum((1 for s in jset for nb in CL_par.get(s, ()) if nb in jset)) // 2
            _, p95_ext, med_ext = check_local_pca_span(np.concatenate([SH[s] for s in rec]), cell_sz=48)
            _, p95_all, med_all = check_local_pca_span(np.concatenate([SH[s] for s in joint]), cell_sz=48)
            min_d3_rec = float(min((d3_other(s) for s in rec)))
            med_d3_rec = float(np.median([d3_other(s) for s in rec]))
            z_ext = [s_zmed[s] for s in rec]
            th_ext = [s_thmed[s] for s in rec]
            ths_before = np.array([s_thmed[s] for s in s_target])
            ths_after = np.array([s_thmed[s] for s in joint])
            del tr_other_3d
            gc.collect()
            out_sids[tag] = joint
            sf_cache.pop(tag, None)
            tr_cache.pop(tag, None)
            pts_cache.pop(tag, None)
            rib_cache.pop(tag, None)
            bridged_side.add(tag)
            failed_states.clear()
            rec_entry = {'mode': mode_label, 'z_band': list(z_band) if z_band is not None else None, 'tag': tag, 'side_theta': side, 'guide_tag': g_tag, 'guide_n_ext': int(-neg_next), 'guide_ext_p95': round(float(p95_g), 2), 'dmed0_vs_guide_vox': round(float(dmed0), 2), 'th_edge_before_deg': round(float(th_p), 1), 'th_range_before_deg': [round(float(ths_before.min()), 1), round(float(ths_before.max()), 1)], 'th_range_after_deg': [round(float(ths_after.min()), 1), round(float(ths_after.max()), 1)], 'n_orig': len(s_target), 'n_added': len(rec), 'n_total': len(joint), 'z_added_range': [round(float(min(z_ext)), 1), round(float(max(z_ext)), 1)], 'th_added_range': [round(float(min(th_ext)), 1), round(float(max(th_ext)), 1)], 'picked_gasp_groups': picked_groups, 'cl_par_after': int(n_cl), 'span48_ext_med': round(float(med_ext), 2), 'span48_ext_p95': round(float(p95_ext), 2), 'span48_full_med': round(float(med_all), 2), 'span48_full_p95': round(float(p95_all), 2), 'd3_other_min_vox': round(min_d3_rec, 2), 'd3_other_med_vox': round(med_d3_rec, 2)}
            bridge_log.append(rec_entry)
            _log(f'  BRIDGE_LAT_V3[{mode_label:11s}|{side:5s}] {tag} via {g_tag} (dn0={dmed0:+.2f}): {len(s_target)}f -> {len(joint)}f (+{len(rec)}f) | z=[{min(z_ext):.0f},{max(z_ext):.0f}] th_add=[{min(th_ext):.1f},{max(th_ext):.1f}] | ext_p95={p95_ext:.2f} full={p95_all:.2f} | d3_min={min_d3_rec:.2f} | CL={n_cl}')
    return bridge_log



def bridge_lateral_flanks_z_banded_v3(spires_sids: dict, lab_par: dict, SH: dict, POL: dict, CL_par: dict, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, z_bands=((5000.0, 6400.0), (6000.0, 7400.0), (7000.0, 8400.0), (8000.0, 9650.0)), sides_theta=('right', 'left'), flap_max_sheets: int=180, flap_max_thspan_deg: float=95.0, n_passes: int=2, dz_knot: float=110.0, dth_knot: float=5.0, min_stop_gap_deg: float=3.5, anchor_width_deg: float=18.0, local_anchor_deg: float=24.0, guide_sup_dist_3d_vox: float=55.0, local_sup_dist_3d_vox: float=95.0, min_target_sheets: int=200, min_band_sheets: int=60, min_anc_sheets: int=12, guide_min_ext_sheets: int=18, guide_min_anc_sheets: int=12, min_bridge_gain: int=8, glob_min_anc_sheets: int=20, glob_guide_min_ext_sheets: int=35, glob_guide_min_anc_sheets: int=25, glob_min_bridge_gain: int=12, min_keep_flap: int=50, cos_a_min: float=0.35):
    s_zmed = {s: float(np.median(POL[s][0])) for s in POL}
    s_thmed = {s: float(np.median(POL[s][1])) for s in POL}
    sh_xyz_med = _sheet_xyz_medians(SH)
    main_sids, flap_sids = ({}, {})
    for tag, sl in spires_sids.items():
        ths = np.array([s_thmed[s] for s in sl])
        th_span = float(np.percentile(ths, 99.0) - np.percentile(ths, 1.0)) if len(ths) >= 5 else 0.0
        if len(sl) < flap_max_sheets and th_span < flap_max_thspan_deg:
            flap_sids[tag] = list(sl)
        else:
            main_sids[tag] = list(sl)
    _log(f'BRIDGE_LAT_ZBAND_V3 (cos_a_min={cos_a_min}): {len(main_sids)} main columns, {len(flap_sids)} flaps released ({sum((len(v) for v in flap_sids.values()))}f)')
    out_main = {k: list(v) for k, v in main_sids.items()}
    sf_cache, tr_cache, pts_cache, rib_cache = ({}, {}, {}, {})
    guard_stats = {'bridge_anchor_guarded': 0, 'bridge_guide_guarded': 0, 'bridge_local_guarded': 0}
    all_logs = []
    for ipass in range(1, n_passes + 1):
        _log(f'--- BRIDGE_LAT_ZBAND_V3 pass {ipass}/{n_passes} ---')
        pass_logs = []
        for zlo, zhi in z_bands:
            bl = _bridge_lateral_wavefront_core_v3(out_main, lab_par, SH, POL, CL_par, s_zmed, s_thmed, sh_xyz_med, sf_cache, tr_cache, pts_cache, rib_cache, uz_f, fx_f, fy_f, guard_stats, mode_label=f'z{int(zlo)}_{int(zhi)}', z_band=(zlo, zhi), z_pad=128.0, sides_theta=sides_theta, min_target_sheets=min_target_sheets, min_band_sheets=min_band_sheets, min_anc_sheets=min_anc_sheets, min_stop_gap_deg=min_stop_gap_deg, pct_edge=98.0, anchor_width_deg=anchor_width_deg, local_anchor_deg=local_anchor_deg, guide_min_ext_sheets=guide_min_ext_sheets, guide_min_anc_sheets=guide_min_anc_sheets, guide_sup_dist_3d_vox=guide_sup_dist_3d_vox, local_sup_dist_3d_vox=local_sup_dist_3d_vox, min_bridge_gain=min_bridge_gain, dz_knot=dz_knot, dth_knot=dth_knot, cos_a_min=cos_a_min)
            pass_logs.extend(bl)
        gl = _bridge_lateral_wavefront_core_v3(out_main, lab_par, SH, POL, CL_par, s_zmed, s_thmed, sh_xyz_med, sf_cache, tr_cache, pts_cache, rib_cache, uz_f, fx_f, fy_f, guard_stats, mode_label='global', z_band=None, z_pad=0.0, sides_theta=sides_theta, min_target_sheets=min_target_sheets, min_band_sheets=min_target_sheets, min_anc_sheets=glob_min_anc_sheets, min_stop_gap_deg=min_stop_gap_deg, pct_edge=99.0, anchor_width_deg=anchor_width_deg, local_anchor_deg=local_anchor_deg, guide_min_ext_sheets=glob_guide_min_ext_sheets, guide_min_anc_sheets=glob_guide_min_anc_sheets, guide_sup_dist_3d_vox=guide_sup_dist_3d_vox, local_sup_dist_3d_vox=local_sup_dist_3d_vox, min_bridge_gain=glob_min_bridge_gain, dz_knot=dz_knot, dth_knot=dth_knot, cos_a_min=cos_a_min)
        pass_logs.extend(gl)
        for entry in pass_logs:
            entry['bridge_pass'] = ipass
        all_logs.extend(pass_logs)
        if not pass_logs:
            break
    del sf_cache, tr_cache, pts_cache, rib_cache, sh_xyz_med
    gc.collect()
    claimed_main = {s for sl in out_main.values() for s in sl}
    out_all = dict(out_main)
    kept_flaps = []
    for tag, sl in flap_sids.items():
        rem = [s for s in sl if s not in claimed_main]
        if len(rem) >= min_keep_flap:
            out_all[tag] = rem
            kept_flaps.append(f'{tag}({len(rem)}/{len(sl)}f)')
    _log(f'BRIDGE_LAT_ZBAND_V3 done: {len(all_logs)} bridges | cos_a<0.35 guards={guard_stats} | flaps={kept_flaps}')
    return (out_all, {'bridges': all_logs, 'cos_a_guard_stats': guard_stats})



def prune_border_radial_hooks_v4(spires_sids: dict, SH: dict, POL: dict, uz_f: np.ndarray, fx_f: np.ndarray, fy_f: np.ndarray, *, min_spire_sheets: int=200, min_neighbor_sheets: int=450, min_neighbor_ratio: float=0.7, dn_range: tuple=(5.0, 22.0), sup_dist_3d_vox: float=38.0, fringe_z_vox: float=220.0, fringe_th_deg: float=9.0, local_z_win_vox: float=360.0, local_th_win_deg: float=16.0, min_local_sheets: int=5, max_dn_dev_vox: float=6.5, min_same_side_vox: float=2.0, min_common_central: int=30, dz_knot: float=110.0, dth_knot: float=5.0, cos_a_min: float=0.35, island_edge_dist_vox: float=95.0, island_max_sheets: int=8, island_min_sep_vox: float=140.0):
    s_zmed = {s: float(np.median(POL[s][0])) for sl in spires_sids.values() for s in sl}
    s_thmed = {s: float(np.median(POL[s][1])) for sl in spires_sids.values() for s in sl}
    sh_xyz_med = {s: np.median(SH[s][::8], axis=0).astype(np.float32) for sl in spires_sids.values() for s in sl}
    maj_tags = [tag for tag, sl in spires_sids.items() if len(sl) >= min_neighbor_sheets]
    sf_by_tag, tr_by_tag, pts_by_tag, rib_by_tag = ({}, {}, {}, {})
    for tag in maj_tags:
        sf_by_tag[tag] = _fit_local_smooth_surface(spires_sids[tag], POL, dz_knot=dz_knot, dth_knot=dth_knot)
        pts = np.concatenate([SH[s][::8] for s in spires_sids[tag]]).astype(np.float32, copy=False)
        pts_by_tag[tag] = pts
        tr_by_tag[tag] = cKDTree(pts)

    def get_rib(tag):
        if tag not in rib_by_tag:
            verts = np.concatenate([SH[s][::4] for s in spires_sids[tag]])
            rib_by_tag[tag] = build_intrinsic_guide_ribbon(verts, uz_f, fx_f, fy_f)
        return rib_by_tag[tag]
    pref_thr = float(sup_dist_3d_vox) + 230.0
    out_pre = {}
    hook_log = []
    neighbor_pairing = {}
    n_cos_a_guarded = 0
    for tag, sl in spires_sids.items():
        sids = list(sl)
        if len(sids) < min_spire_sheets or len(maj_tags) < 1:
            out_pre[tag] = sids
            continue
        min_req_nb = max(min_neighbor_sheets, int(min_neighbor_ratio * len(sids)))
        zs = np.array([s_zmed[s] for s in sids], dtype=np.float64)
        ths = np.array([s_thmed[s] for s in sids], dtype=np.float64)
        z_p05, z_p10, z_p90, z_p95 = np.percentile(zs, [5.0, 10.0, 90.0, 95.0])
        th_p02, th_p10, th_p90, th_p98 = np.percentile(ths, [2.0, 10.0, 90.0, 98.0])
        min_cc = min(min_common_central, max(12, len(sids) // 3))
        central_s = [s for s in sids if z_p10 <= s_zmed[s] <= z_p90 and th_p10 <= s_thmed[s] <= th_p90]
        if len(central_s) < min_cc:
            central_s = sids
        best_nb = None
        for ntag in maj_tags:
            if ntag == tag or len(spires_sids[ntag]) < min_req_nb:
                continue
            sf_n = sf_by_tag[ntag]
            tr_n = tr_by_tag[ntag]
            dns_c = []
            for s in central_s:
                zm, thm = (s_zmed[s], s_thmed[s])
                if not (sf_n.z0 <= zm <= sf_n.z1 and sf_n.th0 <= thm <= sf_n.th1):
                    continue
                if float(tr_n.query(sh_xyz_med[s])[0]) > pref_thr:
                    continue
                if float(np.median(tr_n.query(SH[s][::8])[0])) > sup_dist_3d_vox:
                    continue
                dns_c.append(float(np.median(sf_n.normal_residuals(*POL[s]))))
            if len(dns_c) < min_cc:
                continue
            dmed0 = float(np.median(dns_c))
            if dn_range[0] <= abs(dmed0) <= dn_range[1]:
                cand = (abs(dmed0), -len(dns_c), dmed0, ntag)
                if best_nb is None or cand < best_nb:
                    best_nb = cand
        if best_nb is None:
            out_pre[tag] = sids
            neighbor_pairing[tag] = {'n_sheets': len(sids), 'min_req_nb': min_req_nb, 'neighbor_tag': None}
            continue
        _, _, dmed0, nb_tag = best_nb
        neighbor_pairing[tag] = {'n_sheets': len(sids), 'min_req_nb': min_req_nb, 'neighbor_tag': nb_tag, 'neighbor_n_sheets': len(spires_sids[nb_tag]), 'dmed0_vox': round(dmed0, 2)}
        sgn = 1.0 if dmed0 > 0.0 else -1.0
        sf_nb = sf_by_tag[nb_tag]
        tr_nb = tr_by_tag[nb_tag]
        pts_nb = pts_by_tag[nb_tag]
        dn_map = {}
        guarded_s = set()
        for s in sids:
            zm, thm = (s_zmed[s], s_thmed[s])
            if not (sf_nb.z0 <= zm <= sf_nb.z1 and sf_nb.th0 <= thm <= sf_nb.th1):
                continue
            if float(tr_nb.query(sh_xyz_med[s])[0]) > pref_thr:
                continue
            if float(np.median(tr_nb.query(SH[s][::8])[0])) > sup_dist_3d_vox:
                continue
            _, ca = sf_nb.eval_R_and_cosa(POL[s][0], POL[s][1])
            if float(np.median(ca)) < cos_a_min:
                dn_arr, _ = _safe_normal_residuals(sf_nb, s, SH, POL, tr_nb, pts_nb, get_rib(nb_tag), uz_f, fx_f, fy_f, cos_a_min=cos_a_min)
                dn_map[s] = float(np.median(dn_arr))
                guarded_s.add(s)
                n_cos_a_guarded += 1
            else:
                dn_map[s] = float(np.median(sf_nb.normal_residuals(*POL[s])))
        dn_sids = list(dn_map.keys())
        dn_zs = np.array([s_zmed[u] for u in dn_sids], dtype=np.float64)
        dn_ths = np.array([s_thmed[u] for u in dn_sids], dtype=np.float64)
        dn_vals = np.array([dn_map[u] for u in dn_sids], dtype=np.float64)
        idx_of = {u: i for i, u in enumerate(dn_sids)}
        kept, removed = ([], [])
        n_used_local, n_used_fallback = (0, 0)
        for s in sids:
            zm, thm = (s_zmed[s], s_thmed[s])
            in_fringe = zm < z_p05 + fringe_z_vox or zm > z_p95 - fringe_z_vox or thm < th_p02 + fringe_th_deg or (thm > th_p98 - fringe_th_deg)
            if not in_fringe or s not in dn_map:
                kept.append(s)
                continue
            i_self = idx_of[s]
            m_loc = (np.abs(dn_zs - zm) <= local_z_win_vox) & (np.abs(dn_ths - thm) <= local_th_win_deg)
            m_loc[i_self] = False
            n_loc = int(m_loc.sum())
            if n_loc >= min_local_sheets:
                ref_dn = float(np.median(dn_vals[m_loc]))
                used_loc = True
                n_used_local += 1
            else:
                ref_dn = dmed0
                used_loc = False
                n_used_fallback += 1
            dn_nb = dn_map[s]
            dev = abs(dn_nb - ref_dn)
            same_side = sgn * dn_nb
            if same_side < min_same_side_vox or dev > max_dn_dev_vox:
                removed.append({'sid': int(s), 'z_med': round(zm, 1), 'th_med': round(thm, 1), 'dn_nb_vox': round(dn_nb, 2), 'ref_dn_vox': round(ref_dn, 2), 'dmed0_vox': round(dmed0, 2), 'used_local': used_loc, 'used_cos_a_3d_guard': s in guarded_s, 'n_local': n_loc, 'dev_vox': round(dev, 2), 'reason': 'crossed_neighbor' if same_side < min_same_side_vox else 'local_dev_gt_6p5'})
            else:
                kept.append(s)
        if removed and len(kept) >= max(25, min_spire_sheets // 2):
            out_pre[tag] = kept
            hook_log.append({'tag': tag, 'neighbor_tag': nb_tag, 'neighbor_n_sheets': len(spires_sids[nb_tag]), 'dmed0_vox': round(dmed0, 2), 'n_orig': len(sids), 'n_removed': len(removed), 'n_after': len(kept), 'n_fringe_used_local': n_used_local, 'n_fringe_used_fallback': n_used_fallback, 'removed_sheets': removed})
            _log(f'  HOOK_PRUNE_V4_3D {tag} ({len(sids)}f vs {nb_tag}, dmed0={dmed0:+.2f}): removed {len(removed):2d}f ({len(sids)}f -> {len(kept)}f) | cos_a<0.35 guarded={len(guarded_s)}')
        else:
            out_pre[tag] = sids
            _log(f'  HOOK_PRUNE_V4_3D {tag} ({len(sids)}f vs {nb_tag}, dmed0={dmed0:+.2f}): removed  0f ({len(dn_map)}/{len(sids)}f <= {sup_dist_3d_vox:.0f} vox, cos_a<0.35 guarded={len(guarded_s)})')
    del sf_by_tag, tr_by_tag, pts_by_tag, rib_by_tag, sh_xyz_med
    gc.collect()
    out_final, post_island_log = prune_detached_geodesic_islands_3d(out_pre, SH, min_spire_sheets=min_spire_sheets, edge_dist_vox=island_edge_dist_vox, max_island_sheets=island_max_sheets, min_sep_vox=island_min_sep_vox)
    tot_hooks = sum((h['n_removed'] for h in hook_log))
    _log(f'prune_border_radial_hooks_v4 (cos_a_min={cos_a_min}) : {tot_hooks} hook(s) removed + {len(post_island_log)} island(s) | {n_cos_a_guarded} cos_a<0.35 evaluations guarded in 3D')
    return (out_final, {'params': {'min_spire_sheets': min_spire_sheets, 'min_neighbor_sheets': min_neighbor_sheets, 'min_neighbor_ratio': min_neighbor_ratio, 'sup_dist_3d_vox': sup_dist_3d_vox, 'max_dn_dev_vox': max_dn_dev_vox, 'min_same_side_vox': min_same_side_vox, 'local_z_win_vox': local_z_win_vox, 'local_th_win_deg': local_th_win_deg, 'fringe_th_deg': fringe_th_deg, 'dth_knot': dth_knot, 'cos_a_min': cos_a_min}, 'n_cos_a_lt_035_guarded': int(n_cos_a_guarded), 'neighbor_pairing': neighbor_pairing, 'hooks': hook_log, 'post_islands': post_island_log, 'n_hooks_total': int(tot_hooks)})



def join_contiguous_flanks_local_z_f3d_cached(G, SH, CL_par, uz_f, fx_f, fy_f, *, min_sheets=15, max_span48_p95=7.0, max_ov_cell=0.35, max_iou_cell=0.22, min_contact_pts=25, contact_dist_vox=3.5, max_p05_vox=2.8, max_contact_dn3d_vox=2.5, twin_min_contact_pts=1000, twin_max_p05_vox=2.0, twin_max_dn3d_vox=1.2, max_joint_smooth_med_vox=0.8, max_joint_pspline_raw_vox=2.2, local_z_margin=192.0, sub_stride=8, dz_knot=110.0, dth_knot=6.0):
    t0 = time.time()
    th_med_global = auto_branch_center(SH, uz_f, fx_f, fy_f)
    POL = precompute_sheet_polar(SH, uz_f, fx_f, fy_f, th_med_global)
    sh_zmm = {s: (float(POL[s][0].min()), float(POL[s][0].max())) for s in POL}
    G_out = {int(g): list(m) for g, m in G.items()}
    eligible = {}

    def make_entry(sids):
        v = np.concatenate([SH[s] for s in sids])
        vs = v[::sub_stride]
        _, p95, _ = check_local_pca_span(v, cell_sz=48)
        return {'sids': list(sids), 'verts_sub': vs, 'tree_sub': cKDTree(vs), 'cells': _grid_cells(sids, POL, dz=16.0, dth=1.5), 'bbox': (vs.min(axis=0), vs.max(axis=0)), 'zmm': (float(min((sh_zmm[s][0] for s in sids))), float(max((sh_zmm[s][1] for s in sids)))), 'p95': p95}
    for gid, mem in sorted(G.items(), key=lambda kv: -len(kv[1])):
        if len(mem) < min_sheets:
            continue
        cleaned = _light_clean_group(mem, POL, prune_thr=3.5, dz_knot=85.0, dth_knot=dth_knot)
        ent = make_entry(cleaned)
        if ent['p95'] <= max_span48_p95:
            eligible[int(gid)] = ent
            G_out[int(gid)] = list(cleaned)
    _log(f'join_contiguous_flanks_local_z_f3d[cache] : {len(eligible)} eligible groups (>={min_sheets}f, span48 p95<={max_span48_p95}) over {sum((len(m) >= min_sheets for m in G.values()))} groups >={min_sheets}f [{time.time() - t0:.1f}s]')

    def pretest(ga, gb):
        """Pre-test; returns None (reject) or the preliminary tuple."""
        ea, eb = (eligible[ga], eligible[gb])
        bmin_a, bmax_a = ea['bbox']
        bmin_b, bmax_b = eb['bbox']
        if np.any(bmax_a + 12.0 < bmin_b) or np.any(bmax_b + 12.0 < bmin_a):
            return None
        ca, cb = (ea['cells'], eb['cells'])
        inter = len(ca & cb)
        union = len(ca | cb)
        iou_cell = inter / max(union, 1)
        ov_cell = inter / max(min(len(ca), len(cb)), 1)
        is_flank = ov_cell <= max_ov_cell and iou_cell <= max_iou_cell
        mode = 'contiguous_flank' if is_flank else 'coplanar_twin'
        va, vb = (ea['verts_sub'], eb['verts_sub'])
        dab, iab = eb['tree_sub'].query(va)
        dba, iba = ea['tree_sub'].query(vb)
        na35 = int((dab <= contact_dist_vox).sum()) * sub_stride
        nb35 = int((dba <= contact_dist_vox).sum()) * sub_stride
        req_pts = min_contact_pts if is_flank else twin_min_contact_pts
        if na35 < req_pts or nb35 < req_pts:
            return None
        p05_a = float(np.percentile(dab, 5))
        p05_b = float(np.percentile(dba, 5))
        p05_min = min(p05_a, p05_b)
        req_p05 = max_p05_vox if is_flank else twin_max_p05_vox
        if p05_min > req_p05:
            return None
        m5a = dab <= 5.0
        m5b = dba <= 5.0
        dn_ab = _contact_normal_jump_3d(va, ea['tree_sub'], vb, iab, m5a, uz_f, fx_f, fy_f)
        dn_ba = _contact_normal_jump_3d(vb, eb['tree_sub'], va, iba, m5b, uz_f, fx_f, fy_f)
        dn_sym = np.concatenate([dn_ab, -dn_ba])
        if len(dn_sym) == 0:
            return None
        med_dn3d = float(np.median(dn_sym))
        req_dn = max_contact_dn3d_vox if is_flank else twin_max_dn3d_vox
        if abs(med_dn3d) > req_dn:
            return None
        return (p05_min, -(na35 + nb35), ga, gb, mode, ov_cell, iou_cell, na35, nb35, p05_a, p05_b, med_dn3d)
    merge_log = []
    rejected_pairs = set()
    cache = {}
    n_pretests = 0
    while True:
        gids = sorted(eligible.keys(), key=lambda g: -len(eligible[g]['sids']))
        prelim = []
        for i in range(len(gids)):
            ga = gids[i]
            for j in range(i + 1, len(gids)):
                gb = gids[j]
                key = (min(ga, gb), max(ga, gb))
                if key in rejected_pairs:
                    continue
                pr = cache.get(key)
                if pr is None or (pr[2], pr[3]) != (ga, gb):
                    n_pretests += 1
                    pr = pretest(ga, gb)
                    if pr is None:
                        rejected_pairs.add(key)
                        cache.pop(key, None)
                        continue
                    cache[key] = pr
                prelim.append(pr)
        if not prelim:
            break
        prelim.sort()
        merged_one = False
        for p05_min, _, ga, gb, mode, ov_cell, iou_cell, na35, nb35, p05_a, p05_b, med_dn3d in prelim:
            ea, eb = (eligible[ga], eligible[gb])
            host, guest = (ga, gb) if len(ea['sids']) >= len(eb['sids']) else (gb, ga)
            sa, sb = (eligible[host]['sids'], eligible[guest]['sids'])
            zg_lo, zg_hi = eligible[guest]['zmm']
            z_lo, z_hi = (zg_lo - local_z_margin, zg_hi + local_z_margin)
            sa_loc = [s for s in sa if sh_zmm[s][1] >= z_lo and sh_zmm[s][0] <= z_hi]
            if len(sa_loc) < 5:
                sa_loc = sa
            s_union_loc = list(dict.fromkeys(sa_loc + sb))
            z_u = np.concatenate([POL[s][0] for s in s_union_loc])
            th_u = np.concatenate([POL[s][1] for s in s_union_loc])
            R_u = np.concatenate([POL[s][2] for s in s_union_loc])
            sf_raw = fit_robust_cyl_surface(s_union_loc, POL, z_bounds=(float(z_u.min()), float(z_u.max())), th_bounds=(float(th_u.min()), float(th_u.max())), dth_deg=0.25, dz_knot=dz_knot, dth_knot=dth_knot, lam_z=0.0002, lam_th=0.0002, lam_mix=0.0005)
            za = np.concatenate([POL[s][0] for s in sa_loc])
            tha = np.concatenate([POL[s][1] for s in sa_loc])
            Ra = np.concatenate([POL[s][2] for s in sa_loc])
            zb = np.concatenate([POL[s][0] for s in sb])
            thb = np.concatenate([POL[s][1] for s in sb])
            Rb = np.concatenate([POL[s][2] for s in sb])
            raw_a = float(np.median(np.abs(sf_raw.normal_residuals(za, tha, Ra))))
            raw_b = float(np.median(np.abs(sf_raw.normal_residuals(zb, thb, Rb))))
            if raw_a > max_joint_pspline_raw_vox or raw_b > max_joint_pspline_raw_vox:
                rejected_pairs.add((min(ga, gb), max(ga, gb)))
                continue
            sf_sm = _eval_pspline_with_local_smooth(sf_raw, z_u, th_u, R_u, sig_z=8.0, sig_th_deg=1.0)
            sm_a = float(np.median(np.abs(sf_sm.normal_residuals(za, tha, Ra))))
            sm_b = float(np.median(np.abs(sf_sm.normal_residuals(zb, thb, Rb))))
            if sm_a > max_joint_smooth_med_vox or sm_b > max_joint_smooth_med_vox:
                rejected_pairs.add((min(ga, gb), max(ga, gb)))
                continue
            sh_res = {s: abs(float(np.median(sf_sm.normal_residuals(*POL[s])))) for s in s_union_loc}
            sb_set = set(sb)
            drop_cl = set()
            for s1 in sa:
                for s2 in CL_par.get(s1, ()):
                    if s2 in sb_set and s1 not in drop_cl and (s2 not in drop_cl):
                        r1 = sh_res.get(s1, 0.5)
                        r2 = sh_res.get(s2, 0.5)
                        drop_cl.add(s2 if r1 <= r2 else s1)
            if len(drop_cl) > max(8, int(0.1 * min(len(sa), len(sb)))):
                rejected_pairs.add((min(ga, gb), max(ga, gb)))
                continue
            s_union_all = list(dict.fromkeys(sa + sb))
            s_clean = [s for s in s_union_all if s not in drop_cl]
            ent_new = make_entry(s_clean)
            if ent_new['p95'] > max_span48_p95:
                rejected_pairs.add((min(ga, gb), max(ga, gb)))
                continue
            merge_log.append({'mode': mode, 'host': int(host), 'guest': int(guest), 'n_host': len(sa), 'n_guest': len(sb), 'n_merged': len(s_clean), 'n_cl_dedup': len(drop_cl), 'p05_3d_vox': [round(p05_a, 2), round(p05_b, 2)], 'med_dn3d_contact_vox': round(med_dn3d, 2), 'joint_span48_p95_vox': round(ent_new['p95'], 2)})
            _log(f"  JOIN_F3D [{mode:17s}] g{host}({len(sa):3d}f) + g{guest}({len(sb):3d}f) -> {len(s_clean):3d}f (dedup={len(drop_cl)}) | p05={p05_min:.2f} | dn3d={med_dn3d:+.2f} | p95={ent_new['p95']:.2f} [{time.time() - t0:.0f}s, {n_pretests} pre-tests]")
            eligible.pop(guest)
            G_out.pop(guest, None)
            eligible[host] = ent_new
            G_out[host] = list(s_clean)
            rejected_pairs = {p for p in rejected_pairs if host not in p and guest not in p}
            for k in [k for k in cache if host in k or guest in k]:
                del cache[k]
            merged_one = True
            break
        if not merged_one:
            break
    del POL, eligible
    gc.collect()
    dt = round(time.time() - t0, 1)
    _log(f'join_contiguous_flanks_local_z_f3d[cache] done in {dt}s : {len(merge_log)} merges accepted ({n_pretests} pre-tests)')
    return (G_out, {'n_merges': len(merge_log), 'merges': merge_log, 'duration_s': dt, 'dth_knot': dth_knot})

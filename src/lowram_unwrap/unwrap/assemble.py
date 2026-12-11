"""Sheet assembly: lasagna-guided signed normal affinities between HercuViT sheets, signed GASP partition, then the
validated chain (flank joining, recruitment, axial/lateral bridging, island and radial-hook pruning)."""
from __future__ import annotations

import logging
import sqlite3
import time
from collections import OrderedDict, defaultdict

import numpy as np
from scipy.spatial import cKDTree

from . import geometry as geo
from .geometry import WIN_RE

LOG = logging.getLogger(__name__)
ROW_ID = 1_000_000   # global sheet id = (oz // 64) * ROW_ID + local id


def wrap180(a):
    return (a + 180.0) % 360.0 - 180.0


def _unpack(payload):
    from hercunet.meshes.asv import unpack_sheet
    return np.asarray(unpack_sheet(payload)["verts"], dtype=np.float32)


def row_path(rows_dir, oz):
    return f"{rows_dir}/row_oz{oz:05d}.asv"


class LazySheets:
    """Sheet vertices loaded row by row with an LRU of `max_rows` decoded rows (the affinity pass only needs two rows
    at a time). Same arrays as an eager load."""

    def __init__(self, rows_dir, keep_by_row, max_rows=2):
        self.rows_dir, self.keep_by_row, self.max_rows = rows_dir, keep_by_row, max_rows
        self.rows, self.n_loads = OrderedDict(), 0

    def _load(self, oz):
        keep, d = self.keep_by_row[oz], {}
        con = sqlite3.connect(f"file:{row_path(self.rows_dir, oz)}?mode=ro", uri=True)
        for sid, pl in con.execute("SELECT id, payload FROM sheets"):
            gid = (oz // 64) * ROW_ID + int(sid)
            if gid in keep:
                d[gid] = _unpack(pl)
        con.close()
        while len(self.rows) >= self.max_rows:
            self.rows.popitem(last=False)
        self.rows[oz] = d
        self.n_loads += 1

    def __getitem__(self, gid):
        oz = (gid // ROW_ID) * 64
        if oz not in self.rows:
            self._load(oz)
        self.rows.move_to_end(oz)
        return self.rows[oz][gid]


def select_sheets(rows_dir, rows, umb, theta_deg, r_range, lazy=True, sub=50, xy_box=None):
    """Sheets whose barycentre lies in the angular sector / radius range (and in `xy_box` = (x_min, x_max, y_min, y_max)
    when given). Returns (SH, WIN, nodes, subsampled vertices)."""
    uz, ux, uy = umb
    t_lo, t_hi = theta_deg
    width = (t_hi - t_lo) % 360.0 or 360.0
    WIN, nodes, keep_by_row, allv, SH = {}, [], {}, [], {}
    for oz in rows:
        con = sqlite3.connect(f"file:{row_path(rows_dir, oz)}?mode=ro", uri=True)
        keep = set()
        for sid, win, pl in con.execute("SELECT id, window, payload FROM sheets"):
            v = _unpack(pl)
            c = v.mean(axis=0)
            xu, yu = np.interp(c[2], uz, ux), np.interp(c[2], uz, uy)
            th = np.degrees(np.arctan2(c[1] - yu, c[0] - xu))
            r_c = float(np.hypot(c[0] - xu, c[1] - yu))
            in_xy = xy_box is None or (xy_box[0] <= c[0] <= xy_box[1] and xy_box[2] <= c[1] <= xy_box[3])
            if ((th - t_lo) % 360.0) <= width and r_range[0] <= r_c <= r_range[1] and in_xy:
                gid = (oz // 64) * ROW_ID + int(sid)
                WIN[gid] = win; nodes.append(gid); keep.add(gid); allv.append(v[::sub].copy())
                if not lazy:
                    SH[gid] = v
        con.close()
        keep_by_row[oz] = keep
        LOG.info(f"row z={oz}: {len(keep)} sheets in the box")
    if not nodes:
        raise RuntimeError("no HercuViT sheet in the requested box")
    return (LazySheets(rows_dir, keep_by_row) if lazy else SH), WIN, nodes, np.concatenate(allv)


class NoLas:
    """Orientation gate used without lasagna predictions: no local normal is available, so no edge is turned repulsive
    by an orientation disagreement (the distance / overlap gates and the cannot-link constraints still apply)."""

    def query_point_outward(self, p):
        return np.zeros(3), False


class LasagnaBox:
    """Lasagna normal field (nx, ny, grad_mag) on a level-0 box, read from the level-2 OME-Zarr predictions,
    oriented outwards from the centre line."""

    def __init__(self, nx_arr, ny_arr, gm_arr, z0, z1, y0, y1, x0, x1, uz, ux, uy, gm_scale=1000.0):
        self.z0, self.y0, self.x0 = z0 // 4, y0 // 4, x0 // 4
        Z1, Y1, X1 = -(-z1 // 4), -(-y1 // 4), -(-x1 // 4)
        self.ch = {}
        for name, arr in (("nx", nx_arr), ("ny", ny_arr), ("grad_mag", gm_arr)):
            self.ch[name] = arr.read(self.z0, Z1, self.y0, Y1, self.x0, X1)
            LOG.debug(f"lasagna {name} {self.ch[name].shape}")
        self.uz, self.ux, self.uy, self.gm_scale = uz, ux, uy, gm_scale

    def query_point_outward(self, p):
        sh = self.ch["nx"].shape
        iz = int(np.clip(round(p[2] / 4.0) - self.z0, 0, sh[0] - 1))
        iy = int(np.clip(round(p[1] / 4.0) - self.y0, 0, sh[1] - 1))
        ix = int(np.clip(round(p[0] / 4.0) - self.x0, 0, sh[2] - 1))
        vx = (float(self.ch["nx"][iz, iy, ix]) - 127.5) / 127.5
        vy = (float(self.ch["ny"][iz, iy, ix]) - 127.5) / 127.5
        gm = float(self.ch["grad_mag"][iz, iy, ix]) / self.gm_scale
        nrm = float(np.hypot(vx, vy))
        if not (nrm > 0.25 and gm >= 0.030):
            return np.zeros(3), False
        vx, vy = vx / nrm, vy / nrm
        xu, yu = np.interp(p[2], self.uz, self.ux), np.interp(p[2], self.uz, self.uy)
        s = 1.0 if vx * (p[0] - xu) + vy * (p[1] - yu) >= 0 else -1.0
        return np.array([vx * s, vy * s, 0.0]), True


def affinities(SH, WIN, uz, ux, uy, las, stride=64, fov=128, dist_tol=3.5, min_pts=25, max_near=25.0,
               gate_forbid_pos_dn=2.5, gate_repulse_dn=5.0, gate_tan_ov=10.0, tan_pair_tol=8.0, las_cos_min=0.707, skip_set=None):
    E_geo, CL_par = {}, defaultdict(set)
    w_orig = {w: tuple(map(int, WIN_RE.match(w).groups())) for w in set(WIN.values())}
    by_win = defaultdict(list)
    for sid, w in WIN.items():
        by_win[w].append(sid)
    for w, sids in by_win.items():
        s = sorted(sids)
        for i in range(len(s)):
            for j in range(i + 1, len(s)):
                CL_par[s[i]].add(s[j]); CL_par[s[j]].add(s[i])
    by_orig = {o: w for w, o in w_orig.items()}
    n_pairs = n_blk = n_rep = n_tilt = 0
    las_angles = []
    t0 = time.time()
    wins_list = sorted(by_win.keys())
    for idx, wa in enumerate(wins_list):
        za, ya, xa = w_orig[wa]
        for dz in (0, stride):
            for dy in (-stride, 0, stride):
                for dx in (-stride, 0, stride):
                    if dz == 0 and (dy, dx) <= (0, 0):
                        continue                      # each pair once (lexicographic order)
                    wb = by_orig.get((za + dz, ya + dy, xa + dx))
                    if wb is None:
                        continue
                    if skip_set is not None and all(s in skip_set for s in by_win[wa]) and all(s in skip_set for s in by_win[wb]):
                        continue                      # all pairs already computed
                    zb, yb, xb = za + dz, ya + dy, xa + dx
                    oz0, oz1 = max(za, zb), min(za + fov, zb + fov)
                    oy0, oy1 = max(ya, yb), min(ya + fov, yb + fov)
                    ox0, ox1 = max(xa, xb), min(xa + fov, xb + fov)
                    n_pairs += 1

                    def sub(ws):
                        out = {}
                        for s in by_win[ws]:
                            v = SH[s]
                            m = (v[:, 0] >= ox0) & (v[:, 0] < ox1) & (v[:, 1] >= oy0) & (v[:, 1] < oy1) & (v[:, 2] >= oz0) & (v[:, 2] < oz1)
                            if int(m.sum()) >= min_pts:
                                out[s] = v[m]
                        return out
                    sub_a = sub(wa)
                    if not sub_a:
                        continue
                    sub_b = sub(wb)
                    if not sub_b:
                        continue
                    ta = {s: cKDTree(v) for s, v in sub_a.items()}
                    tb = {s: cKDTree(v) for s, v in sub_b.items()}
                    bba = {s: (v.min(0), v.max(0)) for s, v in sub_a.items()}
                    bbb = {s: (v.min(0), v.max(0)) for s, v in sub_b.items()}
                    for sa, va in sub_a.items():
                        lo_a, hi_a = bba[sa]
                        for sb, vb in sub_b.items():
                            if skip_set is not None and sa in skip_set and sb in skip_set:
                                continue
                            lo_b, hi_b = bbb[sb]
                            if np.any(lo_a > hi_b + max_near) or np.any(lo_b > hi_a + max_near):
                                continue
                            dab, iab = tb[sb].query(va)
                            dba, iba = ta[sa].query(vb)
                            if min(float(dab.min()), float(dba.min())) > max_near:
                                continue
                            f_sym = 0.5 * (float(np.mean(dab <= dist_tol)) + float(np.mean(dba <= dist_tol)))
                            w0 = (f_sym - 0.5) * 4.0
                            p_ref = va if len(va) >= len(vb) else vb
                            p_mean = (0.5 * (va.mean(axis=0) + vb.mean(axis=0))).astype(np.float64)
                            c = p_ref.astype(np.float64) - p_ref.mean(axis=0).astype(np.float64)
                            _, ev = np.linalg.eigh((c.T @ c) / max(len(c), 1))
                            n_loc, t1, t2 = ev[:, 0].copy(), ev[:, 1].copy(), ev[:, 2].copy()
                            n_las, las_ok = las.query_point_outward(p_mean)
                            tilted = False
                            if las_ok:
                                nxy = float(np.hypot(n_loc[0], n_loc[1]))
                                if nxy > 0.25:
                                    dot_l = float(n_loc[0] * n_las[0] + n_loc[1] * n_las[1])
                                    if dot_l < 0.0:
                                        n_loc = -n_loc; dot_l = -dot_l
                                    cos_l = min(1.0, dot_l / nxy)
                                    las_angles.append(float(np.degrees(np.arccos(cos_l))))
                                    if cos_l < las_cos_min:
                                        tilted = True
                                        n_loc = n_las.copy(); t1 = np.array([-n_las[1], n_las[0], 0.0]); t2 = np.array([0.0, 0.0, 1.0])
                                else:
                                    tilted = True
                                    n_loc = n_las.copy(); t1 = np.array([-n_las[1], n_las[0], 0.0]); t2 = np.array([0.0, 0.0, 1.0])
                            else:
                                xu = float(np.interp(p_mean[2], uz, ux)); yu = float(np.interp(p_mean[2], uz, uy))
                                if float(n_loc[0] * (p_mean[0] - xu) + n_loc[1] * (p_mean[1] - yu)) < 0.0:
                                    n_loc = -n_loc
                            pt1_a, pt1_b = va @ t1, vb @ t1
                            pt2_a, pt2_b = va @ t2, vb @ t2
                            ov1 = float(min(pt1_a.max(), pt1_b.max()) - max(pt1_a.min(), pt1_b.min()))
                            ov2 = float(min(pt2_a.max(), pt2_b.max()) - max(pt2_a.min(), pt2_b.min()))
                            dna = (va - vb[iab]) @ n_loc
                            dta = np.sqrt(np.maximum(0.0, dab * dab - dna * dna))
                            dnb = (va[iba] - vb) @ n_loc
                            dtb = np.sqrt(np.maximum(0.0, dba * dba - dnb * dnb))
                            m_a, m_b = dta <= tan_pair_tol, dtb <= tan_pair_tol
                            n_ov = int(m_a.sum()) + int(m_b.sum())
                            if n_ov >= 10:
                                dn_mean = float((dna[m_a].sum() + dnb[m_b].sum()) / n_ov)
                            elif ov1 > gate_tan_ov and ov2 > gate_tan_ov:
                                dn_mean = float(np.median(va @ n_loc) - np.median(vb @ n_loc))
                            else:
                                dn_mean = None
                            w = w0
                            if tilted and w > 0.0:
                                w = -1.0; n_tilt += 1
                            elif dn_mean is not None:
                                adn = abs(dn_mean)
                                if adn >= gate_repulse_dn:
                                    w = min(w, -2.0); n_rep += 1
                                elif adn > gate_forbid_pos_dn and w > 0.0:
                                    w = -0.5; n_blk += 1
                            E_geo[(min(sa, sb), max(sa, sb))] = float(w)
        if (idx + 1) % 500 == 0:
            LOG.debug(f"affinities: {idx+1}/{len(wins_list)} windows, {len(E_geo)} edges ({time.time()-t0:.0f}s)")
    stats = {"n_edges": len(E_geo), "n_pos": int(sum(1 for w in E_geo.values() if w > 0)), "n_win_pairs": n_pairs,
             "n_blk": n_blk, "n_rep": n_rep, "n_tilt": n_tilt,
             "las_med_deg": round(float(np.median(las_angles)), 2) if las_angles else None, "duration_s": round(time.time() - t0, 1)}
    return E_geo, CL_par, stats

def gasp_groups(nodes, WIN, E, CL):
    """Signed GASP with cannot-link between sheets of the same window."""
    E = dict(E)
    for a, bs in CL.items():
        for b in bs:
            if a < b:
                E[(a, b)] = -4.0
    lab, n_merges = geo.solve_gasp(list(nodes), WIN, E, theta=0.0, cl_mode="parallel", cl_pairs=CL)
    G = defaultdict(list)
    for s, g in lab.items():
        G[g].append(s)
    return lab, G, n_merges


def assemble(SH, lab_par, G0, CL_par, umb, z_band, tag="W"):
    """Validated assembly chain (same parameters as the development runs). Returns {wrap_name: [sheet ids]}."""
    uz, ux, uy = umb
    G_joined, _ = geo.join_contiguous_flanks_local_z_f3d_cached(
        G0, SH, CL_par, uz, ux, uy,
        min_sheets=15, max_span48_p95=7.2, max_ov_cell=0.35, max_iou_cell=0.22,
        min_contact_pts=25, contact_dist_vox=3.5, max_p05_vox=2.8,
        max_contact_dn3d_vox=2.5, max_joint_smooth_med_vox=0.85,
        max_joint_pspline_raw_vox=1.80, dz_knot=110.0, dth_knot=6.0)
    LOG.info(f"flank joining: {len(G_joined)} groups")
    rec_list, th_med_p3, _ = geo.prune_and_recruit_local_z_locked_v3_fast3(
        G_joined, SH, CL_par, uz, ux, uy,
        min_seed_sheets=45, min_sib_sheets=15,
        prune_med_thr=3.5, recruit_med_thr=2.5, recruit_p90_thr=4.0,
        dz_knot_fixed=110.0, dth_knot_fixed=5.0,
        real_sup_3d_vox=45.0, phase2_sup_3d_vox=85.0, max_recruit_gap_vox=140.0,
        min_3d_clear_vox=4.5, min_other_sheets_3d=80, min_major_sheets_decontam=120)
    spires_pre = {f"{tag}{i + 1:03d}_g{sp['seed_gid']}": list(sp["sids"]) for i, sp in enumerate(rec_list)}
    LOG.info(f"prune + recruit: {len(spires_pre)} wraps")
    if not spires_pre:
        return {}, {"n_wraps_pre": 0}
    POL = geo.precompute_sheet_polar(SH, uz, ux, uy, th_med_p3)
    info = {"n_wraps_pre": len(spires_pre)}
    try:
        spires_ax, _ = geo.bridge_pinched_spire_from_neighbors_v3(
            spires_pre, lab_par, SH, POL, CL_par,
            cap_max_sheets=130, cap_max_zspan_vox=1700.0,
            min_target_sheets=90, min_stop_gap_vox=200.0, anchor_height_vox=480.0,
            guide_min_ext_sheets=20, guide_min_anc_sheets=16,
            guide_dn_range=(5.0, 22.0), guide_sup_dist_3d_vox=45.0,
            min_bridge_gain=12, dz_knot=110.0, dth_knot=5.0)
    except ValueError as e:      # no main column tall enough for axial bridging (short tiles)
        LOG.info(f"axial bridging skipped: {e}")
        spires_ax, info["axial_bridging"] = spires_pre, "skipped"
    spires_lat, _ = geo.bridge_lateral_flanks_z_banded_v3(
        spires_ax, lab_par, SH, POL, CL_par, uz, ux, uy,
        z_bands=(tuple(z_band),),
        flap_max_sheets=85, flap_max_thspan_deg=45.0,
        min_target_sheets=90, min_band_sheets=35, min_anc_sheets=8,
        guide_min_ext_sheets=12, guide_min_anc_sheets=8,
        guide_sup_dist_3d_vox=45.0, min_stop_gap_deg=3.5,
        anchor_width_deg=18.0, local_anchor_deg=24.0,
        dth_knot=5.0, dz_knot=110.0, min_bridge_gain=6,
        glob_min_anc_sheets=14, glob_guide_min_ext_sheets=18, glob_guide_min_anc_sheets=14,
        glob_min_bridge_gain=8, min_keep_flap=45, cos_a_min=0.35)
    spires_isl, _ = geo.prune_detached_geodesic_islands_3d(
        spires_lat, SH, min_spire_sheets=70, edge_dist_vox=90.0, max_island_sheets=6, min_sep_vox=130.0)
    spires_hooks_in = dict(spires_isl)
    spires_final, hook_info = geo.prune_border_radial_hooks_v4(
        spires_isl, SH, POL, uz, ux, uy,
        min_spire_sheets=70, min_neighbor_sheets=90, min_neighbor_ratio=0.55,
        dn_range=(5.0, 22.0), sup_dist_3d_vox=38.0,
        fringe_z_vox=200.0, fringe_th_deg=9.0,
        local_z_win_vox=360.0, local_th_win_deg=16.0, min_local_sheets=5,
        max_dn_dev_vox=6.5, min_same_side_vox=2.0,
        dz_knot=110.0, dth_knot=5.0, cos_a_min=0.35,
        island_edge_dist_vox=90.0, island_max_sheets=6, island_min_sep_vox=130.0)
    info["n_wraps_final"] = len(spires_final)
    info["before_hook_pruning"] = {k: [int(s) for s in v] for k, v in spires_hooks_in.items()}
    LOG.info(f"final wraps: {len(spires_final)} (>= 70 sheets)")
    return spires_final, info

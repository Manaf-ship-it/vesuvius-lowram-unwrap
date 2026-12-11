"""Ink readers and CT-ridge registration: 2D/3D ink networks, sliding-window inference with TTA, sub-voxel ridge detection and P-spline Huber fit of the normal offset."""
import inspect
import math
import numpy as np
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage as ndi
from scipy import sparse
from scipy.interpolate import BSpline
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from torch import nn
from torch.nn import functional as F
import logging


_LOGGER = logging.getLogger(__name__)



def _log(*args):
    _LOGGER.debug(' '.join((str(a) for a in args)))



def _diff_mat(k, order):
    D = np.eye(k)
    for _ in range(order):
        D = np.diff(D, axis=0)
    return D



def detect_ct_ridge_grid(sv: np.ndarray, mask_valid: np.ndarray, *, step: int=20, sigma_k: float=1.2, max_valley: float=6.0, min_peak_val: float=45.0, min_prom: float=4.0, prior_sigma: float=5.0, k_lim: float=7.0):
    D, H, W = sv.shape
    assert D == 31
    nr, nc = (H // step, W // step)
    mv_c = mask_valid[:nr * step, :nc * step].reshape(nr, step, nc, step)
    cnt = mv_c.sum(axis=(1, 3)).astype(np.float32)
    valid_blk = cnt >= 0.5 * step * step
    prof = np.zeros((D, nr, nc), dtype=np.float32)
    inv_cnt = 1.0 / np.maximum(cnt, 1.0)
    for ki in range(D):
        sl = sv[ki, :nr * step, :nc * step].reshape(nr, step, nc, step)
        prof[ki] = (sl * mv_c).sum(axis=(1, 3), dtype=np.float32) * inv_cnt
    prof_s = ndi.gaussian_filter1d(prof, sigma=sigma_k, axis=0, mode='nearest')
    rs_l, cs_l, ks_l, ws_l = ([], [], [], [])
    k_grid = np.full((nr, nc), np.nan, dtype=np.float32)
    for ir in range(nr):
        r_pos = ir * step + 0.5 * (step - 1)
        for ic in range(nc):
            if not valid_blk[ir, ic]:
                continue
            p = prof_s[:, ir, ic]
            best_sc = -1.0
            best_k = np.nan
            best_prom = 0.0
            for idx in range(9, 22):
                if p[idx] < p[idx - 1] or p[idx] < p[idx + 1]:
                    continue
                if p[idx] < min_peak_val:
                    continue
                lo_i = min(15, idx)
                hi_i = max(15, idx)
                valley = float(min(p[15], p[idx]) - p[lo_i:hi_i + 1].min())
                if valley > max_valley:
                    continue
                min_l = float(p[max(0, idx - 7):idx].min())
                min_r = float(p[idx + 1:min(31, idx + 8)].min())
                prom = float(p[idx] - 0.5 * (min_l + min_r))
                if prom < min_prom:
                    continue
                k_m = idx - 15
                sc = prom * float(np.exp(-0.5 * (k_m / prior_sigma) ** 2))
                if sc > best_sc:
                    denom = float(p[idx - 1] - 2.0 * p[idx] + p[idx + 1])
                    if denom < -1e-06:
                        d_sub = float(np.clip(0.5 * (p[idx - 1] - p[idx + 1]) / denom, -0.5, 0.5))
                    else:
                        d_sub = 0.0
                    best_k = float(np.clip(k_m + d_sub, -k_lim, k_lim))
                    best_sc = sc
                    best_prom = prom
            if np.isfinite(best_k):
                k_grid[ir, ic] = best_k
                rs_l.append(r_pos)
                cs_l.append(ic * step + 0.5 * (step - 1))
                ks_l.append(best_k)
                ws_l.append(float(np.clip(best_prom / 25.0, 0.2, 2.0)))
    return (np.asarray(rs_l, dtype=np.float64), np.asarray(cs_l, dtype=np.float64), np.asarray(ks_l, dtype=np.float64), np.asarray(ws_l, dtype=np.float64), k_grid, int(valid_blk.sum()))



def _solve_spd_sparse(H_mat, rhs, x0=None):
    m = H_mat.shape[0]
    if m <= 10000:
        return spsolve(H_mat.tocsc(), rhs)
    diag = np.maximum(H_mat.diagonal(), 1e-08)
    M_op = LinearOperator((m, m), matvec=lambda v: v / diag, dtype=np.float64)
    cg_params = inspect.signature(cg).parameters
    kw = {'x0': x0, 'maxiter': 3000, 'M': M_op}
    if 'rtol' in cg_params:
        kw['rtol'] = 1e-06
        kw['atol'] = 0.0
    else:
        kw['tol'] = 1e-06
    x, info = cg(H_mat, rhs, **kw)
    if info != 0:
        _log(f'    [WARN] CG info={info}, fallback spsolve')
        return spsolve(H_mat.tocsc(), rhs)
    return x



def fit_delta_k_pspline_huber(rs: np.ndarray, cs: np.ndarray, ks: np.ndarray, w_prior: np.ndarray, H: int, W: int, mask_valid: np.ndarray, *, knot_step: float=20.0, max_grad_lim: float=0.12, k_lim: float=7.0, delta_huber: float=1.5, n_iter: int=8):
    t0 = time.time()
    r0, r1 = (0.0, float(H - 1))
    c0, c1 = (0.0, float(W - 1))
    n = len(rs)
    nr_int = max(4, int(round((r1 - r0) / knot_step)))
    nc_int = max(4, int(round((c1 - c0) / knot_step)))
    tr = np.concatenate([np.full(4, r0), np.linspace(r0, r1, nr_int + 2)[1:-1], np.full(4, r1)])
    tc = np.concatenate([np.full(4, c0), np.linspace(c0, c1, nc_int + 2)[1:-1], np.full(4, c1)])
    Br = BSpline.design_matrix(np.clip(rs, r0, r1), tr, 3).tocsr()
    Bc = BSpline.design_matrix(np.clip(cs, c0, c1), tc, 3).tocsr()
    kr, kc = (Br.shape[1], Bc.shape[1])
    m = kr * kc
    if Br.nnz == 4 * n and Bc.nnz == 4 * n:
        ir = Br.indices.reshape(n, 4)
        vr = Br.data.reshape(n, 4)
        ic = Bc.indices.reshape(n, 4)
        vc = Bc.data.reshape(n, 4)
        cols = (ir[:, :, None] * kc + ic[:, None, :]).reshape(-1)
        vals = (vr[:, :, None] * vc[:, None, :]).reshape(-1)
        indptr = np.arange(0, (n + 1) * 16, 16, dtype=np.int32)
        A = sparse.csr_matrix((vals, cols, indptr), shape=(n, m))
    else:
        rows_l, cols_l, vals_l = ([], [], [])
        for i in range(n):
            cr_i = Br.indices[Br.indptr[i]:Br.indptr[i + 1]]
            vr_i = Br.data[Br.indptr[i]:Br.indptr[i + 1]]
            cc_i = Bc.indices[Bc.indptr[i]:Bc.indptr[i + 1]]
            vc_i = Bc.data[Bc.indptr[i]:Bc.indptr[i + 1]]
            cc = (cr_i[:, None] * kc + cc_i[None, :]).ravel()
            vv = (vr_i[:, None] * vc_i[None, :]).ravel()
            rows_l.append(np.full(len(cc), i, dtype=np.int32))
            cols_l.append(cc)
            vals_l.append(vv)
        A = sparse.csr_matrix((np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))), shape=(n, m))
    At = A.T.tocsr()
    Dr1 = sparse.csr_matrix(_diff_mat(kr, 1))
    Dc1 = sparse.csr_matrix(_diff_mat(kc, 1))
    Dr2 = sparse.csr_matrix(_diff_mat(kr, 2))
    Dc2 = sparse.csr_matrix(_diff_mat(kc, 2))
    P1 = sparse.kron(Dr1.T @ Dr1, sparse.eye(kc, format='csr'), format='csr') + sparse.kron(sparse.eye(kr, format='csr'), Dc1.T @ Dc1, format='csr')
    P2 = sparse.kron(Dr2.T @ Dr2, sparse.eye(kc, format='csr'), format='csr') + sparse.kron(sparse.eye(kr, format='csr'), Dc2.T @ Dc2, format='csr') + 2.0 * sparse.kron(Dr1.T @ Dr1, Dc1.T @ Dc1, format='csr')
    eye_m = sparse.eye(m, format='csr')
    r_vec = np.arange(H, dtype=np.float64)
    c_vec = np.arange(W, dtype=np.float64)
    Br_g = BSpline.design_matrix(r_vec, tr, 3)
    Bc_g = BSpline.design_matrix(c_vec, tc, 3)
    lam1, lam2 = (0.25, 1.5)
    c_sol = np.full(m, float(np.median(ks)), dtype=np.float64)
    dk_map = None
    max_grad = 999.0
    p99_grad = 999.0
    res_med = 999.0
    for attempt in range(9):
        P = (lam1 * P1 + lam2 * P2 + 1e-05 * eye_m).tocsr()
        w_h = np.ones(n, dtype=np.float64)
        for it_i in range(n_iter):
            w_tot = w_prior * w_h
            H_mat = (At @ sparse.diags(w_tot, format='csr') @ A + P).tocsr()
            rhs = At @ (w_tot * ks)
            c_sol = _solve_spd_sparse(H_mat, rhs, x0=c_sol)
            res = np.abs(ks - A @ c_sol)
            if it_i < 2:
                w_h = np.where(res <= 2.5, 1.0, 2.5 / np.maximum(res, 1e-06))
            else:
                w_h = np.where(res <= delta_huber, 1.0, np.where(res <= 4.5, delta_huber / np.maximum(res, 1e-06), 0.02))
        C = c_sol.reshape(kr, kc)
        dk_raw = (Bc_g @ (Br_g @ C).T).T
        dk_map = np.clip(dk_raw, -k_lim, k_lim).astype(np.float32)
        gr = np.gradient(dk_map, axis=0)
        gc_ = np.gradient(dk_map, axis=1)
        gmag = np.hypot(gr, gc_)
        g_mv = gmag[mask_valid]
        max_grad = float(g_mv.max())
        p99_grad = float(np.percentile(g_mv, 99.0))
        res_med = float(np.median(np.abs(ks - A @ c_sol)))
        _log(f'    P-spline attempt={attempt} (kr={kr}, kc={kc}, m={m}, lam1={lam1:.2f}, lam2={lam2:.2f}): max|grad|={max_grad:.4f} (p99={p99_grad:.4f}), res_med={res_med:.3f} vox')
        if max_grad <= max_grad_lim:
            break
        lam1 *= 2.0
        lam2 *= 2.0
    info = {'knot_step_px': knot_step, 'grid_knots': [int(kr), int(kc)], 'n_basis': int(m), 'n_obs': int(n), 'lam1_final': round(lam1, 4), 'lam2_final': round(lam2, 4), 'res_obs_med_vox': round(res_med, 3), 'max_grad_vox_per_px': round(max_grad, 4), 'p99_grad_vox_per_px': round(p99_grad, 4), 'dk_p05_p50_p95_vox': [round(float(x), 3) for x in np.percentile(dk_map[mask_valid], [5, 50, 95])], 'dk_min_max_vox': [round(float(dk_map[mask_valid].min()), 3), round(float(dk_map[mask_valid].max()), 3)], 'fit_duration_s': round(time.time() - t0, 2)}
    return (dk_map, info)


CH = (32, 64, 128, 256, 320, 320)


BLOCKS = (1, 3, 4, 6, 6, 6)



class ConvNormAct(nn.Module):

    def __init__(self, ci, co, k, stride=1, act=True, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(ci, co, k, stride=stride, padding=k // 2, bias=bias)
        self.norm = nn.InstanceNorm2d(co, affine=True, eps=1e-05)
        self.act = nn.LeakyReLU(0.01, inplace=True) if act else nn.Identity()

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))



class BasicBlockD(nn.Module):

    def __init__(self, ci, co, stride):
        super().__init__()
        self.conv1 = ConvNormAct(ci, co, 3, stride, act=True)
        self.conv2 = ConvNormAct(co, co, 3, 1, act=False)
        if ci != co:
            self.skip = nn.Sequential(nn.AvgPool2d(stride) if stride > 1 else nn.Identity(), ConvNormAct(ci, co, 1, 1, act=False, bias=False))
        elif stride > 1:
            self.skip = nn.AvgPool2d(stride)
        else:
            self.skip = nn.Identity()
        self.act = nn.LeakyReLU(0.01, inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))



class Stage(nn.Module):

    def __init__(self, ci, co, n, stride):
        super().__init__()
        self.blocks = nn.Sequential(*[BasicBlockD(ci if i == 0 else co, co, stride if i == 0 else 1) for i in range(n)])

    def forward(self, x):
        return self.blocks(x)



class Encoder(nn.Module):

    def __init__(self, cin, ch=CH, blocks=BLOCKS):
        super().__init__()
        self.stem = nn.Module()
        self.stem.convs = nn.ModuleList([ConvNormAct(cin, ch[0], 3)])
        self.stages = nn.ModuleList([Stage(ch[0] if i == 0 else ch[i - 1], ch[i], blocks[i], 1 if i == 0 else 2) for i in range(len(ch))])

    def forward(self, x):
        x = self.stem.convs[0](x)
        skips = []
        for s in self.stages:
            x = s(x)
            skips.append(x)
        return skips



class DecStage(nn.Module):

    def __init__(self, ci, co):
        super().__init__()
        self.convs = nn.ModuleList([ConvNormAct(ci, co, 3)])

    def forward(self, x):
        return self.convs[0](x)



class Decoder(nn.Module):

    def __init__(self, ch=CH):
        super().__init__()
        n = len(ch)
        self.transpconvs = nn.ModuleList([nn.ConvTranspose2d(ch[n - 1 - i], ch[n - 2 - i], 2, 2) for i in range(n - 1)])
        self.stages = nn.ModuleList([DecStage(2 * ch[n - 2 - i], ch[n - 2 - i]) for i in range(n - 1)])

    def forward(self, skips):
        x = skips[-1]
        for i, (t, s) in enumerate(zip(self.transpconvs, self.stages)):
            x = t(x)
            x = s(torch.cat([x, skips[-2 - i]], 1))
        return x



class DepthFusion(nn.Module):

    def __init__(self, c=16, combine='attn_max'):
        super().__init__()
        self.combine = combine
        self.features = nn.Sequential(nn.Conv3d(1, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, True), nn.Conv3d(c, c, 3, padding=1, bias=False), nn.InstanceNorm3d(c, affine=True), nn.LeakyReLU(0.01, True))
        self.attention_logits = nn.Conv3d(c, 1, 1)

    def forward(self, x):
        f = self.features(x)
        w = torch.softmax(self.attention_logits(f), dim=2)
        att = (f * w).sum(2)
        other = {'max': f.amax(2), 'mean': f.mean(2)}
        a, b = self.combine.split('_')
        parts = {'attn': att, **other}
        return torch.cat([parts[a], parts[b]], 1)



class Net(nn.Module):

    def __init__(self):
        super().__init__()
        self.shared_encoder = Encoder(32)
        self.shared_decoder = Decoder()
        self.task_heads = nn.ModuleDict({'ink': nn.Conv2d(CH[0], 1, 1)})



class OfficialInkNet(nn.Module):

    def __init__(self, combine='attn_max'):
        super().__init__()
        self.depth_fusion = DepthFusion(16, combine)
        self.network = Net()

    def forward(self, x):
        f = self.depth_fusion(x)
        return self.network.task_heads['ink'](self.network.shared_decoder(self.network.shared_encoder(f)))



def load_ink_model(path, device):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = ck['model'] if isinstance(ck, dict) and 'model' in ck else ck
    cfg = ck.get('config', {}) if isinstance(ck, dict) else {}
    sd = {k.replace('module.', ''): v.float() for k, v in sd.items() if '.all_modules.' not in k}
    m = OfficialInkNet('attn_max')
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'Load mismatch for {path}: missing={len(missing)}, unexpected={len(unexpected)}')
    m.to(device).eval()
    return (m, cfg)



def normalize_robust(patch):
    arr = np.asarray(patch, dtype=np.float32).copy()
    std_pre = float(np.std(arr))
    min_pre = float(np.min(arr))
    max_pre = float(np.max(arr))
    lo, hi = np.percentile(arr, (1.0, 99.0))
    np.clip(arr, float(lo), float(hi), out=arr)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    scaled = 1.4826 * mad
    if not np.isfinite(scaled) or scaled < 1e-06:
        span = float(hi - lo)
        for cand in (abs(std_pre), abs(span) / 2.0, abs(max_pre - min_pre) / 2.0):
            if np.isfinite(cand) and cand >= 1e-06:
                scaled = cand
                break
        else:
            scaled = 1.0
    arr -= med
    arr /= scaled
    return arr



def normalize_robust_u8_exact(patch_u8):
    if patch_u8.dtype != np.uint8:
        return normalize_robust(patch_u8)
    bc = np.bincount(patch_u8.ravel(), minlength=256)
    tot = patch_u8.size
    cdf = np.cumsum(bc)
    lo = float(np.searchsorted(cdf, 0.01 * (tot - 1) + 1e-09))
    hi = float(np.searchsorted(cdf, 0.99 * (tot - 1) + 1e-09))
    bc2 = bc.copy()
    ilo, ihi = (int(lo), int(hi))
    bc2[ilo] += bc2[:ilo].sum()
    bc2[:ilo] = 0
    bc2[ihi] += bc2[ihi + 1:].sum()
    bc2[ihi + 1:] = 0
    cdf2 = np.cumsum(bc2)
    m1 = np.searchsorted(cdf2, (tot - 1) // 2 + 1)
    m2 = np.searchsorted(cdf2, tot // 2 + 1)
    med = 0.5 * (m1 + m2)
    vals = np.arange(256, dtype=np.float32)
    d = np.abs(vals - med)
    ord_ = np.argsort(d)
    ds = d[ord_]
    cs = np.cumsum(bc2[ord_])
    a1 = ds[np.searchsorted(cs, (tot - 1) // 2 + 1)]
    a2 = ds[np.searchsorted(cs, tot // 2 + 1)]
    mad = 1.4826 * 0.5 * (a1 + a2)
    if mad < 1e-06:
        return normalize_robust(patch_u8)
    return (np.clip(patch_u8.astype(np.float32), lo, hi) - med) / mad



def _tile_starts(length, patch, stride):
    if length <= patch:
        return [0]
    starts = list(range(0, length - patch + 1, stride))
    if starts[-1] != length - patch:
        starts.append(length - patch)
    return starts



def infer_fast_tta4(model, vol_17, device, patch=256, overlap=0.5, batch_size=12, tta4=True, use_bf16=True):
    from ..util import amp_dtype
    amp = amp_dtype(device) if use_bf16 else None
    D, H, W = vol_17.shape
    assert D == 17, f'Expected depth 17, got {D}'
    stride = max(1, int(round(patch * (1.0 - overlap))))
    pad_h = max(0, patch - H)
    pad_w = max(0, patch - W)
    vol_p = np.pad(vol_17, ((0, 0), (0, pad_h), (0, pad_w)), mode='constant', constant_values=0) if pad_h or pad_w else vol_17
    Hp, Wp = (vol_p.shape[1], vol_p.shape[2])
    ys = _tile_starts(Hp, patch, stride)
    xs = _tile_starts(Wp, patch, stride)
    coords = [(y, x) for y in ys for x in xs]
    h1 = np.hanning(patch + 2)[1:-1].astype(np.float32)
    win = np.outer(h1, h1).astype(np.float32)
    acc = np.zeros((Hp, Wp), dtype=np.float32)
    wsum = np.zeros((Hp, Wp), dtype=np.float32)
    ks = (0, 1, 2, 3) if tta4 else (0,)
    with torch.inference_mode():
        for i in range(0, len(coords), batch_size):
            bc = coords[i:i + batch_size]
            arr = np.empty((len(bc), 1, D, patch, patch), dtype=np.float32)
            for bi, (y, x) in enumerate(bc):
                arr[bi, 0] = normalize_robust_u8_exact(vol_p[:, y:y + patch, x:x + patch])
            xb = torch.from_numpy(arr).to(device)
            acc_p = None
            for k in ks:
                xt = torch.rot90(xb, k, dims=(3, 4)) if k else xb
                with torch.autocast('cuda', dtype=amp or torch.float32, enabled=amp is not None):
                    pt = torch.sigmoid(model(xt).float())
                if k:
                    pt = torch.rot90(pt, -k, dims=(2, 3))
                acc_p = pt if acc_p is None else acc_p + pt
            probs = (acc_p / float(len(ks))).cpu().numpy()[:, 0]
            for (y, x), p in zip(bc, probs):
                acc[y:y + patch, x:x + patch] += p * win
                wsum[y:y + patch, x:x + patch] += win
    return (acc / np.maximum(wsum, 1e-06))[:H, :W]



def stroke_sharpness_metrics(prob: np.ndarray, mask: np.ndarray):
    m_er = ndi.binary_erosion(mask, iterations=16)
    if int(m_er.sum()) < 1000:
        m_er = mask
    vals = prob[m_er]
    p50 = float(np.percentile(vals, 50))
    p99 = float(np.percentile(vals, 99))
    p995 = float(np.percentile(vals, 99.5))
    frac25 = float(np.mean(vals > 0.25))
    frac40 = float(np.mean(vals > 0.4))
    contraste = p995 - p50
    p_fill = np.where(mask, prob, p50).astype(np.float32)
    dog = ndi.gaussian_filter(p_fill, 3.0) - ndi.gaussian_filter(p_fill, 12.0)
    dog_std = float(np.std(dog[m_er]))
    return {'p50': round(p50, 4), 'p99': round(p99, 4), 'p995': round(p995, 4), 'frac_gt025': round(frac25, 4), 'frac_gt040': round(frac40, 4), 'contrast': round(contraste, 4), 'dog_std': round(dog_std, 5), 'stroke_score': round(contraste * dog_std, 5)}



def slice_17_from_31(sv31: np.ndarray, dz: int, reverse: bool=False) -> np.ndarray:
    c = 15 + dz
    sub = sv31[c - 8:c + 9]
    if reverse:
        sub = sub[::-1].copy()
    return sub



def norm(channels):
    return nn.GroupNorm(math.gcd(32, channels), channels)



class ResidualBlock(nn.Module):

    def __init__(self, channels, dropout):
        super().__init__()
        self.branch = nn.Sequential(norm(channels), nn.SiLU(), nn.Conv3d(channels, channels, 3, padding=1, bias=False), norm(channels), nn.SiLU(), nn.Dropout3d(dropout), nn.Conv3d(channels, channels, 3, padding=1, bias=False))

    def forward(self, x):
        return x + self.branch(x)



class DeepResidualUNet(nn.Module):

    def __init__(self, deeper=False):
        super().__init__()
        widths = [48, 96, 192, 384, 640]
        counts = [3, 4, 6, 8, 10] if deeper else [2, 3, 4, 5, 6]
        drops = [0.05, 0.1, 0.15, 0.2, 0.3] if deeper else [0.02, 0.05, 0.1, 0.15, 0.2]
        decoder_counts = [4, 4, 3, 3] if deeper else [3, 3, 2, 2]
        self.stem = nn.Conv3d(1, widths[0], 3, padding=1, bias=False)
        self.enc = nn.ModuleList([nn.Sequential(*[ResidualBlock(c, p) for _ in range(n)]) for c, n, p in zip(widths, counts, drops)])
        self.down = nn.ModuleList([nn.Sequential(norm(widths[i]), nn.SiLU(), nn.Conv3d(widths[i], widths[i + 1], 3, stride=(1 if i == 0 else 2, 2, 2), padding=1, bias=False)) for i in range(4)])
        self.up = nn.ModuleList([nn.Conv3d(widths[i + 1], widths[i], 1, bias=False) for i in range(3, -1, -1)])
        self.fuse = nn.ModuleList([nn.Sequential(norm(widths[i] * 2), nn.SiLU(), nn.Conv3d(widths[i] * 2, widths[i], 1, bias=False)) for i in range(3, -1, -1)])
        self.dec = nn.ModuleList([nn.Sequential(*[ResidualBlock(widths[i], drops[i]) for _ in range(n)]) for i, n in zip(range(3, -1, -1), decoder_counts)])
        self.head = nn.Sequential(norm(widths[0]), nn.SiLU(), nn.Conv3d(widths[0], 1, 1))
        self.depth_logits = nn.Parameter(torch.zeros(16))
        self.architecture_details = dict(family='Deep residual 3D U-Net', widths=widths, encoder_blocks=counts, decoder_blocks=decoder_counts, normalization='GroupNorm before every residual convolution and resampling/fusion stage', dropout3d=drops, depth_pool='Learned global softmax across the unchanged sixteen input planes', initialization='scratch', spatial_resampling='Four down/up stages; first downsample preserves depth')

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i, stage in enumerate(self.enc):
            x = stage(x)
            if i < 4:
                skips.append(x)
                x = self.down[i](x)
        for up, fuse, stage, skip in zip(self.up, self.fuse, self.dec, reversed(skips)):
            x = up(F.interpolate(x, size=skip.shape[-3:], mode='trilinear', align_corners=False))
            x = stage(fuse(torch.cat([x, skip], dim=1)))
        return (self.head(x) * self.depth_logits.softmax(0)[None, None, :, None, None]).sum(2)



def hann96():
    w = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(96) + 0.5) / 96.0)
    return (w[:, None] * w[None, :]).astype(np.float32)

@torch.inference_mode()


def infer_studio_vol16(model, vol16: np.ndarray, device, stride: int=48, batch_size: int=4) -> np.ndarray:
    assert vol16.ndim == 3 and vol16.shape[0] == 16 and (vol16.dtype == np.uint8)
    h, w = (vol16.shape[1], vol16.shape[2])
    empty = (vol16 == 0).all(axis=0)
    kernel = hann96()
    acc = np.zeros((h, w), dtype=np.float32)
    wsum = np.zeros((h, w), dtype=np.float32)
    starts_y = sorted(set(list(range(0, h, stride)) + [max(h - 96, 0)]))
    starts_x = sorted(set(list(range(0, w, stride)) + [max(w - 96, 0)]))
    coords = [(y, x) for y in starts_y for x in starts_x if not empty[y:y + 96, x:x + 96].all()]
    from ..util import amp_dtype
    amp = amp_dtype(device)

    def crop128(y, x):
        tile = vol16[:, max(0, y):min(h, y + 128), max(0, x):min(w, x + 128)]
        py0, py1 = (max(0, -y), max(0, y + 128 - h))
        px0, px1 = (max(0, -x), max(0, x + 128 - w))
        if py0 or py1 or px0 or px1:
            return np.pad(tile, ((0, 0), (py0, py1), (px0, px1)), mode='reflect')
        return tile
    for i in range(0, len(coords), batch_size):
        bc = coords[i:i + batch_size]
        raw = np.stack([crop128(y - 16, x - 16) for y, x in bc])
        x = torch.from_numpy(raw[:, None]).to(device=device, dtype=torch.float32)
        x.clamp_(0.0, 200.0).div_(255.0)
        with torch.autocast('cuda', dtype=amp or torch.float32, enabled=amp is not None):
            logits = model(x)
        probs = logits[:, 0, 16:112, 16:112].float().sigmoid().cpu().numpy()
        for (y, x0), p in zip(bc, probs):
            hh, ww = (min(96, h - y), min(96, w - x0))
            acc[y:y + hh, x0:x0 + ww] += p[:hh, :ww] * kernel[:hh, :ww]
            wsum[y:y + hh, x0:x0 + ww] += kernel[:hh, :ww]
    out = np.where(wsum > 0, acc / np.maximum(wsum, 1e-12), 0.0).astype(np.float32)
    out[empty] = 0.0
    return out



def resize_vol17_uv(vol17: np.ndarray, scale: float) -> np.ndarray:
    D, H, W = vol17.shape
    Hz = int(round(H * scale))
    Wz = int(round(W * scale))
    out = np.empty((D, Hz, Wz), dtype=np.uint8)
    for i in range(D):
        t = torch.from_numpy(vol17[i]).float().unsqueeze(0).unsqueeze(0)
        tz = F.interpolate(t, size=(Hz, Wz), mode='bilinear', align_corners=False)
        out[i] = tz[0, 0].round().clamp_(0.0, 255.0).to(torch.uint8).numpy()
    return out



def resize_map_2d(arr: np.ndarray, H: int, W: int) -> np.ndarray:
    t = torch.from_numpy(arr.astype(np.float32, copy=False)).unsqueeze(0).unsqueeze(0)
    tz = F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False, antialias=True)
    return tz[0, 0].numpy().astype(np.float32)

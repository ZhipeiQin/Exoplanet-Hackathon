"""
Hyperparameter random search — 200 configs, saves top-10 submission files.
Usage:  python hparam_search.py
Logs:   hparam_search.log
Results: hparam_results.csv  (written after every single run)
Top-10:  /root/submissions/top{k}_run{id}_mu.csv  + _std.csv
"""
import os, sys, time, gc, traceback, copy, random, warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from sklearn.model_selection import KFold, ShuffleSplit
import functools

# ── Tee: write to both console and log file ───────────────────────────────
class Tee:
    def __init__(self, path):
        self.terminal = sys.__stdout__
        self.f = open(path, 'a', buffering=1, encoding='utf-8')
    def write(self, s):
        self.terminal.write(s)
        self.f.write(s)
    def flush(self):
        self.terminal.flush()
        self.f.flush()

sys.stdout = Tee("hparam_search.log")
sys.stderr = sys.stdout

# ─────────────────────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED   = 42
torch.manual_seed(SEED); np.random.seed(SEED)

TARGET_COLS  = ['planet_temp','log_H2O','log_CO2','log_CH4','log_CO','log_NH3']
N_T          = len(TARGET_COLS)
RESULTS_CSV  = "hparam_results.csv"
SUBM_DIR     = "/root/submissions"
N_SEARCH     = 300   # total configs to try
TOP_K        = 10    # save submission files for top-K

os.makedirs(SUBM_DIR, exist_ok=True)

print(f"{'='*60}", flush=True)
print(f"Device : {DEVICE}", flush=True)
if DEVICE.type == 'cuda':
    print(f"GPU    : {torch.cuda.get_device_name(0)}", flush=True)
    print(f"VRAM   : {torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB", flush=True)
print(f"Start  : {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
print(f"{'='*60}\n", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  PATHS
# ─────────────────────────────────────────────────────────────────────────────
_D = '/root'
def P(n): return os.path.join(_D, n)

TRAIN_HDF5   = P('Training_SpectralData.hdf5')
TEST_HDF5    = P('Test_SpectralData.hdf5')
TRAIN_SUPP   = P('Training_supplementary_data.csv')
TEST_SUPP    = P('Test_supplementary_data.csv')
TRAIN_TARGET = P('Training_targets.csv')
TRAIN_SIM    = P('Training_supp_simulation_data.csv')

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 1: LOAD DATA
# ─────────────────────────────────────────────────────────────────────────────
print("Loading data...", flush=True)
t_load = time.time()

def load_hdf5(path):
    with h5py.File(path, 'r') as f:
        keys = list(f.keys())
        wl   = f[keys[0]]['instrument_wlgrid'][:]
        ids  = np.array([int(k.split('_')[1]) for k in keys])
        od   = np.argsort(ids)
        S = np.zeros((len(keys), len(wl)))
        N = np.zeros((len(keys), len(wl)))
        for r, oi in enumerate(od):
            S[r] = f[keys[oi]]['instrument_spectrum'][:]
            N[r] = f[keys[oi]]['instrument_noise'][:]
    return S, N, wl, ids[od]

trS, trN, wl, tr_ids = load_hdf5(TRAIN_HDF5)
teS, teN,  _, te_ids = load_hdf5(TEST_HDF5)
tr_supp  = pd.read_csv(TRAIN_SUPP,  index_col=0).loc[tr_ids]
te_supp  = pd.read_csv(TEST_SUPP,   index_col=0).loc[te_ids]
tgt_df   = pd.read_csv(TRAIN_TARGET)
sim_df   = pd.read_csv(TRAIN_SIM).sort_values('planet_ID').reset_index(drop=True)

print(f"Train {trS.shape}  Test {teS.shape}  Load {time.time()-t_load:.1f}s", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 2: FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────────────────────
print("Building features...", flush=True)

LOG_COLS = {'star_mass_kg','star_radius_m','planet_mass_kg',
            'planet_orbital_period','planet_distance',
            'planet_radius_m','planet_surface_gravity','star_distance'}

wl_s = wl[np.argsort(wl)]; ow = np.argsort(wl)
idx_vis  = ow[wl_s <= 1.0]
idx_nir  = ow[(wl_s > 1.0) & (wl_s <= 2.0)]
idx_mir1 = ow[(wl_s > 2.0) & (wl_s <= 4.0)]
idx_mir2 = ow[wl_s > 4.0]

def ch(wl_target): return int(np.argmin(np.abs(wl - wl_target)))
CH = {
    'co2_peak': ch(4.305), 'co2_left': ch(4.032), 'co2_right': ch(4.597),
    'co_peak':  ch(4.597), 'co_left':  ch(4.305), 'co_right':  ch(4.909),
    'h2o_peak': ch(1.884), 'h2o_left': ch(1.406), 'h2o_right': ch(2.264),
    'h2o2_peak':ch(2.708), 'ch4_peak': ch(3.304), 'ch4_left':  ch(3.175),
    'ch4_right':ch(3.439), 'nh3_peak': ch(3.052), 'nh3_ref':   ch(2.708),
}

def build_base(S, N, supp):
    snr = S / np.maximum(N, 1e-10)
    sup = supp.values.copy().astype(float)
    for i, c in enumerate(supp.columns):
        if c in LOG_COLS:
            sup[:, i] = np.log1p(np.abs(sup[:, i]))
    eng = np.hstack([
        np.log1p(S[:, idx_vis ].mean(1, keepdims=True)),
        np.log1p(S[:, idx_nir ].mean(1, keepdims=True)),
        np.log1p(S[:, idx_mir1].mean(1, keepdims=True)),
        np.log1p(S[:, idx_mir2].mean(1, keepdims=True)),
        np.log1p(S.mean(1, keepdims=True)),
        np.log1p(S.std(1,  keepdims=True)),
        np.log1p(S.max(1,  keepdims=True)),
        np.log1p(snr.mean(1, keepdims=True)),
        np.log1p(S[:, idx_mir1].mean(1, keepdims=True)) -
        np.log1p(S[:, idx_vis ].mean(1, keepdims=True)),
    ])
    S_norm = S / (S.mean(axis=1, keepdims=True) + 1e-10)
    def ratio(p, l, r):
        return S[:, CH[p]] / ((S[:, CH[l]] + S[:, CH[r]]) / 2 + 1e-10)
    feat_ratio = np.column_stack([
        np.log1p(np.abs(ratio('co2_peak', 'co2_left', 'co2_right'))),
        np.log1p(np.abs(ratio('h2o_peak', 'h2o_left', 'h2o_right'))),
        np.log1p(np.abs(ratio('ch4_peak', 'ch4_left', 'ch4_right'))),
        np.log1p(np.abs(ratio('co_peak',  'co_left',  'co_right' ))),
        np.log1p(np.abs(S[:, CH['nh3_peak']] / (S[:, CH['nh3_ref']] + 1e-10))),
        np.log1p(np.abs(ratio('h2o2_peak', 'co2_left', 'ch4_left'))),
    ])
    return np.hstack([np.log1p(S), np.log1p(N), np.log1p(snr),
                      sup, eng, np.log1p(S_norm), feat_ratio])

X_raw    = build_base(trS, trN, tr_supp)
Xte_raw  = build_base(teS, teN, te_supp)
mu_f = X_raw.mean(0); sd_f = X_raw.std(0) + 1e-8
X_all_base = (X_raw   - mu_f) / sd_f
X_te_base  = (Xte_raw - mu_f) / sd_f

cols = list(tr_supp.columns)
has_teq = all(c in cols for c in ['star_temperature', 'star_radius_m', 'planet_distance'])
if has_teq:
    def teq_feat(supp):
        T = supp['star_temperature'].values
        R = supp['star_radius_m'].values
        d = supp['planet_distance'].values
        return np.log1p(np.abs(T * np.sqrt(R / (d + 1e-30)))).reshape(-1, 1)
    teq_tr = teq_feat(tr_supp); teq_te = teq_feat(te_supp)
    mu_teq = teq_tr.mean(); sd_teq = teq_tr.std() + 1e-8
    teq_tr_n = (teq_tr - mu_teq) / sd_teq
    teq_te_n = (teq_te - mu_teq) / sd_teq

wl_ord  = np.argsort(wl)
S_s     = trS[:, wl_ord]
S_d     = np.diff(S_s, axis=1) / (S_s[:, :-1] + 1e-10)
S_s_te  = teS[:, wl_ord]
S_d_te  = np.diff(S_s_te, axis=1) / (S_s_te[:, :-1] + 1e-10)
mu_d = S_d.mean(0); sd_d = S_d.std(0) + 1e-8
deriv_tr_n = (S_d    - mu_d) / sd_d
deriv_te_n = (S_d_te - mu_d) / sd_d

X_all_teq  = np.hstack([X_all_base, teq_tr_n]) if has_teq else X_all_base
X_te_teq   = np.hstack([X_te_base,  teq_te_n]) if has_teq else X_te_base
X_all_drv  = np.hstack([X_all_base, deriv_tr_n])
X_te_drv   = np.hstack([X_te_base,  deriv_te_n])
X_all_both = np.hstack([X_all_base, teq_tr_n, deriv_tr_n]) if has_teq else X_all_drv
X_te_both  = np.hstack([X_te_base,  teq_te_n, deriv_te_n]) if has_teq else X_te_drv

FEATURE_SETS = {
    'base': (X_all_base, X_te_base),
    'teq':  (X_all_teq,  X_te_teq),
    'both': (X_all_both, X_te_both),
}
print(f"Features: base={X_all_base.shape[1]}  teq={X_all_teq.shape[1]}  "
      f"both={X_all_both.shape[1]}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 3: LABELS + SPLIT
# ─────────────────────────────────────────────────────────────────────────────
y_all   = tgt_df[TARGET_COLS].values
sim_y   = sim_df[TARGET_COLS].values
valid   = ~np.isnan(y_all.sum(1))
y_lab   = y_all[valid]
mu_y    = y_lab.mean(0); sd_y = y_lab.std(0)
y_lab_n = (y_lab - mu_y) / sd_y
sim_y_n = (sim_y - mu_y) / sd_y

ss = ShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
idx_dev, idx_hld = next(ss.split(y_lab))
y_dev   = y_lab[idx_dev];   y_hld   = y_lab[idx_hld]
y_dev_n = y_lab_n[idx_dev]; y_hld_n = y_lab_n[idx_hld]

def split_feat(X_all_feat):
    Xl = X_all_feat[valid]
    return Xl[idx_dev], Xl[idx_hld]

print(f"Dev {len(idx_dev):,}  Holdout {len(idx_hld):,}  "
      f"Labeled {valid.sum():,}/{len(y_all):,}", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 4: MODEL
# ─────────────────────────────────────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, d, r=8):
        super().__init__()
        self.se = nn.Sequential(
            nn.Linear(d, max(d // r, 4)), nn.GELU(),
            nn.Linear(max(d // r, 4), d), nn.Sigmoid())
    def forward(self, x):
        return x * self.se(x)

class FlexResNetSE(nn.Module):
    def __init__(self, d_in, dims, se_r=8, drop=0.10):
        super().__init__()
        self.proj = nn.Linear(d_in, dims[0])
        blocks, skips, ses = [], [], []
        for di, do in zip(dims[:-1], dims[1:]):
            blocks.append(nn.Sequential(
                nn.LayerNorm(di), nn.GELU(), nn.Linear(di, do),
                nn.LayerNorm(do), nn.GELU(), nn.Linear(do, do)))
            skips.append(nn.Linear(di, do, bias=False) if di != do else nn.Identity())
            ses.append(SEBlock(do, r=se_r))
        self.blocks = nn.ModuleList(blocks)
        self.skips  = nn.ModuleList(skips)
        self.ses    = nn.ModuleList(ses)
        self.drop   = nn.Dropout(drop)
        self.head   = nn.Linear(dims[-1], N_T * 2)

    def forward(self, x):
        h = self.proj(x)
        for blk, sk, se in zip(self.blocks, self.skips, self.ses):
            h = se(sk(h) + blk(h))
        o = self.head(self.drop(h))
        return o[:, :N_T], o[:, N_T:].clamp(-6, 4)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 5: UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def crps_gauss(y, mu, sig):
    sig = np.maximum(sig, 1e-6)
    z = (y - mu) / sig
    return sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))

def skill_score(y, mu, sig, y_tr):
    tm, ts = y_tr.mean(0), y_tr.std(0)
    cm = crps_gauss(y, mu, sig).mean()
    cb = crps_gauss(y, np.tile(tm, (len(y), 1)), np.tile(ts, (len(y), 1))).mean()
    return float(1 - cm / cb)

def per_target_skill(y, mu, sig, y_tr):
    tm, ts = y_tr.mean(0), y_tr.std(0)
    out = []
    for j in range(N_T):
        c = crps_gauss(y[:, j], mu[:, j], sig[:, j]).mean()
        b = crps_gauss(y[:, j], np.full(len(y), tm[j]), np.full(len(y), ts[j])).mean()
        out.append(float(1 - c / b))
    return out

def calibrate_sigma(y_dev_orig, mu_oof, sig_oof):
    T = np.ones(N_T)
    for j in range(N_T):
        def nll(lt, j=j):
            s = sig_oof[:, j] * np.exp(lt)
            return (np.log(s) + (y_dev_orig[:, j] - mu_oof[:, j])**2 / (2 * s**2)).mean()
        T[j] = np.exp(minimize_scalar(nll, bounds=(-3, 3), method='bounded').x)
    return T

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 6: TRAINING FUNCTION  (returns test predictions)
# ─────────────────────────────────────────────────────────────────────────────
gnll = lambda mu, ls, y: (ls + (y - mu)**2 / (2 * torch.exp(2 * ls))).mean()

def run_one(cfg, run_id):
    feat_key = cfg.get('features', 'base')
    X_all, X_te = FEATURE_SETS[feat_key]
    X_dev, X_hld = split_feat(X_all)

    dims     = cfg['dims']
    drop     = cfg.get('drop', 0.10)
    se_r     = cfg.get('se_r', 8)
    pre_ep   = cfg.get('pre_ep', 0)
    ft_ep    = cfg.get('ft_ep', 500)
    lr_pre   = cfg.get('lr_pre', 3e-4)
    lr_ft    = cfg.get('lr_ft', 3e-4)
    wd       = cfg.get('wd', 1e-4)
    patience = cfg.get('patience', 50)
    n_splits = cfg.get('n_splits', 2)

    d = X_all.shape[1]
    net_cls = functools.partial(FlexResNetSE, dims=dims, drop=drop, se_r=se_r)

    def make_net(seed=0):
        torch.manual_seed(seed)
        return net_cls(d).to(DEVICE)

    # ── Pre-train ──────────────────────────────────────────────────────────
    pn = make_net(0)
    if pre_ep > 0:
        Xa = torch.tensor(X_all,   dtype=torch.float32).to(DEVICE)
        Ys = torch.tensor(sim_y_n, dtype=torch.float32).to(DEVICE)
        lp = DataLoader(TensorDataset(Xa, Ys), 1024, shuffle=True)
        op = torch.optim.AdamW(pn.parameters(), lr=lr_pre, weight_decay=wd)
        sp = torch.optim.lr_scheduler.CosineAnnealingLR(op, pre_ep, eta_min=lr_pre/100)
        t_pre = time.time()
        for ep in range(1, pre_ep + 1):
            pn.train()
            for xb, yb in lp:
                mu, ls = pn(xb); loss = gnll(mu, ls, yb)
                op.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(pn.parameters(), 1.0); op.step()
            sp.step()
            if ep == 1 or ep % 20 == 0 or ep == pre_ep:
                print(f"  [{run_id}] pre-train ep {ep:>4}/{pre_ep}  "
                      f"elapsed={time.time()-t_pre:.0f}s", flush=True)
        del Xa, Ys, lp
        torch.cuda.empty_cache()
    pre_sd = {k: v.clone() for k, v in pn.state_dict().items()}

    # ── Fine-tune K-fold ───────────────────────────────────────────────────
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    oof_mu  = np.zeros((len(X_dev), N_T))
    oof_sig = np.zeros((len(X_dev), N_T))
    hmu_l, hs_l = [], []
    tmu_l, ts_l = [], []   # test predictions per fold

    for fold, (ti, vi) in enumerate(kf.split(X_dev)):
        net = make_net(fold)
        net.load_state_dict(pre_sd)
        Xtr = torch.tensor(X_dev[ti],   dtype=torch.float32).to(DEVICE)
        Ytr = torch.tensor(y_dev_n[ti], dtype=torch.float32).to(DEVICE)
        Xvl = torch.tensor(X_dev[vi],   dtype=torch.float32).to(DEVICE)
        Yvl = torch.tensor(y_dev_n[vi], dtype=torch.float32).to(DEVICE)
        ld  = DataLoader(TensorDataset(Xtr, Ytr), 256, shuffle=True)
        opt = torch.optim.AdamW(net.parameters(), lr=lr_ft, weight_decay=wd)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, ft_ep, eta_min=lr_ft/100)

        best_nll, best_ep, pat, best_sd_ft = 1e9, 0, 0, None
        t_fold = time.time()
        for ep in range(1, ft_ep + 1):
            net.train()
            for xb, yb in ld:
                mu, ls = net(xb); loss = gnll(mu, ls, yb)
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            sch.step()
            net.eval()
            with torch.no_grad():
                mv, lv = net(Xvl)
                vnll = gnll(mv, lv, Yvl).item()
            if vnll < best_nll:
                best_nll = vnll; best_ep = ep; pat = 0
                best_sd_ft = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            else:
                pat += 1
                if pat >= patience: break
            if ep == 1 or ep % 100 == 0:
                print(f"  [{run_id}] fold {fold+1}/{n_splits}  "
                      f"ep {ep:>4}/{ft_ep}  NLL={vnll:.4f}  "
                      f"best={best_ep}  pat={pat}  "
                      f"elapsed={time.time()-t_fold:.0f}s", flush=True)

        net.load_state_dict(best_sd_ft)
        net.eval()

        # OOF (holdout evaluation)
        with torch.no_grad():
            mv, lv = net(Xvl)
            oof_mu[vi]  = mv.cpu().numpy() * sd_y + mu_y
            oof_sig[vi] = np.exp(lv.cpu().numpy()) * sd_y

        # Holdout predictions
        with torch.no_grad():
            Xh_t = torch.tensor(X_hld, dtype=torch.float32).to(DEVICE)
            mh, lh = net(Xh_t)
            hmu_l.append(mh.cpu().numpy() * sd_y + mu_y)
            hs_l.append(np.exp(lh.cpu().numpy()) * sd_y)

        # Test predictions
        with torch.no_grad():
            Xt_t = torch.tensor(X_te, dtype=torch.float32).to(DEVICE)
            mt, lt = net(Xt_t)
            tmu_l.append(mt.cpu().numpy() * sd_y + mu_y)
            ts_l.append(np.exp(lt.cpu().numpy()) * sd_y)

        print(f"  [{run_id}] fold {fold+1}/{n_splits}  "
              f"best_ep={best_ep}  NLL={best_nll:.4f}  "
              f"{time.time()-t_fold:.0f}s", flush=True)

        del Xtr, Ytr, Xvl, Yvl, net
        torch.cuda.empty_cache()

    # ── Ensemble + calibrate ───────────────────────────────────────────────
    hm  = np.mean(hmu_l, axis=0)
    hs  = np.sqrt(np.mean(np.array(hs_l)**2, axis=0)
                  + np.array(hmu_l).std(axis=0)**2 + 1e-12)
    tm  = np.mean(tmu_l, axis=0)
    ts  = np.sqrt(np.mean(np.array(ts_l)**2, axis=0)
                  + np.array(tmu_l).std(axis=0)**2 + 1e-12)

    T      = calibrate_sigma(y_dev, oof_mu, oof_sig)
    hs_cal = hs * T
    ts_cal = ts * T

    skill    = skill_score(y_hld, hm, hs_cal, y_dev)
    pt_skill = per_target_skill(y_hld, hm, hs_cal, y_dev)
    ratios   = [float(np.abs(y_hld[:, j] - hm[:, j]).mean() /
                      hs_cal[:, j].mean()) for j in range(N_T)]

    return skill, pt_skill, ratios, T, tm, ts_cal

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 7: RANDOM SEARCH SPACE (200 configs)
# ─────────────────────────────────────────────────────────────────────────────
# features=both, patience=50, dropout=0.20 固定，专攻其他参数
FIXED = dict(features='both', patience=50, drop=0.20, ft_ep=500, n_splits=2)

DIMS_OPTIONS = [
    [128, 64],
    [256, 128],
    [128, 128, 64],
    [256, 256, 128],
    [256, 256, 256, 128],
    [512, 256, 128],
    [512, 512, 256, 128],
    [512, 256, 256, 128],
    [512, 512, 256, 256, 128],
    [256, 128, 128],
    [512, 512, 512, 256, 128],
    [1024, 512, 256, 128],
]

LR_FT_OPTIONS  = [1e-3, 5e-4, 3e-4, 1e-4, 5e-5, 3e-5, 1e-5]
WD_OPTIONS     = [1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
PRE_EP_OPTIONS = [0, 0, 0, 0, 10, 25, 50]   # bias toward 0
SE_R_OPTIONS   = [4, 8, 8, 16]

random.seed(SEED)
SEARCH_CONFIGS = []

# Anchor configs: 已知较优的配置优先跑
ANCHOR_CONFIGS = [
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=1e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=3e-4, wd=1e-3, se_r=8,  **FIXED),
    dict(dims=[256,256,128],         pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[256,256,256,128],     pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,256,128],         pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=25, lr_ft=1e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=50, lr_ft=5e-5, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=4,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=3e-4, wd=1e-4, se_r=16, **FIXED),
    dict(dims=[512,512,256,256,128], pre_ep=0,  lr_ft=3e-4, wd=1e-3, se_r=8,  **FIXED),
    dict(dims=[1024,512,256,128],    pre_ep=0,  lr_ft=1e-4, wd=1e-3, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=5e-4, wd=5e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=3e-4, wd=5e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=10, lr_ft=3e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=5e-4, wd=1e-4, se_r=8,  **FIXED),
    dict(dims=[512,512,256,128],     pre_ep=0,  lr_ft=1e-4, wd=1e-3, se_r=8,  **FIXED),
    dict(dims=[512,512,512,256,128], pre_ep=0,  lr_ft=1e-4, wd=1e-3, se_r=8,  **FIXED),
    dict(dims=[1024,512,256,128],    pre_ep=0,  lr_ft=3e-4, wd=1e-3, se_r=4,  **FIXED),
    dict(dims=[256,256,256,128],     pre_ep=25, lr_ft=1e-4, wd=1e-4, se_r=8,  **FIXED),
]
SEARCH_CONFIGS.extend(ANCHOR_CONFIGS)

# 随机采样填满 N_SEARCH
while len(SEARCH_CONFIGS) < N_SEARCH:
    cfg = {
        'dims':   random.choice(DIMS_OPTIONS),
        'pre_ep': random.choice(PRE_EP_OPTIONS),
        'lr_ft':  random.choice(LR_FT_OPTIONS),
        'wd':     random.choice(WD_OPTIONS),
        'se_r':   random.choice(SE_R_OPTIONS),
        **FIXED,
    }
    SEARCH_CONFIGS.append(cfg)

print(f"\nSearch space: {len(SEARCH_CONFIGS)} configs  "
      f"(top {TOP_K} will be saved to {SUBM_DIR})", flush=True)

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 8: MAIN SEARCH LOOP
# ─────────────────────────────────────────────────────────────────────────────
results = []
if os.path.exists(RESULTS_CSV):
    existing = pd.read_csv(RESULTS_CSV)
    results = existing.to_dict('records')
    print(f"Resumed: {len(results)} existing results loaded.", flush=True)

# Store test predictions for every completed run (in memory)
# Key: run_id, Value: (tm, ts_cal)
pred_store = {}

for i, cfg in enumerate(SEARCH_CONFIGS):
    run_id = f"run{i+1:03d}"

    n_params = sum(p.numel() for p in
                   functools.partial(FlexResNetSE,
                                     dims=cfg['dims'],
                                     drop=cfg.get('drop', 0.10),
                                     se_r=cfg.get('se_r', 8)
                                     )(X_all_base.shape[1]).parameters())

    print(f"\n{'='*65}", flush=True)
    print(f"[{run_id}]  {i+1}/{len(SEARCH_CONFIGS)}  "
          f"{time.strftime('%H:%M:%S')}", flush=True)
    print(f"  dims={cfg['dims']}  pre_ep={cfg.get('pre_ep',0)}  "
          f"lr_ft={cfg.get('lr_ft'):.0e}  wd={cfg.get('wd'):.0e}  "
          f"drop={cfg.get('drop',0.10)}  patience={cfg.get('patience',50)}  "
          f"features={cfg.get('features','base')}  params={n_params:,}", flush=True)

    t0 = time.time()
    try:
        skill, pt_skill, ratios, T_cal, tm, ts_cal = run_one(cfg, run_id)
        elapsed = time.time() - t0

        rec = {
            'run_id':   run_id,
            'skill':    round(skill, 5),
            'elapsed':  round(elapsed, 1),
            'dims':     str(cfg['dims']),
            'features': cfg.get('features', 'base'),
            'pre_ep':   cfg.get('pre_ep', 0),
            'lr_ft':    cfg.get('lr_ft'),
            'wd':       cfg.get('wd'),
            'drop':     cfg.get('drop', 0.10),
            'patience': cfg.get('patience', 50),
            'se_r':     cfg.get('se_r', 8),
            'n_splits': cfg.get('n_splits', 2),
            'n_params': n_params,
        }
        for t, s, r, tc in zip(TARGET_COLS, pt_skill, ratios, T_cal):
            rec[f'skill_{t}'] = round(s,  5)
            rec[f'ratio_{t}'] = round(r,  3)
            rec[f'T_{t}']     = round(tc, 3)

        # Store test predictions
        pred_store[run_id] = (tm, ts_cal)

        print(f"\n>>> [{run_id}]  Skill={skill:.4f}  time={elapsed:.0f}s", flush=True)
        pt_str = '  '.join(f'{c[:5]}={s:.3f}' for c, s in zip(TARGET_COLS, pt_skill))
        print(f"    {pt_str}", flush=True)

    except Exception as e:
        elapsed = time.time() - t0
        print(f"\n!!! [{run_id}] FAILED after {elapsed:.0f}s: {e}", flush=True)
        traceback.print_exc(file=sys.stdout)
        rec = {
            'run_id':   run_id,
            'skill':    float('nan'),
            'elapsed':  round(elapsed, 1),
            'dims':     str(cfg['dims']),
            'features': cfg.get('features', 'base'),
            'pre_ep':   cfg.get('pre_ep', 0),
            'lr_ft':    cfg.get('lr_ft'),
            'wd':       cfg.get('wd'),
            'drop':     cfg.get('drop', 0.10),
            'patience': cfg.get('patience', 50),
            'se_r':     cfg.get('se_r', 8),
            'n_splits': cfg.get('n_splits', 2),
            'n_params': n_params,
        }

    results.append(rec)
    pd.DataFrame(results).to_csv(RESULTS_CSV, index=False)

    # ── 实时更新 top-K 提交文件（每轮后立即保存，中途可随时使用）────────
    df_cur   = pd.DataFrame(results).dropna(subset=['skill'])\
                 .sort_values('skill', ascending=False)
    top_ids  = list(df_cur.head(TOP_K)['run_id'])

    # 清理已跌出 top-K 的旧文件
    if os.path.exists(SUBM_DIR):
        for fn in os.listdir(SUBM_DIR):
            old_run = [rid for rid in pred_store if rid in fn]
            if old_run and old_run[0] not in top_ids:
                os.remove(os.path.join(SUBM_DIR, fn))

    # 写入当前 top-K（跳过已存在的文件）
    for rank, rid in enumerate(top_ids, start=1):
        if rid not in pred_store:
            continue
        skill_val = df_cur[df_cur['run_id'] == rid]['skill'].values[0]
        tag      = f"top{rank:02d}_{rid}_skill{skill_val:.4f}"
        mu_path  = os.path.join(SUBM_DIR, f"{tag}_mu.csv")
        std_path = os.path.join(SUBM_DIR, f"{tag}_std.csv")
        if os.path.exists(mu_path):
            continue   # 已写过，跳过
        tm, ts_cal = pred_store[rid]
        pd.DataFrame(tm,     columns=TARGET_COLS, index=te_ids)\
          .rename_axis('planet_ID').to_csv(mu_path)
        pd.DataFrame(ts_cal, columns=TARGET_COLS, index=te_ids)\
          .rename_axis('planet_ID').to_csv(std_path)
        print(f"  [top{rank:02d}] saved {tag}", flush=True)

    torch.cuda.empty_cache(); gc.collect()

# ─────────────────────────────────────────────────────────────────────────────
#  STEP 9: SAVE TOP-K SUBMISSION FILES
# ─────────────────────────────────────────────────────────────────────────────
print(f"\n\n{'='*65}", flush=True)
print(f"Search complete!  {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

df_res = pd.DataFrame(results).dropna(subset=['skill']).sort_values('skill', ascending=False)
pd.DataFrame(results).sort_values('skill', ascending=False, na_position='last')\
  .to_csv(RESULTS_CSV, index=False)

print(f"\nTop {TOP_K} configs:", flush=True)
print(df_res[['run_id','skill','dims','features','pre_ep',
              'lr_ft','wd','drop','patience','elapsed']
     ].head(TOP_K).to_string(index=False), flush=True)

# Save submission CSVs for top-K
saved = 0
for rank, row in enumerate(df_res.head(TOP_K).itertuples(), start=1):
    run_id = row.run_id
    if run_id not in pred_store:
        print(f"  [rank {rank}] {run_id}: predictions not in memory, skipping", flush=True)
        continue
    tm, ts_cal = pred_store[run_id]
    tag = f"top{rank:02d}_{run_id}_skill{row.skill:.4f}"
    mu_path  = os.path.join(SUBM_DIR, f"{tag}_mu.csv")
    std_path = os.path.join(SUBM_DIR, f"{tag}_std.csv")
    pd.DataFrame(tm,     columns=TARGET_COLS, index=te_ids)\
      .rename_axis('planet_ID').to_csv(mu_path)
    pd.DataFrame(ts_cal, columns=TARGET_COLS, index=te_ids)\
      .rename_axis('planet_ID').to_csv(std_path)
    print(f"  [rank {rank}]  Skill={row.skill:.4f}  saved: {tag}", flush=True)
    saved += 1

print(f"\nDone. {saved} submission pairs saved to {SUBM_DIR}/", flush=True)

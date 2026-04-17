"""
EDA: Training_SpectralData.hdf5
Ariel Exoplanet Hackathon IV - Groningen Edition
"""

import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import os
import h5py
import numpy as np
import pandas as pd

# Use absolute path based on script location, so it works regardless of CWD
_DIR         = os.path.dirname(os.path.abspath(__file__))
HDF5_PATH    = os.path.join(_DIR, "Hackathon_training", "Training_SpectralData.hdf5")
TARGETS_PATH = os.path.join(_DIR, "Hackathon_training", "Training_targets.csv")
SEP  = "=" * 65
SEP2 = "-" * 65

# ─────────────────────────────────────────────────────────────────
# 1. Load data
# ─────────────────────────────────────────────────────────────────
print(SEP)
print("  EDA  --  Training_SpectralData.hdf5")
print(SEP)

with h5py.File(HDF5_PATH, "r") as f:
    planet_keys = list(f.keys())
    n_planets   = len(planet_keys)

    sample     = f[planet_keys[0]]
    wl         = sample["instrument_wlgrid"][:]   # (52,) wavelength in um
    width      = sample["instrument_width"][:]    # (52,) channel bandwidth
    n_channels = len(wl)

    spectra = np.zeros((n_planets, n_channels))
    noises  = np.zeros((n_planets, n_channels))
    for i, key in enumerate(planet_keys):
        spectra[i] = f[key]["instrument_spectrum"][:]
        noises[i]  = f[key]["instrument_noise"][:]

snr = spectra / noises
mean_snr_per_planet = snr.mean(axis=1)

targets    = pd.read_csv(TARGETS_PATH)
labeled    = targets.dropna()
labeled_ids = labeled["planet_ID"].astype(int).values
n_labeled  = len(labeled_ids)

# ─────────────────────────────────────────────────────────────────
# [1] Dataset overview
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [1] Dataset Overview")
print(SEP2)
print(f"  Total planets            : {n_planets:,}")
print(f"  Labeled (trainable)      : {n_labeled:,}  ({100*n_labeled/n_planets:.1f}%)")
print(f"  Unlabeled (to predict)   : {n_planets-n_labeled:,}  ({100*(n_planets-n_labeled)/n_planets:.1f}%)")
print(f"  Spectral channels        : {n_channels}")
print(f"  Per-planet fields        : instrument_spectrum / instrument_noise / instrument_wlgrid / instrument_width")
print(f"  Spectra matrix shape     : ({n_planets}, {n_channels})")

# ─────────────────────────────────────────────────────────────────
# [2] Wavelength grid
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [2] Wavelength Grid (instrument_wlgrid)")
print(SEP2)

order      = np.argsort(wl)
wl_sorted  = wl[order]

vis  = wl_sorted[wl_sorted <= 1.0]
nir  = wl_sorted[(wl_sorted > 1.0) & (wl_sorted <= 2.0)]
mir1 = wl_sorted[(wl_sorted > 2.0) & (wl_sorted <= 4.0)]
mir2 = wl_sorted[wl_sorted > 4.0]

print(f"  Wavelength range         : {wl.min():.3f} ~ {wl.max():.3f} um")
print(f"  Channel bandwidth range  : {width.min():.4f} ~ {width.max():.4f} um")
print(f"  Spectral resolution R    : {(wl/width).min():.0f} ~ {(wl/width).max():.0f}")
print()
print(f"  Band breakdown:")
print(f"    Visible     (<= 1.0 um) : {len(vis):2d} channels  {np.round(vis,3).tolist()}")
print(f"    Near-IR     (1 ~ 2 um)  : {len(nir):2d} channels  {np.round(nir,3).tolist()}")
print(f"    Mid-IR I    (2 ~ 4 um)  : {len(mir1):2d} channels")
print(f"    Mid-IR II   (> 4.0 um)  : {len(mir2):2d} channels  {np.round(mir2,3).tolist()}")

# Detect noise jumps (detector module boundary)
noise0      = noises[0]
noise_ratio = noise0[order][1:] / noise0[order][:-1]
jump_idx    = np.where(noise_ratio > 2.0)[0]
if len(jump_idx):
    for ji in jump_idx:
        print(f"\n  [!] Noise jump detected: {wl_sorted[ji]:.3f} um -> {wl_sorted[ji+1]:.3f} um "
              f"(x{noise_ratio[ji]:.1f}) -- likely a detector module boundary")

# ─────────────────────────────────────────────────────────────────
# [3] Spectrum depth statistics
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [3] Spectrum Depth (instrument_spectrum) Statistics")
print(SEP2)

spec_mean_per_planet  = spectra.mean(axis=1)
spec_range_per_planet = spectra.max(axis=1) - spectra.min(axis=1)
channel_mean          = spectra.mean(axis=0)
channel_std           = spectra.std(axis=0)
channel_cv            = channel_std / channel_mean  # coefficient of variation

print(f"  Global min               : {spectra.min():.6f}")
print(f"  Global max               : {spectra.max():.6f}")
print(f"  Global mean              : {spectra.mean():.6f}")
print()

pcts = np.percentile(spec_mean_per_planet, [0, 5, 25, 50, 75, 95, 100])
print(f"  Per-planet mean spectrum depth (percentiles):")
print(f"    p0={pcts[0]:.5f}  p5={pcts[1]:.5f}  p25={pcts[2]:.5f}  "
      f"p50={pcts[3]:.5f}  p75={pcts[4]:.5f}  p95={pcts[5]:.5f}  p100={pcts[6]:.5f}")

pcts2 = np.percentile(spec_range_per_planet, [0, 25, 50, 75, 95, 100])
print(f"\n  Per-planet spectral range (max-min across channels):")
print(f"    p0={pcts2[0]:.6f}  p25={pcts2[1]:.6f}  p50={pcts2[2]:.6f}  "
      f"p75={pcts2[3]:.6f}  p95={pcts2[4]:.6f}  p100={pcts2[5]:.6f}")
print()

print(f"  Top-5 channels by cross-planet variance (most discriminative):")
for idx in np.argsort(channel_cv)[-5:][::-1]:
    print(f"    lambda={wl[idx]:.3f}um  mean={channel_mean[idx]:.5f}  "
          f"std={channel_std[idx]:.5f}  CV={channel_cv[idx]:.3f}")

print(f"\n  Bottom-5 channels by cross-planet variance (least discriminative):")
for idx in np.argsort(channel_cv)[:5]:
    print(f"    lambda={wl[idx]:.3f}um  mean={channel_mean[idx]:.5f}  "
          f"std={channel_std[idx]:.5f}  CV={channel_cv[idx]:.3f}")

# ─────────────────────────────────────────────────────────────────
# [4] Noise statistics
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [4] Noise (instrument_noise) Statistics")
print(SEP2)

noise_mean_per_planet = noises.mean(axis=1)
channel_noise_mean    = noises.mean(axis=0)

print(f"  Global noise range       : {noises.min():.2e} ~ {noises.max():.2e}")

pcts3 = np.percentile(noise_mean_per_planet, [0, 25, 50, 75, 95, 100])
print(f"\n  Per-planet mean noise (percentiles):")
print(f"    p0={pcts3[0]:.2e}  p25={pcts3[1]:.2e}  p50={pcts3[2]:.2e}  "
      f"p75={pcts3[3]:.2e}  p95={pcts3[4]:.2e}  p100={pcts3[5]:.2e}")

print(f"\n  Per-channel mean noise (sorted by wavelength, ascending):")
print(f"    {'lambda(um)':>10}  {'avg_noise':>12}  {'level':>10}")
for idx in order:
    n_val = channel_noise_mean[idx]
    level = "LOW " if n_val < 1e-5 else ("MED " if n_val < 2.5e-5 else "HIGH")
    print(f"    {wl[idx]:>10.3f}  {n_val:>12.2e}  {level:>10}")

# ─────────────────────────────────────────────────────────────────
# [5] SNR analysis
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [5] Signal-to-Noise Ratio (SNR = spectrum / noise)")
print(SEP2)

channel_snr_mean = snr.mean(axis=0)

pcts4 = np.percentile(mean_snr_per_planet, [0, 5, 25, 50, 75, 95, 100])
print(f"  Per-planet mean SNR (percentiles):")
print(f"    p0={pcts4[0]:.1f}  p5={pcts4[1]:.1f}  p25={pcts4[2]:.1f}  "
      f"p50={pcts4[3]:.1f}  p75={pcts4[4]:.1f}  p95={pcts4[5]:.1f}  p100={pcts4[6]:.1f}")

n_low  = (mean_snr_per_planet < 10).sum()
n_high = (mean_snr_per_planet > 200).sum()
print(f"\n  Low-SNR planets  (< 10)  : {n_low:,}  ({100*n_low/n_planets:.1f}%)")
print(f"  High-SNR planets (> 200) : {n_high:,}  ({100*n_high/n_planets:.1f}%)")

print(f"\n  Top-5 channels by mean SNR (most information-rich):")
for idx in np.argsort(channel_snr_mean)[-5:][::-1]:
    print(f"    lambda={wl[idx]:.3f}um  avg_SNR={channel_snr_mean[idx]:.1f}")

print(f"\n  Bottom-5 channels by mean SNR (noise-dominated):")
for idx in np.argsort(channel_snr_mean)[:5]:
    print(f"    lambda={wl[idx]:.3f}um  avg_SNR={channel_snr_mean[idx]:.1f}")

# ─────────────────────────────────────────────────────────────────
# [6] Spectral diversity across planets
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [6] Spectral Diversity Across Planets")
print(SEP2)

depth_log_range = np.log10(spectra.max(axis=1)) - np.log10(spectra.min(axis=1).clip(1e-10))
print(f"  Log10 dynamic range per planet (max/min ratio):")
print(f"    mean={depth_log_range.mean():.2f}  median={np.median(depth_log_range):.2f}  "
      f"max={depth_log_range.max():.2f}  --> planets span ~{10**np.median(depth_log_range):.0f}x in depth")

print(f"\n  Top-10 most discriminative channels (highest cross-planet std):")
print(f"    {'lambda(um)':>10}  {'std':>10}  {'mean':>10}  {'CV':>8}")
for idx in np.argsort(channel_std)[-10:][::-1]:
    print(f"    {wl[idx]:>10.3f}  {channel_std[idx]:>10.5f}  "
          f"{channel_mean[idx]:>10.5f}  {channel_cv[idx]:>8.3f}")

# ─────────────────────────────────────────────────────────────────
# [7] Correlation with target variables
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP2}")
print("  [7] Pearson Correlation: Spectrum Channels vs. Target Variables")
print(SEP2)

TARGET_COLS = ["planet_temp", "log_H2O", "log_CO2", "log_CH4", "log_CO", "log_NH3"]
labeled_mask     = np.isin(np.arange(n_planets), labeled_ids)
spectra_labeled  = spectra[labeled_mask]
snr_labeled      = snr[labeled_mask]
mean_snr_labeled = mean_snr_per_planet[labeled_mask]

targets_labeled = labeled.sort_values("planet_ID")
y = targets_labeled[TARGET_COLS].values

print(f"\n  Top-3 most correlated spectrum channels per target:")
for j, col in enumerate(TARGET_COLS):
    corr_vec = np.array([
        np.corrcoef(spectra_labeled[:, c], y[:, j])[0, 1]
        for c in range(n_channels)
    ])
    top3 = np.argsort(np.abs(corr_vec))[-3:][::-1]
    parts = [f"lambda={wl[i]:.3f}um r={corr_vec[i]:+.3f}" for i in top3]
    print(f"  {col:<14}: {' | '.join(parts)}")

print(f"\n  Correlation of per-planet mean SNR with each target:")
for j, col in enumerate(TARGET_COLS):
    r = np.corrcoef(mean_snr_labeled, y[:, j])[0, 1]
    print(f"  {col:<14}: r = {r:+.4f}")

# ─────────────────────────────────────────────────────────────────
# [8] Summary & recommendations
# ─────────────────────────────────────────────────────────────────
print(f"\n{SEP}")
print("  [8] EDA Summary & Feature Engineering Recommendations")
print(SEP)
print("""
  KEY FINDINGS
  ─────────────────────────────────────────────────────────────
  1. The 52-channel spectrum is the primary source of information
     for predicting atmospheric composition.

  2. Noise is highly non-uniform across wavelengths:
       - Visible / Near-IR (< 2 um) : LOW noise, high SNR, reliable
       - Mid-IR (> 3.7 um)          : HIGH noise, rising sharply
       - A detector-module boundary causes a noise jump around 1.97->2.01 um
       => Recommend SNR-weighting each channel before feeding the model.

  3. Planet spectra span ~2 orders of magnitude in transit depth,
     driven by planet size. Raw spectra should be normalized
     (e.g. divide by mean or max per planet).

  4. The Mid-IR 2~5 um region contains the key molecular absorption bands:
       H2O  : ~1.4, ~1.9, ~2.7 um
       CO2  : ~2.7, ~4.3 um
       CH4  : ~2.3, ~3.3 um
       CO   : ~2.35, ~4.7 um
       NH3  : ~2.0, ~3.0 um

  FEATURE ENGINEERING SUGGESTIONS
  ─────────────────────────────────────────────────────────────
  A. Raw spectrum (52-dim)       -- direct input, normalize per planet
  B. SNR = spectrum/noise (52-dim) -- use as channel-wise weights
  C. Concatenated [spectrum | noise] (104-dim) -- helps model learn
     uncertainty structure for calibrated predictions
  D. Spectral differences (51-dim) -- adjacent channel deltas to
     capture absorption edge shapes
  E. Band-averaged features (~8-dim):
       mean depth in VIS / NIR / MIR1 / MIR2 bands
       peak channel position, spectral slope
  F. Simulation data (6-dim, corr > 0.82 with true labels) --
     highly recommended as auxiliary targets / extra features

  MODEL NOTES
  ─────────────────────────────────────────────────────────────
  - planet_temp is the easiest target (also predictable from star
    physical params: star_radius, star_temperature, planet_distance)
  - log_CO is the hardest target (lowest spectral correlation)
  - For uncertainty: ensemble std is a valid baseline; consider
    directly optimizing Gaussian NLL for better calibration
""")

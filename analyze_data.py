import h5py, numpy as np, pandas as pd

print("=" * 60)
print("SPECTRAL DATA ANALYSIS")
print("=" * 60)

with h5py.File('Hackathon_training/Training_SpectralData.hdf5', 'r') as f:
    keys = list(f.keys())
    print(f'Total planets in HDF5: {len(keys)}')

    planet = f[keys[0]]
    print('\n=== Per-planet arrays ===')
    for k in planet.keys():
        arr = planet[k][:]
        print(f'  {k}: shape={arr.shape}, dtype={arr.dtype}, min={arr.min():.6f}, max={arr.max():.6f}')

    wl = planet['instrument_wlgrid'][:]
    width = planet['instrument_width'][:]
    print(f'\nWavelength channels: {len(wl)}')
    print(f'Range: {wl.min():.4f} to {wl.max():.4f} micron')
    print(f'Wavelengths: {np.round(wl, 3).tolist()}')
    print(f'Channel widths (min/max): {width.min():.4f} to {width.max():.4f}')

    # Sample spectra and SNR
    print('\nFirst 5 planets spectrum/noise stats:')
    for k in keys[:5]:
        spec = f[k]['instrument_spectrum'][:]
        noise = f[k]['instrument_noise'][:]
        snr = spec / noise
        print(f'  {k}: spec=[{spec.min():.5f},{spec.max():.5f}] noise=[{noise.min():.7f},{noise.max():.7f}] mean_SNR={snr.mean():.1f}')

    # Check noise variation across wavelengths for Planet_0
    print('\nNoise profile across wavelengths (Planet_0):')
    noise0 = f[keys[0]]['instrument_noise'][:]
    for wl_val, n in zip(wl, noise0):
        print(f'  {wl_val:.3f}um: noise={n:.8f}')

print("\n" + "=" * 60)
print("SUPPLEMENTARY DATA ANALYSIS")
print("=" * 60)

supp = pd.read_csv('Hackathon_training/Training_supplementary_data.csv', index_col=0)
print(f'Shape: {supp.shape}')
print('\nColumns and descriptions:')
for col in supp.columns:
    print(f'  {col}: min={supp[col].min():.4g}, max={supp[col].max():.4g}, mean={supp[col].mean():.4g}, std={supp[col].std():.4g}')

print("\n" + "=" * 60)
print("TARGETS ANALYSIS")
print("=" * 60)

targets = pd.read_csv('Hackathon_training/Training_targets.csv')
labeled = targets.dropna()
print(f'Total rows: {len(targets)}, Labeled: {len(labeled)}, Unlabeled: {len(targets)-len(labeled)}')
print('\nTarget statistics (labeled only):')
for col in ['planet_temp', 'log_H2O', 'log_CO2', 'log_CH4', 'log_CO', 'log_NH3']:
    s = labeled[col]
    print(f'  {col}: min={s.min():.3f}, max={s.max():.3f}, mean={s.mean():.3f}, std={s.std():.3f}')

print("\n" + "=" * 60)
print("SIMULATION DATA ANALYSIS")
print("=" * 60)

sim = pd.read_csv('Hackathon_training/Training_supp_simulation_data.csv')
print(f'Shape: {sim.shape}')
print('Simulation vs Target comparison (first 5 rows):')
print('Targets:')
print(targets.head(5)[['planet_temp','log_H2O','log_CO2']].to_string())
print('Simulation:')
print(sim.head(5)[['planet_temp','log_H2O','log_CO2']].to_string())

# Correlation between sim data and targets for labeled rows
labeled_ids = labeled['planet_ID'].values
sim_labeled = sim[sim['planet_ID'].isin(labeled_ids)].sort_values('planet_ID')
target_labeled = labeled.sort_values('planet_ID')

print('\nCorrelation between simulation data and retrieval targets (labeled set):')
for col in ['planet_temp', 'log_H2O', 'log_CO2', 'log_CH4', 'log_CO', 'log_NH3']:
    corr = np.corrcoef(sim_labeled[col].values, target_labeled[col].values)[0,1]
    print(f'  {col}: corr={corr:.4f}')

print("\n" + "=" * 60)
print("FEATURE CORRELATION WITH TARGETS")
print("=" * 60)

supp_labeled = supp.loc[labeled_ids]
for target_col in ['planet_temp', 'log_H2O', 'log_CO2', 'log_CH4', 'log_CO', 'log_NH3']:
    print(f'\n{target_col} correlations with supplementary features:')
    y = labeled.set_index('planet_ID')[target_col]
    for feat in supp.columns:
        corr = np.corrcoef(supp_labeled[feat].values, y.values)[0,1]
        print(f'  {feat}: {corr:.4f}')

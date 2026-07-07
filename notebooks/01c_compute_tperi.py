#!/usr/bin/env python
"""Compute t_peri (time of the most recent pericentric passage) for Boo III.

Seeded 400-draw MC over the six 6D coordinates (independent Gaussians with the
posterior-std widths from output/orbit_per_component_summary.npz), integrated
backward 0.6 Gyr in McMillan17 with and without the LMC (Table 5 LMC 6D,
Table 5 solar motion). Produces the t_peri values quoted in Section 5.1:
0.139 +/- 0.006 Gyr (no LMC), 0.137 +/- 0.006 Gyr (with LMC).

Run from the repository root:  python notebooks/01c_compute_tperi.py   (~1 min)
"""
import numpy as np, pandas as pd
from pathlib import Path
PROJ = Path(__file__).resolve().parent.parent
OUT = PROJ / 'output'
import astropy.units as u
from galpy.orbit import Orbit
from galpy.potential import HernquistPotential, MovingObjectPotential, ChandrasekharDynamicalFrictionForce
from galpy.potential.mwpotentials import McMillan17
from galpy.util.conversion import get_physical

np.random.seed(20260706)
RA0, DEC0 = 209.5567, 26.5529
g = pd.read_hdf(OUT / 'boo3_gmm_samples.h5', key='samples')
pmr, pmd, vh = float(g['pmr_0'].median()), float(g['pmd_0'].median()), float(g['vhel_0'].median())
SM = [-12.9, 12.5, 7.78]
LMC_6D = [78.76, -69.19, 49.59, 1.91, 0.229, 262.2]
# 1-sigma inputs: same convention as 01_compute_orbits.py (posterior stds via errors_6D)
z = np.load(OUT / 'orbit_per_component_summary.npz', allow_pickle=True)
err = z['errors_6D'].astype(float)
print("errors_6D:", err)
N = 400
draws = np.column_stack([
    np.random.normal(RA0,  err[0], N), np.random.normal(DEC0, err[1], N),
    np.random.normal(48.47, err[2], N), np.random.normal(pmr, err[3], N),
    np.random.normal(pmd, err[4], N), np.random.normal(vh,  err[5], N)])

base = [p for p in McMillan17]
mass_lmc = 1.38e11; rscale = 16.09; rhm = rscale*(1+np.sqrt(2))
orb_lmc = Orbit(LMC_6D, radec=True, solarmotion=SM, **get_physical(base))
cdf = ChandrasekharDynamicalFrictionForce(GMs=mass_lmc*u.Msun, rhm=rhm*u.kpc, dens=base[1], **get_physical(base))
orb_lmc.integrate(-np.linspace(0,5,1001)*u.Gyr, base+[cdf])
lmcpot = HernquistPotential(amp=2*mass_lmc*u.Msun, a=rscale*u.kpc, **get_physical(base))
pot_lmc = base + [MovingObjectPotential(orb_lmc, pot=lmcpot, **get_physical(base))]
phys = get_physical(McMillan17)

ts = np.linspace(0, 0.6, 1201) * u.Gyr
tt = ts.to_value(u.Gyr)

def tperi(pot, label):
    o = Orbit(draws, radec=True, solarmotion=SM, ro=phys['ro'], vo=phys['vo'])
    o.integrate(-ts, pot)
    x = o.x(-ts); y = o.y(-ts); zz = o.z(-ts)
    r = np.sqrt(x**2 + y**2 + zz**2)   # (N, ntime)
    tp = np.full(len(draws), np.nan)
    for i in range(len(draws)):
        ri = r[i]
        for k in range(1, len(tt)-1):
            if ri[k] < ri[k-1] and ri[k] < ri[k+1]:
                tp[i] = tt[k]; break
    tp = tp[np.isfinite(tp)]
    med = np.median(tp); lo, hi = np.percentile(tp, [16, 84])
    print(f"{label}: t_peri = {med:.4f} +{hi-med:.4f} -{med-lo:.4f} Gyr  (N={len(tp)})")
    return med, lo, hi

tperi(base, "no LMC (McMillan17)")
tperi(pot_lmc, "with LMC (McMillan17+LMC)")
print("DONE tperi MC")

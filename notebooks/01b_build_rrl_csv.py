"""Build the 5-row machine-readable CSV for the Boo III RR Lyrae sample.

Joins the Gaia DR3 RR Lyrae catalogue stamp (``data/gaiadr3_RRLyrae_boo3_5deg.csv``)
with the S5 DR2 spectroscopic measurements for the three S5-identified RRLs and
the distance-modulus solutions from Section 4 of the paper, and emits

    output/boo3_5rrl_machine_readable.csv

mirroring the column conventions of ``boo3_21mem_machine_readable.csv`` where
possible.  S5-specific columns (decam_g0/r0, vel_calib*, best_sn_1700d) are left
blank for the two literature-only RRLs from Geha+2026 and Carlin+2018.

The S5 RVs, S/Ns, DECam photometry, and distance solutions are hard-coded from
the paper because the underlying S5 DR2 catalogue is not yet public.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GAIA_RRL_CSV = ROOT / "data" / "gaiadr3_RRLyrae_boo3_5deg.csv"
OUT_CSV      = ROOT / "output" / "boo3_5rrl_machine_readable.csv"

# Ellipse-centroid adopted in this work (matches 01_compute_gmm.py + Table 4)
RA_BOO3  = 209.5567   # deg
DEC_BOO3 = 26.5529    # deg

# --- per-RRL values from the paper (Section 4 / Table 2) -----------------------
# Order: 3 S5 RRLs (top), then Geha+2026 RRL, then Carlin+2018 RRL.
RRL_ROWS = [
    # (source_id,           catalog,     decam_g0, decam_r0,  vel,     vel_err, snr, A_G,    mu,    mu_err, d_kpc, d_kpc_err)
    (1450735121027824000,  "S5",         19.01,    18.74,    192.08,   5.66,   3.5, 0.034, 18.39, 0.14,   47.7,  3.1),
    (1450750170592551040,  "S5",         18.92,    18.83,    188.08,  12.29,   2.4, 0.038, 18.50, 0.14,   50.0,  3.2),
    (1451041850411971840,  "S5",         18.90,    18.66,    184.33,   7.99,   3.0, 0.048, 18.39, 0.14,   47.6,  3.1),
    (1450796178282259072,  "Geha2026",   None,     None,     None,    None,  None, 0.040, 18.44, 0.14,   48.8,  3.1),
    (1258556500130302080,  "Carlin2018", None,     None,     None,    None,  None, 0.034, 18.42, 0.14,   48.2,  3.1),
]

# --- load Gaia DR3 stamp and pick the 5 rows -----------------------------------
gaia = pd.read_csv(GAIA_RRL_CSV, dtype={"source_id": "int64"})
sids = [r[0] for r in RRL_ROWS]
g    = gaia[gaia["source_id"].isin(sids)].set_index("source_id")
missing = [s for s in sids if s not in g.index]
assert not missing, f"missing Gaia DR3 RRL rows for: {missing}"

# --- assemble the output rows --------------------------------------------------
out = []
for (sid, cat, g0, r0, vhel, vhel_err, snr, ag, mu, mu_err, d, d_err) in RRL_ROWS:
    gi = g.loc[sid]
    ra, dec = float(gi["ra"]), float(gi["dec"])
    out.append({
        "source_id":        sid,
        "source_catalog":   cat,
        "ra":               ra,
        "dec":              dec,
        "ra_delta":         (ra - RA_BOO3) * math.cos(math.radians(dec)),
        "dec_delta":        dec - DEC_BOO3,
        "rrl_type":         gi["best_classification"],
        "period_days":      float(gi["PERIOD"]),
        "decam_g0":         g0,
        "decam_r0":         r0,
        "vel_calib":        vhel,
        "vel_calib_std":    vhel_err,
        "best_sn_1700d":    snr,
        "pmra":             float(gi["pmra"]),
        "pmdec":            float(gi["pmdec"]),
        "pmra_error":       float(gi["pmra_error"]),
        "pmdec_error":      float(gi["pmdec_error"]),
        "pmra_pmdec_corr":  float(gi["pmra_pmdec_corr"]),
        "G_int":            float(gi["int_average_g"]),
        "G_int_error":      float(gi["int_average_g_error"]),
        "A_G":              ag,
        "m_minus_M":        mu,
        "m_minus_M_err":    mu_err,
        "distance_kpc":     d,
        "distance_kpc_err": d_err,
    })

df = pd.DataFrame(out)

OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT_CSV, index=False, float_format="%.6g")

print(f"wrote {OUT_CSV.relative_to(ROOT)} ({len(df)} rows, {len(df.columns)} columns)")
print(df.to_string(index=False))

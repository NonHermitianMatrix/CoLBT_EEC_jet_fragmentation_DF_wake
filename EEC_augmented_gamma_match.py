import numpy as np
import pandas as pd
import ROOT
from ROOT import TFile, TH1D, TLorentzVector, gROOT
import math
import os
import random
import traceback
import gc
from scipy.interpolate import make_interp_spline
from functools import lru_cache
from scipy.interpolate import CubicSpline
from spec_new import *
from const import *

gROOT.SetBatch(True)

MAX_DR = 0.5
# Written by m12mixed_etabase_creation.py
MB_DATAPATH = "/home/EEC_paper_macros/final_paper_macros/CoLBT_Minimum_Bias_Regional_deta"
RANDOM_SEED = 22
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

def map_ang_mpitopi(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi

def delta_r(eta1, phi1, eta2, phi2):
    dphi = map_ang_mpitopi(phi1 - phi2)
    deta = eta1 - eta2
    return np.sqrt(deta**2 + dphi**2)

def vec_pt_sum(df, mask):
    if not np.any(mask):
        return 0.0
    px_sum = (df.loc[mask, 'pt'] * np.cos(df.loc[mask, 'phi']) * df.loc[mask, 'weight']).sum()
    py_sum = (df.loc[mask, 'pt'] * np.sin(df.loc[mask, 'phi']) * df.loc[mask, 'weight']).sum()
    return np.sqrt(px_sum**2 + py_sum**2)

def cumsum_by_radius(dr, vals_list, radii):
    n_r = len(radii)
    if len(dr) == 0:
        return [np.zeros(n_r) for _ in vals_list]
    sort_idx = np.argsort(dr)
    sorted_dr = dr[sort_idx]
    cums = [np.cumsum(v[sort_idx]) for v in vals_list]
    indices = np.searchsorted(sorted_dr, radii, side='left')
    n = len(dr)
    valid = indices > 0
    capped = np.minimum(indices - 1, n - 1)
    return [np.where(valid, c[capped], 0.0) for c in cums]

# ----------------------------------------------------------------------
# Event and particle selection of the paper (Sec. II A and Fig. 1 caption)
# ----------------------------------------------------------------------
MIN_GAMMA_PT = 100.0                    # pT,gamma > 100 GeV/c
MAX_GAMMA_ETA = 1.44                    # |eta_gamma| < 1.44
MIN_JET_PT = 50.0                       # pT,jet > 50 GeV/c
MAX_JET_ETA = 1.6                       # |eta_jet| < 1.6
MIN_DPHI_GAMMA_JET = 2.0 * np.pi / 3.0  # |phi_jet - phi_gamma| > 2pi/3
MIN_HADRON_PT = 0.02                    # charged hadron pT > 20 MeV/c

def passes_paper_selection(gamma_px, gamma_py, gamma_pz, jet_px, jet_py, jet_eta):
    """True if the gamma-jet pair passes the photon, jet and back-to-back cuts of the paper."""
    gamma_pt = np.hypot(gamma_px, gamma_py)
    jet_pt = np.hypot(jet_px, jet_py)
    if not (gamma_pt > MIN_GAMMA_PT and jet_pt > MIN_JET_PT):
        return False
    gamma_eta = np.arcsinh(gamma_pz / gamma_pt)
    if not (np.abs(gamma_eta) < MAX_GAMMA_ETA and np.abs(jet_eta) < MAX_JET_ETA):
        return False
    dphi = map_ang_mpitopi(np.arctan2(jet_py, jet_px) - np.arctan2(gamma_py, gamma_px))
    return bool(np.abs(dphi) > MIN_DPHI_GAMMA_JET)

def event_passes_paper_selection(gamma_df, hadjet_df):
    """Apply the selection to the first photon and first jet of an event."""
    g, j = gamma_df.iloc[0], hadjet_df.iloc[0]
    return passes_paper_selection(g["px"], g["py"], g["pz"], j["px"], j["py"], j["eta"])

@lru_cache(maxsize=16)
def read_spec_file(filename):
    """Read dNdEtaPtdPtdPhi_Charged.dat once and keep the last few events in memory."""
    spec = np.loadtxt(filename).reshape(NY, NPT, NPHI) / (HBARC**3.0)
    spec.setflags(write=False)
    return spec

def rotate_spec_in_phi(spec, angle):
    """Rotate a soft-hadron spectrum by +angle around the beam axis.
    The rotated spectrum is evaluated on the PHI grid, so that the signal and the
    mixed events keep the same grid, and the yield of each (eta, pT) bin is conserved."""
    phi_ext = np.append(PHI, PHI[0] + 2.0 * np.pi)
    spec_ext = np.concatenate((spec, spec[:, :, :1]), axis=2)
    spline = CubicSpline(phi_ext, spec_ext, axis=2, bc_type="periodic")
    phi_query = (PHI - angle - PHI[0]) % (2.0 * np.pi) + PHI[0]
    rotated = np.clip(spline(phi_query), 0.0, None)
    phi_w = np.pi * np.concatenate((gaulew48, gaulew48[::-1]))
    old = (spec * phi_w).sum(axis=2, keepdims=True)
    new = (rotated * phi_w).sum(axis=2, keepdims=True)
    return rotated * np.divide(old, new, out=np.ones_like(old), where=new > 0)

def load_hadron_particles(filepath, jet_eta=None, jet_phi=None):
    try:
        hadron_path = os.path.join(filepath, "hadron.dat")
        if not os.path.exists(hadron_path):
            return pd.DataFrame()

        hadron_df = pd.read_csv(hadron_path, sep=r'\s+', names=["pid", "px","py","pz","E"], engine='python')
        if hadron_df.empty:
            return pd.DataFrame()

        hadron_df["pt"] = np.sqrt(hadron_df["px"]**2 + hadron_df["py"]**2)
        hadron_df["p"] = np.sqrt(hadron_df["pt"]**2 + hadron_df["pz"]**2)
        hadron_df["phi"] = np.arctan2(hadron_df["py"], hadron_df["px"])

        p_minus_pz = hadron_df["p"] - hadron_df["pz"]
        valid_eta = p_minus_pz > 1e-9
        hadron_df["eta"] = np.nan
        hadron_df.loc[valid_eta, "eta"] = 0.5 * np.log((hadron_df.loc[valid_eta, "p"] + hadron_df.loc[valid_eta, "pz"]) / p_minus_pz[valid_eta])
        hadron_df.dropna(subset=['eta'], inplace=True)

        hadron_df["phi"] = map_ang_mpitopi(hadron_df["phi"])
        print(f"Found {len(hadron_df)} total particles in hadron.dat")

        charged_pids = [211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13]
        charged_particles_df = hadron_df[np.abs(hadron_df["pid"]).isin(charged_pids) & (hadron_df["pt"] > MIN_HADRON_PT)].copy()
        print(f"Selected {len(charged_particles_df)} charged particles")

        if jet_eta is not None and jet_phi is not None:
            dr_to_jet = delta_r(charged_particles_df["eta"], charged_particles_df["phi"], jet_eta, jet_phi)
            charged_particles_df = charged_particles_df[dr_to_jet < MAX_DR]

        charged_particles_df["source"] = "signal_hadron"
        charged_particles_df["weight"] = 1.0
        charged_particles_df.rename(columns={'E': 'energy'}, inplace=True)
        final_cols = ["pt", "eta", "phi", "pid", "source", "weight", "energy"]

        particles_in_cone = charged_particles_df[[col for col in final_cols if col in charged_particles_df.columns]]
        print(f"Added {len(particles_in_cone)} charged particles from hadron.dat within dR<{MAX_DR}")
        return particles_in_cone

    except Exception as e:
        print(f"Error processing hadron.dat: {e}")
        return pd.DataFrame()

def load_spec_particles(filepath, jet_eta=None, jet_phi=None, cone_radius=None, pt_min=0.0, pt_max=np.inf, event_plane=None, rotate_by=None):
    try:
        event_charged_dat = os.path.join(filepath, "dNdEtaPtdPtdPhi_Charged.dat")
        if not os.path.exists(event_charged_dat):
            print(f"dNdEtaPtdPtdPhi_Charged.dat not found in {filepath}")
            return pd.DataFrame()

        spec_data = read_spec_file(event_charged_dat)
        if rotate_by:
            spec_data = rotate_spec_in_phi(spec_data, rotate_by)

        spec_trans = spec_data.transpose(0, 2, 1).reshape(-1, NPT)
        if np.all(spec_trans <= 0):
            print("No spec particles found.")
            return pd.DataFrame()

        integrand = spec_trans * PT
        integrand = np.hstack((np.zeros((integrand.shape[0], 1)), integrand))
        pt_ext = np.concatenate(([0.0], PT))

        bspl = make_interp_spline(pt_ext, integrand, k=3, axis=1)
        antideriv = bspl.antiderivative()

        pt_bin_edges = np.zeros(NPT + 1)
        pt_bin_edges[0] = 0.0
        for j in range(NPT):
            if j < NPT - 1:
                pt_bin_edges[j + 1] = (PT[j] + PT[j + 1]) / 2.0
            else:
                pt_bin_edges[j + 1] = PT[j] + (PT[j] - PT[j - 1]) / 2.0

        effective_pt_max = pt_ext[-1]
        if pt_max is not None and np.isfinite(pt_max):
            effective_pt_max = min(pt_max, pt_ext[-1])

        eval_pts = np.clip(pt_bin_edges, 0, effective_pt_max)
        integrals = antideriv(eval_pts)
        bin_counts = integrals[:, 1:] - integrals[:, :-1]

        eta_w = np.empty(NY, dtype=np.float64)
        eta_w[1:-1] = (Y[2:] - Y[:-2]) / 2.0
        eta_w[0] = (Y[1] - Y[0]) / 2.0
        eta_w[-1] = (Y[-1] - Y[-2]) / 2.0

        phi_w = np.pi * np.concatenate((gaulew48, gaulew48[::-1]))

        area_weights = (eta_w[:, None] * phi_w[None, :]).reshape(-1)
        particle_counts = bin_counts * area_weights[:, None]

        particle_counts_3d = particle_counts.reshape(NY, NPHI, NPT).transpose(0, 2, 1)

        eta_grid, pt_grid, phi_grid = np.meshgrid(Y, PT, PHI, indexing='ij')

        eta_flat = eta_grid.flatten()
        pt_flat = pt_grid.flatten()
        phi_flat = map_ang_mpitopi(phi_grid.flatten())
        particle_counts_flat = particle_counts_3d.flatten()

        mask = (particle_counts_flat > 0) & (pt_flat > MIN_HADRON_PT) & (pt_flat >= pt_min)
        if pt_max is not None and np.isfinite(pt_max):
            mask &= (pt_flat <= pt_max)

        if not np.any(mask):
            print("No spec particles found in pt range.")
            return pd.DataFrame()

        particles_df = pd.DataFrame({
            "pt": pt_flat[mask],
            "eta": eta_flat[mask],
            "phi": phi_flat[mask],
            "weight": particle_counts_flat[mask],
            "source": "spec"
        })

        if event_plane is not None:
            particles_df["phi"] = map_ang_mpitopi(particles_df["phi"] - event_plane)

        if jet_eta is not None and jet_phi is not None and cone_radius is not None:
            dr_to_jet = delta_r(particles_df["eta"], particles_df["phi"], jet_eta, jet_phi)
            particles_df = particles_df[dr_to_jet < cone_radius]

        total_particles = particles_df['weight'].sum()
        cone_msg = f"within dR<{cone_radius}" if cone_radius is not None else "(no cone limit)"
        print(f"Added {total_particles:.2f} particles (from {len(particles_df)} bins) from spec data {cone_msg} [spline integral]")
        return particles_df

    except Exception as e:
        print(f"Error processing spec data: {e}")
        return pd.DataFrame()

def load_newconrecom_particles(filepath, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=None):
    try:
        newcon_path = os.path.join(filepath, "NewConRecom.dat")
        if not os.path.exists(newcon_path):
            return pd.DataFrame()

        newcon_df = pd.read_csv(newcon_path, sep=r'\s+', names=["pid","px","py","pz","E","mass","x","y","z","t"], engine='python')
        if newcon_df.empty: return pd.DataFrame()

        newcon_df["pt"] = np.sqrt(newcon_df["px"]**2 + newcon_df["py"]**2)
        newcon_df["p"] = np.sqrt(newcon_df["pt"]**2 + newcon_df["pz"]**2)
        newcon_df["phi"] = map_ang_mpitopi(np.arctan2(newcon_df["py"], newcon_df["px"]))

        p_minus_pz = newcon_df["p"] - newcon_df["pz"]
        valid_eta = p_minus_pz > 1e-9
        newcon_df["eta"] = np.nan
        newcon_df.loc[valid_eta, "eta"] = 0.5 * np.log((newcon_df.loc[valid_eta, "p"] + newcon_df.loc[valid_eta, "pz"]) / p_minus_pz[valid_eta])
        newcon_df.dropna(subset=['eta'], inplace=True)

        charged_pids = [211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13]
        charged_particles_df = newcon_df[np.abs(newcon_df["pid"]).isin(charged_pids) & (newcon_df["pt"] > MIN_HADRON_PT)].copy()
        print(f"Found {len(charged_particles_df)} charged particles in NewConRecom.dat")

        if event_plane is not None:
            charged_particles_df["phi"] = map_ang_mpitopi(charged_particles_df["phi"] - event_plane)

        if jet_eta is not None and jet_phi is not None and cone_radius is not None:
            dr_to_jet = delta_r(charged_particles_df["eta"], charged_particles_df["phi"], jet_eta, jet_phi)
            final_df = charged_particles_df[dr_to_jet < cone_radius].copy()
        else:
            final_df = charged_particles_df.copy()

        final_df["source"] = "newcon"
        final_df["weight"] = 1.0
        final_cols = ["pt", "eta", "phi", "source", "weight"]

        cone_msg = f"within dR<{cone_radius}" if cone_radius is not None else "(no cone limit)"
        print(f"Added {len(final_df)} particles from NewConRecom.dat {cone_msg}")
        return final_df[final_cols]

    except Exception as e:
        print(f"Error processing NewConRecom.dat: {e}")
        return pd.DataFrame()

def load_particles_for_event_plane(filepath):
    """All charged particles of an event, unrotated."""
    return pd.concat([load_spec_particles(filepath), load_newconrecom_particles(filepath)], ignore_index=True)

def load_colbt_mixed_particles(event_idx, particle_type, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=None, pt_min=None, pt_max=None):
    try:
        base_path = os.path.join(MB_DATAPATH, f"event{event_idx}", particle_type)

        # Rotate the mixed event so that its own event plane matches that of the signal event
        rotate_by = None
        if event_plane is not None:
            own_plane = calc_event_plane(load_particles_for_event_plane(base_path))
            rotate_by = map_ang_mpitopi(event_plane - own_plane)

        spec_df = load_spec_particles(base_path, jet_eta=None, jet_phi=None, cone_radius=None,
                                     pt_min=pt_min if pt_min is not None else 0.0,
                                     pt_max=pt_max if pt_max is not None else np.inf,
                                     event_plane=None, rotate_by=rotate_by)

        newcon_df = load_newconrecom_particles(base_path, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=None)
        if rotate_by and not newcon_df.empty:
            newcon_df["phi"] = map_ang_mpitopi(newcon_df["phi"] + rotate_by)

        if newcon_df is not None and not newcon_df.empty:
            if pt_min is not None:
                newcon_df = newcon_df[newcon_df["pt"] >= pt_min]
            if pt_max is not None:
                newcon_df = newcon_df[newcon_df["pt"] <= pt_max]

        if particle_type in ["m1", "m2"]:
            if not spec_df.empty:
                spec_df["source"] = f"spec_{particle_type}"
            if not newcon_df.empty:
                newcon_df["source"] = f"newcon_{particle_type}"

        combined_df = pd.concat([spec_df, newcon_df], ignore_index=True)

        if combined_df.empty:
            return pd.DataFrame()

        if event_plane is not None:
            combined_df["phi"] = map_ang_mpitopi(combined_df["phi"] - event_plane)

        if jet_eta is not None and jet_phi is not None and cone_radius is not None:
            dr_to_jet = delta_r(combined_df["eta"], combined_df["phi"], jet_eta, jet_phi)
            final_df = combined_df[dr_to_jet < cone_radius].copy()
        else:
            final_df = combined_df.copy()

        total_particles = final_df['weight'].sum()
        cone_msg = f"within dR<{cone_radius}" if cone_radius is not None else "(no cone limit)"
        print(f"Added {total_particles:.2f} particles (from {len(final_df)} entries) from CoLBT {particle_type} {cone_msg}")
        return final_df

    except Exception as e:
        print(f"Error processing CoLBT {particle_type} for event {event_idx}: {e}")
        return pd.DataFrame()

def calc_event_plane(particles_df):
    if particles_df.empty:
        return 0.0

    phi = particles_df["phi"].to_numpy()
    weight = particles_df["weight"].to_numpy()

    q2_x = np.sum(weight * np.cos(2 * phi))
    q2_y = np.sum(weight * np.sin(2 * phi))

    return map_ang_mpitopi(np.arctan2(q2_y, q2_x) / 2.0) if (q2_x != 0 or q2_y != 0) else 0.0


def get_histogram_weights_vectorized(hist, deta_array, dphi_array):
    if hist is None:
        return np.ones_like(deta_array)

    nx = hist.GetNbinsX()
    ny = hist.GetNbinsY()
    xmin = hist.GetXaxis().GetXmin()
    xmax = hist.GetXaxis().GetXmax()
    ymin = hist.GetYaxis().GetXmin()
    ymax = hist.GetYaxis().GetXmax()

    ix = ((deta_array - xmin) * nx / (xmax - xmin)).astype(np.int32)
    iy = ((dphi_array - ymin) * ny / (ymax - ymin)).astype(np.int32)

    ix = np.clip(ix, 0, nx - 1)
    iy = np.clip(iy, 0, ny - 1)

    hist_array = np.zeros((nx, ny))
    for i in range(nx):
        for j in range(ny):
            hist_array[i, j] = hist.GetBinContent(i+1, j+1)

    weights = hist_array[ix, iy]

    return weights


def get_weights_from_np_hist(hist_info, deta_array, dphi_array):
    if hist_info is None:
        return np.ones_like(deta_array)

    h_np = hist_info["array"]
    nx, ny = hist_info["nx"], hist_info["ny"]
    xmin, xmax = hist_info["xmin"], hist_info["xmax"]
    ymin, ymax = hist_info["ymin"], hist_info["ymax"]

    ix = np.clip(((deta_array - xmin) * nx / (xmax - xmin)).astype(np.int32), 0, nx - 1)
    iy = np.clip(((dphi_array - ymin) * ny / (ymax - ymin)).astype(np.int32), 0, ny - 1)

    weights = h_np[ix, iy]

    return weights

def select_equal_particles(df1, df2):
    if df1.empty or df2.empty:
        return df1.copy(), df2.copy()
    n1, n2 = len(df1), len(df2)
    if n1 == n2:
        return df1.copy(), df2.copy()
    elif n1 > n2:
        return df1.sample(n=n2, random_state=RANDOM_SEED).copy(), df2.copy()
    else:
        return df1.copy(), df2.sample(n=n1, random_state=RANDOM_SEED).copy()

def rotate_particles_to_match_axes(particles_df, old_axis_eta, old_axis_phi, new_axis_eta, new_axis_phi):
    if particles_df.empty:
        return particles_df.copy()
    deta = new_axis_eta - old_axis_eta
    dphi = map_ang_mpitopi(new_axis_phi - old_axis_phi)
    rotated_df = particles_df.copy()
    rotated_df["eta"] += deta
    rotated_df["phi"] = map_ang_mpitopi(rotated_df["phi"] + dphi)
    return rotated_df

def find_matching_pp_event(pb_gamma_pt, available_pp_events):
    tolerance = 0.05 * pb_gamma_pt
    for i, (pp_idx, pp_gamma_pt_val) in enumerate(available_pp_events):
        if abs(pp_gamma_pt_val - pb_gamma_pt) < tolerance:
            return i, pp_idx, pp_gamma_pt_val
    return -1, -1, None

def find_zero_crossing(radii, values):
    for i in range(len(values) - 1):
        if values[i] * values[i + 1] < 0:
            r1, r2 = radii[i], radii[i + 1]
            v1, v2 = values[i], values[i + 1]
            return r1 - v1 * (r2 - r1) / (v2 - v1)
    return -1.0

def _fill_eec_self_pairs(particles_df, jet_pt, jet_eta, jet_phi, hist_dict, active_pt_bins, p_ch_T_cut, n_exponents, delta_r_max, ratio_hist_info=None):
    if len(particles_df) < 2 or jet_pt < 1e-6: return

    pt = particles_df["pt"].to_numpy(dtype=np.float64)
    eta = particles_df["eta"].to_numpy(dtype=np.float64)
    phi = particles_df["phi"].to_numpy(dtype=np.float64)
    w = particles_df.get("weight", pd.Series(np.ones_like(pt), index=particles_df.index)).to_numpy(dtype=np.float64)
    source = particles_df.get("source", pd.Series(["unknown"]*len(pt), index=particles_df.index)).to_numpy()

    w_modified = w.copy()

    if ratio_hist_info is not None:
        m1m2_mask = (source == "spec_m1") | (source == "spec_m2") | (source == "newcon_m1") | (source == "newcon_m2")
        if np.any(m1m2_mask):
            deta_to_jet = eta[m1m2_mask] - jet_eta
            dphi_to_jet = map_ang_mpitopi(phi[m1m2_mask] - jet_phi)
            correction_factors = get_weights_from_np_hist(ratio_hist_info, deta_to_jet, dphi_to_jet)
            w_modified[m1m2_mask] *= correction_factors

    n = len(pt)
    i, j = np.triu_indices(n, k=1)

    dr = delta_r(eta[i], phi[i], eta[j], phi[j])
    mask = dr <= delta_r_max
    if not np.any(mask): return

    dr = dr[mask]

    pt1, pt2 = pt[i][mask], pt[j][mask]
    w1, w2 = w_modified[i][mask], w_modified[j][mask]

    base_weight = w1 * w2
    pt_prod_term = (pt1 * pt2) / (jet_pt**2)

    for n_exp in n_exponents:
        pair_weight = base_weight * (pt_prod_term ** n_exp) if n_exp > 0 else base_weight
        for pt_min, pt_max in active_pt_bins:
            key = (n_exp, pt_min, pt_max, p_ch_T_cut)
            hist = hist_dict.get(key)
            if hist:
                hist.FillN(len(dr), dr, pair_weight)

def _fill_eec_cross_pairs(df1, df2, jet_pt, jet_eta, jet_phi, hist_dict, active_pt_bins, p_ch_T_cut, n_exponents, delta_r_max, ratio_hist_info=None):
    if df1.empty or df2.empty or jet_pt < 1e-6: return

    pt1 = df1["pt"].to_numpy(dtype=np.float64)
    eta1 = df1["eta"].to_numpy(dtype=np.float64)
    phi1 = df1["phi"].to_numpy(dtype=np.float64)
    w1 = df1.get("weight", pd.Series(np.ones_like(pt1), index=df1.index)).to_numpy(dtype=np.float64)
    source1 = df1.get("source", pd.Series(["unknown"]*len(pt1), index=df1.index)).to_numpy()

    w1_modified = w1.copy()
    if ratio_hist_info is not None:
        m1m2_mask1 = (source1 == "spec_m1") | (source1 == "spec_m2") | (source1 == "newcon_m1") | (source1 == "newcon_m2")
        if np.any(m1m2_mask1):
            deta_to_jet1 = eta1[m1m2_mask1] - jet_eta
            dphi_to_jet1 = map_ang_mpitopi(phi1[m1m2_mask1] - jet_phi)
            correction_factors1 = get_weights_from_np_hist(ratio_hist_info, deta_to_jet1, dphi_to_jet1)
            w1_modified[m1m2_mask1] *= correction_factors1

    pt2 = df2["pt"].to_numpy(dtype=np.float64)
    eta2 = df2["eta"].to_numpy(dtype=np.float64)
    phi2 = df2["phi"].to_numpy(dtype=np.float64)
    w2 = df2.get("weight", pd.Series(np.ones_like(pt2), index=df2.index)).to_numpy(dtype=np.float64)
    source2 = df2.get("source", pd.Series(["unknown"]*len(pt2), index=df2.index)).to_numpy()

    w2_modified = w2.copy()
    if ratio_hist_info is not None:
        m1m2_mask2 = (source2 == "spec_m1") | (source2 == "spec_m2") | (source2 == "newcon_m1") | (source2 == "newcon_m2")
        if np.any(m1m2_mask2):
            deta_to_jet2 = eta2[m1m2_mask2] - jet_eta
            dphi_to_jet2 = map_ang_mpitopi(phi2[m1m2_mask2] - jet_phi)
            correction_factors2 = get_weights_from_np_hist(ratio_hist_info, deta_to_jet2, dphi_to_jet2)
            w2_modified[m1m2_mask2] *= correction_factors2

    dr = delta_r(eta1[:, None], phi1[:, None], eta2[None, :], phi2[None, :]).flatten()
    mask = dr <= delta_r_max
    if not np.any(mask): return

    dr = dr[mask]

    pt1_pairs = np.broadcast_to(pt1[:, None], (len(pt1), len(pt2))).flatten()[mask]
    pt2_pairs = np.broadcast_to(pt2[None, :], (len(pt1), len(pt2))).flatten()[mask]

    w1_pairs = np.broadcast_to(w1_modified[:, None], (len(pt1), len(pt2))).flatten()[mask]
    w2_pairs = np.broadcast_to(w2_modified[None, :], (len(pt1), len(pt2))).flatten()[mask]

    base_weight = w1_pairs * w2_pairs
    pt_prod_term = (pt1_pairs * pt2_pairs) / (jet_pt**2)

    for n_exp in n_exponents:
        pair_weight = base_weight * (pt_prod_term ** n_exp) if n_exp > 0 else base_weight
        for pt_min, pt_max in active_pt_bins:
            key = (n_exp, pt_min, pt_max, p_ch_T_cut)
            hist = hist_dict.get(key)
            if hist:
                hist.FillN(len(dr), dr, pair_weight)

def save_checkpoint(hists, jet_counts, checkpoint_file, event_idx):
    try:
        saved_dir = ROOT.gDirectory.GetDirectory("")
        checkpoint = ROOT.TFile(checkpoint_file, "RECREATE")
        checkpoint.cd()

        event_tree = ROOT.TTree("checkpoint", "checkpoint")
        evt_idx = np.array([event_idx], dtype=np.int32)
        event_tree.Branch("event_idx", evt_idx, "event_idx/I")
        event_tree.Fill()
        event_tree.Write()

        for prefix, hist_dict in hists.items():
            dir_name = prefix.replace("_", "/")
            dirs = dir_name.split("/")
            current_dir = checkpoint

            for d in dirs:
                if not current_dir.GetDirectory(d):
                    current_dir.mkdir(d)
                current_dir = current_dir.GetDirectory(d)

            current_dir.cd()
            for key, hist in hist_dict.items():
                if hist:
                    hist.Write()

        checkpoint.cd()
        jet_counts[0].Write("pbpb_jet_counts")
        jet_counts[1].Write("pp_jet_counts")

        checkpoint.Close()
        if saved_dir:
            saved_dir.cd()
        print(f"  [Checkpoint saved at event {event_idx}]")

    except Exception as e:
        print(f"  Warning: Failed to save checkpoint: {e}")

def energy_energy_correlator_pbpbpp(
    pbpb_datapath, pp_datapath, hydro_datapath, outfilename,
    start_file, end_file, pp_start, pp_end
):
    print("Pre-scanning PP events to find available photons...")
    available_pp_events = []
    for pp_idx in range(pp_start, pp_end):
        pp_path = os.path.join(pp_datapath, f"event{pp_idx}")
        gamma_file = os.path.join(pp_path, "gamma.dat")
        hadjet_file = os.path.join(pp_path, "hadjet.dat")
        if not (os.path.exists(gamma_file) and os.path.exists(hadjet_file)): continue
        try:
            gamma_df = pd.read_csv(gamma_file, sep=r'\s+', names=["px","py","pz","E"], engine='python')
            hadjet_df = pd.read_csv(hadjet_file, sep=r'\s+', names=["jno","px","py","pz","E","eta"], engine='python')
            if not gamma_df.empty and not hadjet_df.empty and event_passes_paper_selection(gamma_df, hadjet_df):
                pp_gamma_pt = np.sqrt(gamma_df["px"][0]**2 + gamma_df["py"][0]**2)
                available_pp_events.append((pp_idx, pp_gamma_pt))
        except Exception:
            continue
    print(f"Found {len(available_pp_events)} PP events that pass the paper selection.")

    gamma_pt_bins = [(0, 500)]
    p_ch_T_cuts = [0.0]
    n_exponents = [1]
    delta_r_min, delta_r_max, n_bins = 0.01, 1.0, 40
    delta_r_bins = np.logspace(np.log10(delta_r_min), np.log10(delta_r_max), n_bins + 1)
    deta_bins, deta_min, deta_max = 50, -4.0, 4.0
    dphi_bins, dphi_min, dphi_max = 50, -np.pi, np.pi
    cone2_radii = np.arange(0.0, 1.8, 0.05)
    n_r = len(cone2_radii)
    Rj = 0.5

    max_residual_along_gamma = 10.0  # GeV/c, Sec. III

    hists = {}
    deta_dphi_hists = {}
    pt_tracking_stats = {}

    prefixes = ["pbpb_signal", "pbpb_sm1", "pbpb_m1m1", "pbpb_m1m2", "pbpb_spec_m1", "pbpb_newcon_cone", "pp_signal", "pp_sm1", "pp_m1m1", "pp_m1m2", "pp_hadron_cone"]
    for prefix in prefixes:
        hists[prefix] = {}
        for n_exp in n_exponents:
            for pt_min, pt_max in gamma_pt_bins:
                for p_cut in p_ch_T_cuts:
                    key = (n_exp, pt_min, pt_max, p_cut)
                    name = f"{prefix}_eec_n{n_exp}_jetpt{pt_min}to{pt_max}_pch{p_cut}"
                    title = f"{prefix.replace('_', ' ')} EEC n={n_exp}, pT {pt_min}-{pt_max}, p_ch>{p_cut};R_L;EEC"
                    hists[prefix][key] = ROOT.TH1D(name, title, n_bins, delta_r_bins)
                    hists[prefix][key].Sumw2()

    for pt_min, pt_max in gamma_pt_bins:
        for p_cut in p_ch_T_cuts:
            key = (pt_min, pt_max, p_cut)
            h_signal = ROOT.TH2D(f"h_deta_dphi_signal_jetpt{pt_min}to{pt_max}_pch{p_cut}", f"Signal #Delta#eta vs #Delta#phi (pT {pt_min}-{pt_max}, p_ch>{p_cut});#Delta#eta;#Delta#phi", deta_bins, deta_min, deta_max, dphi_bins, dphi_min, dphi_max)
            h_signal.Sumw2()
            h_mixed = ROOT.TH2D(f"h_deta_dphi_mixed_jetpt{pt_min}to{pt_max}_pch{p_cut}", f"Mixed #Delta#eta vs #Delta#phi (pT {pt_min}-{pt_max}, p_ch>{p_cut});#Delta#eta;#Delta#phi", deta_bins, deta_min, deta_max, dphi_bins, dphi_min, dphi_max)
            h_mixed.Sumw2()
            deta_dphi_hists[key] = {"signal": h_signal, "mixed": h_mixed}
            pt_tracking_stats[key] = {
                'n_events': 0,
                'jet_pt_sum': 0.0,
                'pdep_x_sum': 0.0, 'pdep_y_sum': 0.0,
                'px_sig_c1_sum': 0.0, 'py_sig_c1_sum': 0.0,
                'px_mix_c1_sum': 0.0, 'py_mix_c1_sum': 0.0,
                'pt_sig_c1_sum': 0.0, 'pt_mix_c1_sum': 0.0,
                'n_sig_c1_sum': 0.0, 'n_mix_c1_sum': 0.0,
                'px_sig_c2_sum': np.zeros(n_r), 'py_sig_c2_sum': np.zeros(n_r),
                'px_mix_c2_sum': np.zeros(n_r), 'py_mix_c2_sum': np.zeros(n_r),
                'pt_sig_c2_sum': np.zeros(n_r), 'pt_mix_c2_sum': np.zeros(n_r),
                'n_sig_c2_sum': np.zeros(n_r), 'n_mix_c2_sum': np.zeros(n_r),
                'min_rmag_radii': [],
                'abs_dpx_near_sum': 0.0,
                'abs_dpy_near_sum': 0.0,
                'abs_dpx_far_sum': np.zeros(n_r),
                'abs_dpy_far_sum': np.zeros(n_r),
                'abs_pdep_x_sum': 0.0,
                'abs_pdep_y_sum': 0.0,
            }

    n_pt_bins = len(gamma_pt_bins)
    pbpb_jet_counts = ROOT.TH1D("pbpb_jet_counts", "PbPb Jet Counts", n_pt_bins, 0, n_pt_bins)
    pp_jet_counts = ROOT.TH1D("pp_jet_counts", "PP Jet Counts", n_pt_bins, 0, n_pt_bins)
    for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
        pbpb_jet_counts.GetXaxis().SetBinLabel(i+1, f"{pt_min}-{pt_max} GeV")
        pp_jet_counts.GetXaxis().SetBinLabel(i+1, f"{pt_min}-{pt_max} GeV")

    phase1_passed_events = set()

    print("\n--- Starting Phase 1: Accumulating Correlation Data ---")
    for evt_idx in range(start_file, end_file):
        print(f"\n--- Phase 1: Processing event {evt_idx} ---")
        pbpb_path = os.path.join(pbpb_datapath, f"event{evt_idx}")
        colbt_mixed_path = os.path.join(MB_DATAPATH, f"event{evt_idx}")
        if not os.path.isdir(colbt_mixed_path):
            print(f"Mixed event directory not found for event {evt_idx}. Skipping.")
            continue

        try:
            hadjet_df = pd.read_csv(os.path.join(pbpb_path, "hadjet.dat"), sep=r'\s+', names=["jet_no","px","py","pz","E","eta"], engine='python')
            gamma_df = pd.read_csv(os.path.join(pbpb_path, "gamma.dat"), sep=r'\s+', names=["px","py","pz","E"], engine='python')
            if hadjet_df.empty or gamma_df.empty: continue
            if not event_passes_paper_selection(gamma_df, hadjet_df):
                print(f"  Event {evt_idx} fails the photon/jet selection. Skipping.")
                continue
        except Exception as e:
            print(f"Could not read files for PbPb event {evt_idx}: {e}")
            continue

        all_spec_for_ep = load_spec_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, pt_min=0.0, pt_max=np.inf, event_plane=None)
        all_newcon_for_ep = load_newconrecom_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=None)
        all_particles_for_ep = pd.concat([all_spec_for_ep, all_newcon_for_ep], ignore_index=True)
        event_plane = calc_event_plane(all_particles_for_ep)

        jet_row = hadjet_df.iloc[0]
        jet_pt = np.sqrt(jet_row["px"]**2+jet_row["py"]**2)
        jet_eta = jet_row["eta"]
        jet_phi_raw = map_ang_mpitopi(np.arctan2(jet_row["py"],jet_row["px"]))
        jet_phi = map_ang_mpitopi(jet_phi_raw - event_plane)
        pb_gamma_pt = np.sqrt(gamma_df["px"].iloc[0]**2 + gamma_df["py"].iloc[0]**2)
        active_pt_bins = [(pt_min, pt_max) for pt_min, pt_max in gamma_pt_bins if pt_min <= pb_gamma_pt < pt_max]
        if not active_pt_bins: continue

        gamma_px_raw = gamma_df["px"].iloc[0]
        gamma_py_raw = gamma_df["py"].iloc[0]
        jet_px_raw = jet_row["px"]
        jet_py_raw = jet_row["py"]
        cos_ep = np.cos(event_plane)
        sin_ep = np.sin(event_plane)
        gamma_px_rot = gamma_px_raw * cos_ep + gamma_py_raw * sin_ep
        gamma_py_rot = -gamma_px_raw * sin_ep + gamma_py_raw * cos_ep
        jet_px_rot = jet_px_raw * cos_ep + jet_py_raw * sin_ep
        jet_py_rot = -jet_px_raw * sin_ep + jet_py_raw * cos_ep
        pdep_x = gamma_px_rot - jet_px_rot
        pdep_y = gamma_py_rot - jet_py_rot

        # Unit vector along the photon axis
        ugamma_x = gamma_px_rot / pb_gamma_pt
        ugamma_y = gamma_py_rot / pb_gamma_pt

        pbpb_spec_all_df = load_spec_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, pt_min=0.0, pt_max=4.0, event_plane=event_plane)
        pbpb_newcon_all_df = load_newconrecom_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=event_plane)
        if not pbpb_newcon_all_df.empty:
            pbpb_newcon_all_df = pbpb_newcon_all_df[pbpb_newcon_all_df["pt"] <= 4.0]
            pbpb_spec_all_df = pd.concat([pbpb_spec_all_df, pbpb_newcon_all_df], ignore_index=True)
        pp_mixed_all_particles_df = load_colbt_mixed_particles(evt_idx, "mixed", jet_eta=None, jet_phi=None, cone_radius=None, event_plane=event_plane, pt_min=0, pt_max=4.0)

        cone2_eta = jet_eta
        cone2_phi = map_ang_mpitopi(jet_phi + np.pi)

        if not pbpb_spec_all_df.empty:
            s_pt = pbpb_spec_all_df["pt"].values
            s_eta = pbpb_spec_all_df["eta"].values
            s_phi = pbpb_spec_all_df["phi"].values
            s_w = pbpb_spec_all_df["weight"].values
            s_cos = np.cos(s_phi)
            s_sin = np.sin(s_phi)
            s_dr_c1 = delta_r(s_eta, s_phi, jet_eta, jet_phi)
            s_dr_c2 = delta_r(s_eta, s_phi, cone2_eta, cone2_phi)
        else:
            s_pt = s_eta = s_phi = s_w = np.empty(0)

        if not pp_mixed_all_particles_df.empty:
            m_pt = pp_mixed_all_particles_df["pt"].values
            m_eta = pp_mixed_all_particles_df["eta"].values
            m_phi = pp_mixed_all_particles_df["phi"].values
            m_w = pp_mixed_all_particles_df["weight"].values
            m_cos = np.cos(m_phi)
            m_sin = np.sin(m_phi)
            m_dr_c1 = delta_r(m_eta, m_phi, jet_eta, jet_phi)
            m_dr_c2 = delta_r(m_eta, m_phi, cone2_eta, cone2_phi)
        else:
            m_pt = m_eta = m_phi = m_w = np.empty(0)

        for p_cut in p_ch_T_cuts:
            pbpb_signal_all_f = pbpb_spec_all_df[pbpb_spec_all_df["pt"] >= p_cut] if not pbpb_spec_all_df.empty else pd.DataFrame()
            pp_mixed_all_f = pp_mixed_all_particles_df[pp_mixed_all_particles_df["pt"] >= p_cut] if not pp_mixed_all_particles_df.empty else pd.DataFrame()

            for pt_min_bin, pt_max_bin in active_pt_bins:
                key = (pt_min_bin, pt_max_bin, p_cut)
                hists_for_bin = deta_dphi_hists.get(key)

                stats = pt_tracking_stats[key]
                if p_cut == p_ch_T_cuts[0]:
                    stats['n_events'] += 1
                    stats['jet_pt_sum'] += jet_pt
                    stats['pdep_x_sum'] += pdep_x
                    stats['pdep_y_sum'] += pdep_y
                    stats['abs_pdep_x_sum'] += abs(pdep_x)
                    stats['abs_pdep_y_sum'] += abs(pdep_y)

                px_sig_c1_evt = 0.0
                py_sig_c1_evt = 0.0
                px_mix_c1_evt = 0.0
                py_mix_c1_evt = 0.0
                px_sig_c2_evt = np.zeros(n_r)
                py_sig_c2_evt = np.zeros(n_r)
                px_mix_c2_evt = np.zeros(n_r)
                py_mix_c2_evt = np.zeros(n_r)

                if len(s_pt) > 0:
                    sm = s_pt >= p_cut
                    if np.any(sm):
                        fs_pt = s_pt[sm]; fs_w = s_w[sm]
                        fs_cos = s_cos[sm]; fs_sin = s_sin[sm]
                        fs_px_w = fs_pt * fs_cos * fs_w
                        fs_py_w = fs_pt * fs_sin * fs_w
                        fs_pt_w = fs_pt * fs_w
                        fs_dr_c1 = s_dr_c1[sm]
                        fs_dr_c2 = s_dr_c2[sm]

                        mc1 = fs_dr_c1 < MAX_DR
                        px_sig_c1_evt = np.sum(fs_px_w[mc1])
                        py_sig_c1_evt = np.sum(fs_py_w[mc1])
                        stats['px_sig_c1_sum'] += px_sig_c1_evt
                        stats['py_sig_c1_sum'] += py_sig_c1_evt
                        stats['pt_sig_c1_sum'] += np.sum(fs_pt_w[mc1])
                        stats['n_sig_c1_sum'] += np.sum(fs_w[mc1])

                        res = cumsum_by_radius(fs_dr_c2, [fs_px_w, fs_py_w, fs_pt_w, fs_w], cone2_radii)
                        px_sig_c2_evt = res[0].copy()
                        py_sig_c2_evt = res[1].copy()
                        stats['px_sig_c2_sum'] += res[0]
                        stats['py_sig_c2_sum'] += res[1]
                        stats['pt_sig_c2_sum'] += res[2]
                        stats['n_sig_c2_sum'] += res[3]

                if len(m_pt) > 0:
                    mm = m_pt >= p_cut
                    if np.any(mm):
                        fm_pt = m_pt[mm]; fm_w = m_w[mm]
                        fm_cos = m_cos[mm]; fm_sin = m_sin[mm]
                        fm_px_w = fm_pt * fm_cos * fm_w
                        fm_py_w = fm_pt * fm_sin * fm_w
                        fm_pt_w = fm_pt * fm_w
                        fm_dr_c1 = m_dr_c1[mm]
                        fm_dr_c2 = m_dr_c2[mm]

                        mc1 = fm_dr_c1 < MAX_DR
                        px_mix_c1_evt = np.sum(fm_px_w[mc1])
                        py_mix_c1_evt = np.sum(fm_py_w[mc1])
                        stats['px_mix_c1_sum'] += px_mix_c1_evt
                        stats['py_mix_c1_sum'] += py_mix_c1_evt
                        stats['pt_mix_c1_sum'] += np.sum(fm_pt_w[mc1])
                        stats['n_mix_c1_sum'] += np.sum(fm_w[mc1])

                        res = cumsum_by_radius(fm_dr_c2, [fm_px_w, fm_py_w, fm_pt_w, fm_w], cone2_radii)
                        px_mix_c2_evt = res[0].copy()
                        py_mix_c2_evt = res[1].copy()
                        stats['px_mix_c2_sum'] += res[0]
                        stats['py_mix_c2_sum'] += res[1]
                        stats['pt_mix_c2_sum'] += res[2]
                        stats['n_mix_c2_sum'] += res[3]

                dpx_near = px_sig_c1_evt - px_mix_c1_evt
                dpy_near = py_sig_c1_evt - py_mix_c1_evt
                dpx_away = px_sig_c2_evt - px_mix_c2_evt
                dpy_away = py_sig_c2_evt - py_mix_c2_evt
                rx = gamma_px_rot + jet_px_rot + dpx_near + dpx_away
                ry = gamma_py_rot + jet_py_rot + dpy_near + dpy_away

                # R_away of this event: the radius that best balances the vector sum
                rmag_evt = np.sqrt(rx**2 + ry**2)
                idx_min = np.argmin(rmag_evt)
                # Component of the vector sum along the photon axis, at that radius
                rpar_val = np.abs(rx[idx_min] * ugamma_x + ry[idx_min] * ugamma_y)

                if rpar_val < max_residual_along_gamma:
                    stats['min_rmag_radii'].append(cone2_radii[idx_min])

                    phase1_passed_events.add(evt_idx)

                    if not pbpb_signal_all_f.empty:
                        hists_for_bin["signal"].FillN(len(pbpb_signal_all_f), pbpb_signal_all_f["eta"].to_numpy() - jet_eta, map_ang_mpitopi(pbpb_signal_all_f["phi"].to_numpy() - jet_phi), pbpb_signal_all_f["weight"].to_numpy())
                    if not pp_mixed_all_f.empty:
                        hists_for_bin["mixed"].FillN(len(pp_mixed_all_f), pp_mixed_all_f["eta"].to_numpy() - jet_eta, map_ang_mpitopi(pp_mixed_all_f["phi"].to_numpy() - jet_phi), pp_mixed_all_f["weight"].to_numpy())

                    stats['abs_dpx_near_sum'] += abs(dpx_near)
                    stats['abs_dpy_near_sum'] += abs(dpy_near)
                    stats['abs_dpx_far_sum'] += np.abs(dpx_away)
                    stats['abs_dpy_far_sum'] += np.abs(dpy_away)
                else:
                    print(f"  Event {evt_idx}: |r| along gamma = {rpar_val:.2f} GeV >= {max_residual_along_gamma} GeV, skipping event")

    print("\n--- Processing Phase 1 Data ---")
    
    print(f"Phase 1 passed events: {len(phase1_passed_events)}")
    outfile = ROOT.TFile(outfilename, "RECREATE")

    optimal_radii = {}

    print("\n--- Method of r determination: Per-event min |r| — Optimal Radius Determination ---")
    print("    Per event: compute |r|(R) = sqrt(rx^2 + ry^2) at each R_away")
    print("    Only events with |r| along the photon axis < 10 GeV/c at that radius are included")
    print("    Find R_away that minimizes |r| for each event")
    print("    Optimal radius = mean of per-event optimal radii")
    for (pt_min, pt_max, p_cut), stats in pt_tracking_stats.items():
        n_events = stats['n_events']
        if n_events == 0: continue

        avg_jet_pt = stats['jet_pt_sum'] / n_events
        avg_pdep_x = stats['pdep_x_sum'] / n_events
        avg_pdep_y = stats['pdep_y_sum'] / n_events
        avg_pdep_mag = np.sqrt(avg_pdep_x**2 + avg_pdep_y**2)

        px_sig_avg_c1 = stats['px_sig_c1_sum'] / n_events
        py_sig_avg_c1 = stats['py_sig_c1_sum'] / n_events
        px_mix_avg_c1 = stats['px_mix_c1_sum'] / n_events
        py_mix_avg_c1 = stats['py_mix_c1_sum'] / n_events
        pt_sig_avg_c1 = stats['pt_sig_c1_sum'] / n_events
        pt_mix_avg_c1 = stats['pt_mix_c1_sum'] / n_events

        px_diff_c1 = px_sig_avg_c1 - px_mix_avg_c1
        py_diff_c1 = py_sig_avg_c1 - py_mix_avg_c1
        pt_diff_c1 = pt_sig_avg_c1 - pt_mix_avg_c1

        px_sig_avg_c2 = stats['px_sig_c2_sum'] / n_events
        py_sig_avg_c2 = stats['py_sig_c2_sum'] / n_events
        px_mix_avg_c2 = stats['px_mix_c2_sum'] / n_events
        py_mix_avg_c2 = stats['py_mix_c2_sum'] / n_events
        pt_sig_avg_c2 = stats['pt_sig_c2_sum'] / n_events
        pt_mix_avg_c2 = stats['pt_mix_c2_sum'] / n_events
        n_sig_avg_c2  = stats['n_sig_c2_sum']  / n_events
        n_mix_avg_c2  = stats['n_mix_c2_sum']  / n_events

        px_diff_c2 = px_sig_avg_c2 - px_mix_avg_c2
        py_diff_c2 = py_sig_avg_c2 - py_mix_avg_c2
        pt_diff_c2 = pt_sig_avg_c2 - pt_mix_avg_c2

        min_rmag_radii = stats['min_rmag_radii']
        if len(min_rmag_radii) > 0:
            best_radius = np.mean(min_rmag_radii)
        else:
            best_radius = 0.0
        optimal_radii[(pt_min, pt_max, p_cut)] = best_radius

        print(f"\n>>> Analysis for Jet pT: {pt_min}-{pt_max} GeV, "
              f"Charged pT > {p_cut} GeV (N_events = {n_events})")
        print(f"    Average jet pT: {avg_jet_pt:.4f} GeV")
        print(f"    Average p_dep (vector): px={avg_pdep_x:.4f}  "
              f"py={avg_pdep_y:.4f}  |p_dep|={avg_pdep_mag:.4f} GeV")
        print(f"    Sum |pdep_x| = {stats['abs_pdep_x_sum']:.4f}  "
              f"Sum |pdep_y| = {stats['abs_pdep_y_sum']:.4f}")
        print(f"    Near-side (R<{MAX_DR}):")
        print(f"      Vector avg: Δpx={px_diff_c1:.4f}  Δpy={py_diff_c1:.4f}  "
              f"ΔpT={pt_diff_c1:.4f}")
        print(f"      Sum |Δpx_near| = {stats['abs_dpx_near_sum']:.4f}  "
              f"Sum |Δpy_near| = {stats['abs_dpy_near_sum']:.4f}")

        print(f"    Method 2 — Per-event min |r| radius:")
        if len(min_rmag_radii) > 0:
            print(f"      N events selected: {len(min_rmag_radii)}")
            print(f"      Mean:   {np.mean(min_rmag_radii):.4f}")
            print(f"      Std:    {np.std(min_rmag_radii):.4f}")
            print(f"      Median: {np.median(min_rmag_radii):.4f}")
        else:
            print(f"      No events available for radius determination")
        print(f"    >>> OPTIMAL AWAY-SIDE RADIUS = {best_radius:.4f}")

    print("\nComputing augmentation factor rho (Eqs. 9 and 10) using away-side yields...")
    ratio_hist_dir = outfile.mkdir("ratio_histograms")

    compressed_ratio_histograms = {}

    for i_bin, (pt_min, pt_max) in enumerate(gamma_pt_bins):
        key_for_nevents = (pt_min, pt_max, p_ch_T_cuts[0])
        n_events = pt_tracking_stats.get(key_for_nevents, {}).get('n_events', 0)
        if n_events == 0: continue

        for p_cut in p_ch_T_cuts:
            key = (pt_min, pt_max, p_cut)
            R_away = optimal_radii.get(key)
            if R_away is None or R_away < 1e-6:
                continue

            print(f"  Computing rho for pT {pt_min}-{pt_max}, p_ch>{p_cut} with R_away={R_away:.2f}")

            hists_for_bin = deta_dphi_hists.get(key)
            h_S = hists_for_bin["signal"]
            h_MU = hists_for_bin["mixed"]

            nx = h_S.GetNbinsX()
            ny = h_S.GetNbinsY()
            x_axis = h_S.GetXaxis()
            y_axis = h_S.GetYaxis()

            S_np = np.array([[h_S.GetBinContent(ix, iy)
                             for iy in range(1, ny + 1)]
                             for ix in range(1, nx + 1)], dtype=np.float64)

            MU_np = np.array([[h_MU.GetBinContent(ix, iy)
                              for iy in range(1, ny + 1)]
                              for ix in range(1, nx + 1)], dtype=np.float64)

            deta_centers = np.array([x_axis.GetBinCenter(ix) for ix in range(1, nx + 1)])
            dphi_centers = np.array([y_axis.GetBinCenter(iy) for iy in range(1, ny + 1)])

            scale = Rj / R_away

            # Eq. (10): A = 1 + sum over away-side bins of (1 - Y_S / Y_MU).
            # Each away-side bin is shifted by pi, rescaled by Rj/R_away and shared among the
            # near-side bins that it overlaps, in proportion to the overlapping area.
            rho_np = np.ones((nx, ny), dtype=np.float64)

            S_err2_np = np.array([[h_S.GetBinError(ix, iy)**2
                                for iy in range(1, ny + 1)]
                                for ix in range(1, nx + 1)], dtype=np.float64)

            MU_err2_np = np.array([[h_MU.GetBinError(ix, iy)**2
                                    for iy in range(1, ny + 1)]
                                    for ix in range(1, nx + 1)], dtype=np.float64)

            deficit_sum = np.zeros((nx, ny), dtype=np.float64)
            deficit_err2_sum = np.zeros((nx, ny), dtype=np.float64)

            x_edges = np.linspace(x_axis.GetXmin(), x_axis.GetXmax(), nx + 1)
            y_edges = np.linspace(y_axis.GetXmin(), y_axis.GetXmax(), ny + 1)
            half_dx = 0.5 * scale * (x_edges[1] - x_edges[0])
            half_dy = 0.5 * scale * (y_edges[1] - y_edges[0])

            for ix_a in range(nx):
                for iy_a in range(ny):
                    deta_a = deta_centers[ix_a]
                    dphi_a = dphi_centers[iy_a]

                    dphi_offset = map_ang_mpitopi(dphi_a - np.pi)
                    deta_near = deta_a * scale
                    dphi_near = dphi_offset * scale

                    if np.sqrt(deta_near**2 + dphi_near**2) > Rj:
                        continue

                    S_val, MU_val = S_np[ix_a, iy_a], MU_np[ix_a, iy_a]
                    if MU_val <= 0:
                        continue
                    deficit = 1.0 - S_val / MU_val
                    deficit_err2 = (S_err2_np[ix_a, iy_a] / MU_val**2
                                    + S_val**2 * MU_err2_np[ix_a, iy_a] / MU_val**4)

                    # Fraction of the rescaled away-side bin inside each near-side bin
                    frac_x = np.clip(np.minimum(x_edges[1:], deta_near + half_dx)
                                     - np.maximum(x_edges[:-1], deta_near - half_dx), 0.0, None) / (2.0 * half_dx)
                    frac_y = np.clip(np.minimum(y_edges[1:], dphi_near + half_dy)
                                     - np.maximum(y_edges[:-1], dphi_near - half_dy), 0.0, None) / (2.0 * half_dy)
                    overlap = np.outer(frac_x, frac_y)
                    deficit_sum += overlap * deficit
                    deficit_err2_sum += overlap**2 * deficit_err2

            rho_err_np = np.zeros((nx, ny), dtype=np.float64)

            for ix_c1 in range(nx):
                for iy_c1 in range(ny):
                    deta_c1 = deta_centers[ix_c1]
                    dphi_c1 = dphi_centers[iy_c1]

                    if np.sqrt(deta_c1**2 + dphi_c1**2) > Rj:
                        rho_np[ix_c1, iy_c1] = 1.0
                        rho_err_np[ix_c1, iy_c1] = 0.0
                        continue

                    rho_np[ix_c1, iy_c1] = 1.0 + deficit_sum[ix_c1, iy_c1]
                    rho_err_np[ix_c1, iy_c1] = np.sqrt(deficit_err2_sum[ix_c1, iy_c1])

            h_rho = ROOT.TH2D(
                f"h_rho_jetpt{pt_min}to{pt_max}_pch{p_cut}",
                f"Augmentation factor A(h) (Eqs. 9, 10);#Delta#eta;#Delta#phi",
                nx, x_axis.GetXmin(), x_axis.GetXmax(),
                ny, y_axis.GetXmin(), y_axis.GetXmax()
            )
            h_rho.Sumw2()
            for ix in range(nx):
                for iy in range(ny):
                    h_rho.SetBinContent(ix + 1, iy + 1, rho_np[ix, iy])
                    h_rho.SetBinError(ix + 1, iy + 1, rho_err_np[ix, iy])

            ratio_hist_dir.cd()
            h_rho.Write()
            h_S.Write()
            h_MU.Write()
            outfile.cd()
            
            compressed_ratio_histograms[key] = {
                "array": rho_np,
                "nx": nx, "ny": ny,
                "xmin": x_axis.GetXmin(), "xmax": x_axis.GetXmax(),
                "ymin": y_axis.GetXmin(), "ymax": y_axis.GetXmax()
            }

            print(f"    Saved rho histogram for pT {pt_min}-{pt_max}, p_ch>{p_cut}")

    print("\n--- Starting Phase 2: EEC Calculation ---")
    outfile.cd()
    processed_pb_events, processed_pp_events = 0, 0
    available_pp_events_for_loop2 = list(available_pp_events)

    for evt_idx in range(start_file, end_file):
        try:
            print(f"\n--- Phase 2: Processing event {evt_idx} ---")

            if evt_idx not in phase1_passed_events:
                print(f"  Skipping event {evt_idx}: did not pass Phase 1 selection")
                continue

            if processed_pb_events > 0 and processed_pb_events % 10 == 0:
                gc.collect()
                print(f"  [Memory cleanup performed after {processed_pb_events} events]")

            pbpb_path = os.path.join(pbpb_datapath, f"event{evt_idx}")
            colbt_mixed_path = os.path.join(MB_DATAPATH, f"event{evt_idx}")

            if not os.path.isdir(pbpb_path):
                print(f"  Warning: PbPb path not found: {pbpb_path}")
                continue

            if not os.path.isdir(colbt_mixed_path):
                print(f"  Warning: Mixed event directory not found: {colbt_mixed_path}")
                continue

            hadjet_file = os.path.join(pbpb_path, "hadjet.dat")
            gamma_file = os.path.join(pbpb_path, "gamma.dat")

            if not os.path.exists(hadjet_file) or not os.path.exists(gamma_file):
                print(f"  Warning: Missing hadjet.dat or gamma.dat for event {evt_idx}")
                continue

            try:
                hadjet_df = pd.read_csv(hadjet_file, sep=r'\s+', names=["jet_no","px","py","pz","E","eta"], engine='python')
                gamma_df = pd.read_csv(gamma_file, sep=r'\s+', names=["px","py","pz","E"], engine='python')

                if hadjet_df.empty or gamma_df.empty:
                    print(f"  Warning: Empty hadjet or gamma data for event {evt_idx}")
                    continue

                if len(hadjet_df) == 0 or len(gamma_df) == 0:
                    print(f"  Warning: No data in hadjet or gamma for event {evt_idx}")
                    continue

            except Exception as e:
                print(f"  Error reading PbPb files for event {evt_idx}: {e}")
                continue

            try:
                all_spec_for_ep = load_spec_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, pt_min=0.0, pt_max=np.inf, event_plane=None)
                all_newcon_for_ep = load_newconrecom_particles(pbpb_path, jet_eta=None, jet_phi=None, cone_radius=None, event_plane=None)
                all_particles_for_ep = pd.concat([all_spec_for_ep, all_newcon_for_ep], ignore_index=True)
                event_plane = calc_event_plane(all_particles_for_ep)
            except Exception as e:
                print(f"  Warning: Error calculating event plane for event {evt_idx}: {e}")
                event_plane = 0.0

            try:
                jet_row = hadjet_df.iloc[0]
                jet_pt = np.sqrt(jet_row["px"]**2 + jet_row["py"]**2)
                jet_eta = jet_row["eta"]
                jet_phi_raw = map_ang_mpitopi(np.arctan2(jet_row["py"], jet_row["px"]))
                jet_phi = map_ang_mpitopi(jet_phi_raw - event_plane)

                if not np.isfinite(jet_pt) or not np.isfinite(jet_eta) or not np.isfinite(jet_phi):
                    print(f"  Warning: Invalid jet values for event {evt_idx}")
                    continue

                if jet_pt <= 0:
                    print(f"  Warning: Invalid jet pT ({jet_pt}) for event {evt_idx}")
                    continue

            except Exception as e:
                print(f"  Error processing jet data for event {evt_idx}: {e}")
                continue

            try:
                pb_gamma_pt = np.sqrt(gamma_df["px"].iloc[0]**2 + gamma_df["py"].iloc[0]**2)
                if not np.isfinite(pb_gamma_pt) or pb_gamma_pt <= 0:
                    print(f"  Warning: Invalid gamma pT for event {evt_idx}")
                    continue
            except Exception as e:
                print(f"  Error processing gamma data for event {evt_idx}: {e}")
                continue

            active_pt_bins = [(pt_min, pt_max) for pt_min, pt_max in gamma_pt_bins
                             if pt_min <= pb_gamma_pt < pt_max]
            if not active_pt_bins:
                print(f"  Warning: No active pT bins for gamma pT {pb_gamma_pt}")
                continue

            match_idx, matched_pp_idx, matched_pp_gamma_pt = find_matching_pp_event(
                pb_gamma_pt, available_pp_events_for_loop2)
            if match_idx == -1:
                print(f"  Warning: No matching PP event found for PbPb event {evt_idx}")
                continue

            available_pp_events_for_loop2.pop(match_idx)

            pp_path = os.path.join(pp_datapath, f"event{matched_pp_idx}")
            try:
                pp_hadjet_file = os.path.join(pp_path, "hadjet.dat")
                if not os.path.exists(pp_hadjet_file):
                    print(f"  Warning: PP hadjet.dat not found for event {matched_pp_idx}")
                    continue

                pp_hadjet_df = pd.read_csv(pp_hadjet_file, sep=r'\s+',
                                         names=["jno","px","py","pz","E","eta"], engine='python')
                if pp_hadjet_df.empty:
                    print(f"  Warning: Empty PP hadjet data for event {matched_pp_idx}")
                    continue

                pp_jet_row = pp_hadjet_df.iloc[0]
                pp_jet_pt = np.sqrt(pp_jet_row["px"]**2 + pp_jet_row["py"]**2)
                pp_jet_eta = pp_jet_row["eta"]
                pp_jet_phi = map_ang_mpitopi(np.arctan2(pp_jet_row["py"], pp_jet_row["px"]))

                if not np.isfinite(pp_jet_pt) or not np.isfinite(pp_jet_eta) or not np.isfinite(pp_jet_phi):
                    print(f"  Warning: Invalid PP jet values for event {matched_pp_idx}")
                    continue

            except Exception as e:
                print(f"  Error processing PP event {matched_pp_idx}: {e}")
                continue

            try:

                pbpb_newcon_df = load_newconrecom_particles(pbpb_path, jet_eta, jet_phi,
                                                           cone_radius=MAX_DR, event_plane=event_plane)
                pp_hadron_df = load_hadron_particles(pp_path, pp_jet_eta, pp_jet_phi)

                pbpb_spec_df = load_spec_particles(pbpb_path, jet_eta, jet_phi, cone_radius=MAX_DR,
                                                  pt_min=0.0, pt_max=np.inf, event_plane=event_plane)

                dfs_to_concat = []
                if not pbpb_newcon_df.empty:
                    dfs_to_concat.append(pbpb_newcon_df)
                if not pbpb_spec_df.empty:
                    dfs_to_concat.append(pbpb_spec_df)

                pbpb_signal_df = pd.concat(dfs_to_concat, ignore_index=True) if dfs_to_concat else pd.DataFrame()

                hydro_m1_df = load_colbt_mixed_particles(evt_idx, "m1", jet_eta, jet_phi,
                                                        cone_radius=MAX_DR, event_plane=event_plane)
                hydro_m2_df = load_colbt_mixed_particles(evt_idx, "m2", jet_eta, jet_phi,
                                                        cone_radius=MAX_DR, event_plane=event_plane)

                rotated_hadron_df = rotate_particles_to_match_axes(pp_hadron_df, pp_jet_eta,
                                                                  pp_jet_phi, jet_eta, jet_phi)
                pp_mixed_df = load_colbt_mixed_particles(evt_idx, "mixed", jet_eta, jet_phi,
                                                        cone_radius=MAX_DR, event_plane=event_plane)

                dfs_to_concat_pp = []
                if not rotated_hadron_df.empty:
                    dfs_to_concat_pp.append(rotated_hadron_df)
                if not pp_mixed_df.empty:
                    dfs_to_concat_pp.append(pp_mixed_df)

                pp_signal_df = pd.concat(dfs_to_concat_pp, ignore_index=True) if dfs_to_concat_pp else pd.DataFrame()

                pp_m1_df = hydro_m1_df.copy() if not hydro_m1_df.empty else pd.DataFrame()
                pp_m2_df = hydro_m2_df.copy() if not hydro_m2_df.empty else pd.DataFrame()

            except Exception as e:
                print(f"  Error loading particle data for event {evt_idx}: {e}")
                traceback.print_exc()
                continue

            try:
                for p_cut in p_ch_T_cuts:

                    pbpb_signal_f = pbpb_signal_df[pbpb_signal_df["pt"] >= p_cut] if not pbpb_signal_df.empty else pd.DataFrame()
                    pbpb_hydro_m1_f = hydro_m1_df[hydro_m1_df["pt"] >= p_cut] if not hydro_m1_df.empty else pd.DataFrame()
                    pbpb_hydro_m2_f = hydro_m2_df[hydro_m2_df["pt"] >= p_cut] if not hydro_m2_df.empty else pd.DataFrame()
                    pbpb_newcon_f = pbpb_newcon_df[pbpb_newcon_df["pt"] >= p_cut] if not pbpb_newcon_df.empty else pd.DataFrame()
                    pbpb_spec_f = pbpb_spec_df[pbpb_spec_df["pt"] >= p_cut] if not pbpb_spec_df.empty else pd.DataFrame()

                    pp_signal_f = pp_signal_df[pp_signal_df["pt"] >= p_cut] if not pp_signal_df.empty else pd.DataFrame()
                    pp_hadron_cone_f = rotated_hadron_df[rotated_hadron_df["pt"] >= p_cut] if not rotated_hadron_df.empty else pd.DataFrame()
                    pp_m1_f = pp_m1_df[pp_m1_df["pt"] >= p_cut] if not pp_m1_df.empty else pd.DataFrame()
                    pp_m2_f = pp_m2_df[pp_m2_df["pt"] >= p_cut] if not pp_m2_df.empty else pd.DataFrame()

                    ratio_hist_info = None
                    for pt_min_b, pt_max_b in active_pt_bins:
                        hist_key = (pt_min_b, pt_max_b, p_cut)
                        ratio_hist_info = compressed_ratio_histograms.get(hist_key)
                        if ratio_hist_info is not None:
                            break

                    try:
                        _fill_eec_self_pairs(pbpb_signal_f, jet_pt, jet_eta, jet_phi, hists["pbpb_signal"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_cross_pairs(pbpb_signal_f, pbpb_hydro_m1_f, jet_pt, jet_eta, jet_phi, hists["pbpb_sm1"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_self_pairs(pbpb_hydro_m1_f, jet_pt, jet_eta, jet_phi, hists["pbpb_m1m1"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_cross_pairs(pbpb_hydro_m1_f, pbpb_hydro_m2_f, jet_pt, jet_eta, jet_phi, hists["pbpb_m1m2"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_cross_pairs(pbpb_spec_f, pbpb_hydro_m1_f, jet_pt, jet_eta, jet_phi, hists["pbpb_spec_m1"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_self_pairs(pbpb_newcon_f, jet_pt, jet_eta, jet_phi, hists["pbpb_newcon_cone"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)

                        _fill_eec_self_pairs(pp_signal_f, pp_jet_pt, jet_eta, jet_phi, hists["pp_signal"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_cross_pairs(pp_signal_f, pp_m1_f, pp_jet_pt, jet_eta, jet_phi, hists["pp_sm1"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_self_pairs(pp_m1_f, pp_jet_pt, jet_eta, jet_phi, hists["pp_m1m1"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_cross_pairs(pp_m1_f, pp_m2_f, pp_jet_pt, jet_eta, jet_phi, hists["pp_m1m2"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                        _fill_eec_self_pairs(pp_hadron_cone_f, pp_jet_pt, jet_eta, jet_phi, hists["pp_hadron_cone"], active_pt_bins, p_cut, n_exponents, delta_r_max, ratio_hist_info)
                    except Exception as e:
                        print(f"  Error filling EEC histograms for event {evt_idx}, p_cut {p_cut}: {e}")
                        traceback.print_exc()
                        continue

                for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
                    if pt_min <= pb_gamma_pt < pt_max:
                        pbpb_jet_counts.Fill(i)
                        pp_jet_counts.Fill(i)

                processed_pb_events += 1
                processed_pp_events += 1
                print(f"Progress: {processed_pb_events}/{end_file-start_file} event pairs processed.")
                if processed_pb_events % 50 == 0:
                    checkpoint_file = f"{outfilename}.checkpoint"
                    save_checkpoint(hists, (pbpb_jet_counts, pp_jet_counts), checkpoint_file, evt_idx)
            except Exception as e:
                print(f"  Error in EEC calculation for event {evt_idx}: {e}")
                traceback.print_exc()
                continue

        except Exception as e:
            print(f"  CRITICAL ERROR processing event {evt_idx}: {e}")
            traceback.print_exc()
            continue
    print(f"\nCompleted processing. Processed {processed_pb_events} PbPb and {processed_pp_events} PP events.")

    print("Saving EEC histograms...")
    for prefix in hists:
        path_parts = prefix.split('_'); top_dir_name_internal = path_parts[0]
        output_top_dir_name = {'pbpb': 'PbPb', 'pp': 'PP'}.get(top_dir_name_internal, top_dir_name_internal)
        top_dir = outfile.Get(output_top_dir_name) or outfile.mkdir(output_top_dir_name)
        final_dir = top_dir
        if len(path_parts) > 1:
            sub_dir_name = "_".join(path_parts[1:]); sub_dir = top_dir.Get(sub_dir_name) or top_dir.mkdir(sub_dir_name); final_dir = sub_dir
        final_dir.cd()
        for hist in hists[prefix].values(): hist.Write()
    outfile.cd()

    counts_dir = outfile.mkdir("JetCounts"); counts_dir.cd()
    pbpb_jet_counts.Write(); pp_jet_counts.Write()

    outfile.Close()
    print(f"Histograms successfully written to {outfilename}")

if __name__ == '__main__':
    pbpb_datapath  = "/home/CoLBT"
    pp_datapath    = "/home/PP"
    hydro_datapath = "/home/Hydrobackground"
    outfilename    = "/home/EEC_paper_macros/final_paper_macros/EEC_embed_augmented_expt_Regionalt_etac.root"
    energy_energy_correlator_pbpbpp(
        pbpb_datapath, pp_datapath, hydro_datapath, outfilename,
        start_file=0, end_file=7999, pp_start=0, pp_end=7999
    )
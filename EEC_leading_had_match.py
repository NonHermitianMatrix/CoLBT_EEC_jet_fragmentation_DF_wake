import numpy as np
import pandas as pd
import ROOT
from ROOT import TFile, TH1D, TLorentzVector, gROOT
import math
import os
import random
from functools import lru_cache
from scipy.interpolate import CubicSpline
from spec_new import *
from const import *

gROOT.SetBatch(True)

MAX_DR = 0.5
PT_MIN = 0.0
PT_MAX = 500.0
RANDOM_SEED = 22

def map_ang_mpitopi(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi

def delta_r(eta1, phi1, eta2, phi2):
    dphi = map_ang_mpitopi(phi1 - phi2)
    deta = eta1 - eta2
    return np.sqrt(deta**2 + dphi**2)

# ----------------------------------------------------------------------
# Event and particle selection of the paper (Sec. II A and Fig. 1 caption)
# ----------------------------------------------------------------------
MIN_GAMMA_PT = 100.0                    # pT,gamma > 100 GeV/c
MAX_GAMMA_ETA = 1.44                    # |eta_gamma| < 1.44
MIN_JET_PT = 50.0                       # pT,jet > 50 GeV/c
MAX_JET_ETA = 1.6                       # |eta_jet| < 1.6
MIN_DPHI_GAMMA_JET = 2.0 * np.pi / 3.0  # |phi_jet - phi_gamma| > 2pi/3
MIN_HADRON_PT = 0.02                    # charged hadron pT > 20 MeV/c
MAX_XJG = 1.2                           # Fig. 4: pT,jet/pT,gamma <= 1.2 in Pb+Pb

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
        hadron_df["phi"] = map_ang_mpitopi(np.arctan2(hadron_df["py"], hadron_df["px"]))
        p_minus_pz = hadron_df["p"] - hadron_df["pz"]
        valid_eta = p_minus_pz > 1e-9
        hadron_df["eta"] = np.nan
        hadron_df.loc[valid_eta, "eta"] = 0.5 * np.log((hadron_df.loc[valid_eta, "p"] + hadron_df.loc[valid_eta, "pz"]) / p_minus_pz[valid_eta])
        hadron_df.dropna(subset=['eta'], inplace=True)
        charged_pids = [211, 321, 2212, 3222, 3112, 3312, 3334, 11, 13]
        charged_particles_df = hadron_df[np.abs(hadron_df["pid"]).isin(charged_pids) & (hadron_df["pt"] > MIN_HADRON_PT)].copy()
        if jet_eta is not None and jet_phi is not None:
            dr_to_jet = delta_r(charged_particles_df["eta"], charged_particles_df["phi"], jet_eta, jet_phi)
            charged_particles_df = charged_particles_df[dr_to_jet < MAX_DR]
        charged_particles_df["source"] = "signal_hadron"
        charged_particles_df["weight"] = 1.0
        charged_particles_df.rename(columns={'E': 'energy'}, inplace=True)
        final_cols = ["pt", "eta", "phi", "pid", "source", "weight", "energy"]
        return charged_particles_df[[col for col in final_cols if col in charged_particles_df.columns]]
    except Exception as e:
        print(f"Error processing hadron.dat: {e}")
        return pd.DataFrame()

def load_spec_particles(filepath, jet_eta=None, jet_phi=None, cone_radius=MAX_DR, pt_min=PT_MIN, pt_max=PT_MAX, rotate_by=None):
    """Load spec particles from dNdEtaPtdPtdPhi_Charged.dat with weights and pt filter, then apply cone cut if requested."""
    try:
        event_charged_dat = os.path.join(filepath, "dNdEtaPtdPtdPhi_Charged.dat")
        if not os.path.exists(event_charged_dat):
            print(f"dNdEtaPtdPtdPhi_Charged.dat not found in {filepath}")
            return pd.DataFrame()

        spec_data = read_spec_file(event_charged_dat)
        if rotate_by:
            spec_data = rotate_spec_in_phi(spec_data, rotate_by)

        eta_width = np.empty_like(Y)
        eta_width[1:-1] = (Y[2:] - Y[:-2]) / 2.0
        eta_width[0] = (Y[1] - Y[0]) / 2.0
        eta_width[-1] = (Y[-1] - Y[-2]) / 2.0
        pt_width = gala15w * INVP
        phi_width = np.pi * np.concatenate((gaulew48, gaulew48[::-1]))

        eta_grid, pt_grid, phi_grid = np.meshgrid(Y, PT, PHI, indexing='ij')
        eta_width_grid, pt_width_grid, phi_width_grid = np.meshgrid(eta_width, pt_width, phi_width, indexing='ij')

        particle_counts = spec_data * eta_width_grid * pt_width_grid * phi_width_grid * pt_grid

        eta_flat = eta_grid.flatten()
        pt_flat = pt_grid.flatten()
        phi_flat = map_ang_mpitopi(phi_grid.flatten())
        particle_counts_flat = particle_counts.flatten()
        eta_width_flat = eta_width_grid.flatten()
        phi_width_flat = phi_width_grid.flatten()

        mask = (particle_counts_flat > 0) & (pt_flat > MIN_HADRON_PT) & (pt_flat >= pt_min) & (pt_flat <= pt_max)
        if not np.any(mask):
            print("No spec particles found in pt range.")
            return pd.DataFrame()

        particles_df = pd.DataFrame({
            "pt": pt_flat[mask],
            "eta": eta_flat[mask],
            "phi": phi_flat[mask],
            "weight": particle_counts_flat[mask],
            "eta_width": eta_width_flat[mask],
            "phi_width": phi_width_flat[mask],
            "source": "spec"
        })

        if jet_eta is not None and jet_phi is not None and cone_radius is not None:
            dr_to_jet = delta_r(particles_df["eta"], particles_df["phi"], jet_eta, jet_phi)
            particles_df = particles_df[dr_to_jet < cone_radius]

        return particles_df

    except Exception as e:
        print(f"Error processing spec data: {e}")
        return pd.DataFrame()

def load_newconrecom_particles(filepath, jet_eta, jet_phi, cone_radius=MAX_DR):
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
        if cone_radius is not None:
            dr_to_jet = delta_r(charged_particles_df["eta"], charged_particles_df["phi"], jet_eta, jet_phi)
            final_df = charged_particles_df[dr_to_jet < cone_radius].copy()
        else:
            final_df = charged_particles_df.copy()
        final_df["source"] = "newcon"
        final_df["weight"] = 1.0
        final_cols = ["pt", "eta", "phi", "source", "weight"]
        return final_df[final_cols]
    except Exception as e:
        print(f"Error processing NewConRecom.dat: {e}")
        return pd.DataFrame()

def calc_event_plane(particles_df):
    """Second-order event plane from charged particles."""
    if particles_df.empty:
        return 0.0
    phi = particles_df["phi"].to_numpy()
    weight = particles_df["weight"].to_numpy()
    q2_x = np.sum(weight * np.cos(2 * phi))
    q2_y = np.sum(weight * np.sin(2 * phi))
    return map_ang_mpitopi(np.arctan2(q2_y, q2_x) / 2.0) if (q2_x != 0 or q2_y != 0) else 0.0

def event_plane_of(filepath):
    """Event plane from all charged particles of the event stored in filepath."""
    return calc_event_plane(pd.concat([load_spec_particles(filepath, cone_radius=None),
                                       load_newconrecom_particles(filepath, None, None, cone_radius=None)], ignore_index=True))

def load_mixed_event_particles(filepath, jet_eta, jet_phi, signal_event_plane, cone_radius=MAX_DR):
    """Charged particles of a mixed event in the jet cone, after rotating the event
    so that its event plane matches that of the signal event."""
    rotate_by = map_ang_mpitopi(signal_event_plane - event_plane_of(filepath))
    spec_df = load_spec_particles(filepath, jet_eta, jet_phi, cone_radius=cone_radius, rotate_by=rotate_by)
    newcon_df = load_newconrecom_particles(filepath, None, None, cone_radius=None)
    if not newcon_df.empty:
        newcon_df["phi"] = map_ang_mpitopi(newcon_df["phi"] + rotate_by)
        newcon_df = newcon_df[delta_r(newcon_df["eta"], newcon_df["phi"], jet_eta, jet_phi) < cone_radius]
    return pd.concat([spec_df, newcon_df], ignore_index=True)

def calculate_net_parton_pt(filepath, jet_eta, jet_phi, cone_radius=MAX_DR):
    try:
        tc_inf_path = os.path.join(filepath, "tc_inf.dat")
        if not os.path.exists(tc_inf_path):
            return None
        tc_inf_df = pd.read_csv(tc_inf_path, sep=r'\s+',
                                names=["pid", "px", "py", "pz", "E", "x", "y", "z", "t", "cat"],
                                engine='python')
        if tc_inf_df.empty:
            return None
        
        tc_inf_df["pt"] = np.sqrt(tc_inf_df["px"]**2 + tc_inf_df["py"]**2)
        tc_inf_df["p"] = np.sqrt(tc_inf_df["pt"]**2 + tc_inf_df["pz"]**2)
        tc_inf_df["phi"] = map_ang_mpitopi(np.arctan2(tc_inf_df["py"], tc_inf_df["px"]))
        
        p_minus_pz = tc_inf_df["p"] - tc_inf_df["pz"]
        valid_eta = p_minus_pz > 1e-9
        tc_inf_df["eta"] = np.nan
        tc_inf_df.loc[valid_eta, "eta"] = 0.5 * np.log((tc_inf_df.loc[valid_eta, "p"] + tc_inf_df.loc[valid_eta, "pz"]) / p_minus_pz[valid_eta])
        tc_inf_df.dropna(subset=['eta'], inplace=True)
        
        dr_to_jet = delta_r(tc_inf_df["eta"], tc_inf_df["phi"], jet_eta, jet_phi)
        partons_in_cone = tc_inf_df[dr_to_jet < cone_radius]
        
        if partons_in_cone.empty:
            return 0.0
        
        net_px = partons_in_cone["px"].sum()
        net_py = partons_in_cone["py"].sum()
        net_pt = np.sqrt(net_px**2 + net_py**2)
        return net_pt
    except Exception as e:
        print(f"Error reading tc_inf.dat: {e}")
        return None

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
    expected_cols = ["pt", "eta", "phi", "pid", "source", "weight", "energy"]
    if particles_df.empty:
        return pd.DataFrame(columns=[col for col in expected_cols if col in particles_df.columns])
    deta = new_axis_eta - old_axis_eta
    dphi = map_ang_mpitopi(new_axis_phi - old_axis_phi)
    rotated_df = particles_df.copy()
    rotated_df["eta"] += deta
    rotated_df["phi"] = map_ang_mpitopi(rotated_df["phi"] + dphi)
    return rotated_df

def find_matching_pp_event(pb_max_pt, available_pp_events):
    tolerance = 0.05 * pb_max_pt
    for i, (pp_idx, pp_max_pt_val) in enumerate(available_pp_events):
        if abs(pp_max_pt_val - pb_max_pt) < tolerance:
            return i, pp_idx, pp_max_pt_val
    return -1, -1, None

def particles_to_arrays(particles_df):
    return (
        particles_df["eta"].to_numpy(dtype=np.float64),
        particles_df["phi"].to_numpy(dtype=np.float64),
        particles_df["pt"].to_numpy(dtype=np.float64),
        particles_df.get("weight", pd.Series(np.ones(len(particles_df)), index=particles_df.index)).to_numpy(dtype=np.float64)
    )

def fill_histogram_pairs(hist, eta, phi, pt, weight, jet_pt, n_exp, dr_max):
    n = len(eta)
    if n < 2:
        return
    idx_i, idx_j = np.triu_indices(n, k=1)
    deta = eta[idx_i] - eta[idx_j]
    dphi = map_ang_mpitopi(phi[idx_i] - phi[idx_j])
    dr = np.sqrt(deta**2 + dphi**2)
    mask = dr < dr_max
    dr = dr[mask]
    pt_i = pt[idx_i][mask]
    pt_j = pt[idx_j][mask]
    w_i = weight[idx_i][mask]
    w_j = weight[idx_j][mask]
    pair_weight = ((pt_i * pt_j) / (jet_pt**2))**n_exp * w_i * w_j
    hist.FillN(len(dr), dr, pair_weight)

def fill_histogram_cross_pairs(hist, eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, jet_pt, n_exp, dr_max):
    n1 = len(eta1)
    n2 = len(eta2)
    if n1 == 0 or n2 == 0:
        return
    deta = eta1[:, None] - eta2[None, :]
    dphi = map_ang_mpitopi(phi1[:, None] - phi2[None, :])
    dr = np.sqrt(deta**2 + dphi**2)
    mask = dr < dr_max
    pt1_2d = pt1[:, None]
    pt2_2d = pt2[None, :]
    w1_2d = weight1[:, None]
    w2_2d = weight2[None, :]
    pair_weight = ((pt1_2d * pt2_2d) / (jet_pt**2))**n_exp * w1_2d * w2_2d
    dr_flat = dr[mask]
    pair_weight_flat = pair_weight[mask]
    hist.FillN(len(dr_flat), dr_flat, pair_weight_flat)

def energy_energy_correlator_pbpbpp(
    pbpb_datapath, pp_datapath, hydro_datapath, mb_datapath, outfilename,
    start_file, end_file, pp_start, pp_end
):
    print("getting PP events...")
    available_pp_events = []
    for pp_idx in range(pp_start, pp_end):
        pp_path = os.path.join(pp_datapath, f"event{pp_idx}")
        gamma_file = os.path.join(pp_path, "gamma.dat")
        hadjet_file = os.path.join(pp_path, "hadjet.dat")
        hadron_file = os.path.join(pp_path, "hadron.dat")
        if not (os.path.exists(gamma_file) and os.path.exists(hadjet_file) and os.path.exists(hadron_file)):
            continue
        try:
            gamma_df = pd.read_csv(gamma_file, sep=r'\s+', names=["px","py","pz","E"], engine='python')
            hadjet_df = pd.read_csv(hadjet_file, sep=r'\s+', names=["jno","px","py","pz","E","eta"], engine='python')
            if len(gamma_df) == 0 or len(hadjet_df) == 0:
                continue
            if not event_passes_paper_selection(gamma_df, hadjet_df):
                continue
            # Leading charged hadron inside the p+p jet cone, as for Pb+Pb
            pp_jet = hadjet_df.iloc[0]
            pp_cone_hadrons = load_hadron_particles(pp_path, pp_jet["eta"], map_ang_mpitopi(np.arctan2(pp_jet["py"], pp_jet["px"])))
            if pp_cone_hadrons.empty:
                continue
            pp_max_pt = pp_cone_hadrons["pt"].max()
            available_pp_events.append((pp_idx, pp_max_pt))
        except Exception as e:
            continue
    print(f"Found {len(available_pp_events)} PP events that pass the paper selection")
    gamma_pt_bins = [(0, 500)]
    p_ch_T_cuts = [0.0, 1.0]
    delta_r_min = 0.01
    delta_r_max = 1
    n_bins = 40
    log_min = np.log10(delta_r_min)
    log_max = np.log10(delta_r_max)
    delta_r_bins = np.logspace(log_min, log_max, n_bins+1)
    n_pt_bins = len(gamma_pt_bins)
    pbpb_jet_counts = ROOT.TH1D("pbpb_jet_counts", "PbPb Jet Counts by pT Bin;gamma pT Bin;Count", n_pt_bins, 0, n_pt_bins)
    pp_jet_counts = ROOT.TH1D("pp_jet_counts", "PP Jet Counts by pT Bin;gamma pT Bin;Count", n_pt_bins, 0, n_pt_bins)
    for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
        bin_label = f"{pt_min}-{pt_max} GeV"
        pbpb_jet_counts.GetXaxis().SetBinLabel(i+1, bin_label)
        pp_jet_counts.GetXaxis().SetBinLabel(i+1, bin_label)
    pbpb_signal_hists = {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PbPb EEC n={n_exp}, Gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                pbpb_signal_hists[key] = ROOT.TH1D(f"pbpb_signal_{hist_name}", hist_title, n_bins, delta_r_bins)
                pbpb_signal_hists[key].Sumw2()
    pbpb_sm1_hists, pbpb_m1m1_hists, pbpb_m1m2_hists = {}, {}, {}
    pbpb_spec_m1_hists = {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PbPb Spec vs M1 EEC n={n_exp}, Gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                pbpb_spec_m1_hists[key] = ROOT.TH1D(f"pbpb_spec_m1_{hist_name}", hist_title, n_bins, delta_r_bins)
                pbpb_spec_m1_hists[key].Sumw2()
    pp_spec_m1_hists = {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PP Spec vs M1 EEC n={n_exp}, gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                pp_spec_m1_hists[key] = ROOT.TH1D(f"pp_spec_m1_{hist_name}", hist_title, n_bins, delta_r_bins)
                pp_spec_m1_hists[key].Sumw2()
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PbPb EEC n={n_exp}, Gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                for hdict, prefix in zip(
                    [pbpb_sm1_hists, pbpb_m1m1_hists, pbpb_m1m2_hists],
                    ["sm1", "m1m1", "m1m2"]
                ):
                    hdict[key] = ROOT.TH1D(f"pbpb_{prefix}_{hist_name}", hist_title, n_bins, delta_r_bins)
                    hdict[key].Sumw2()
    pp_signal_hists, pp_sm1_hists, pp_m1m1_hists, pp_m1m2_hists = {}, {}, {}, {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PP EEC n={n_exp}, gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                for hdict, prefix in zip(
                    [pp_signal_hists, pp_sm1_hists, pp_m1m1_hists, pp_m1m2_hists],
                    ["signal", "sm1", "m1m1", "m1m2"]
                ):
                    hdict[key] = ROOT.TH1D(f"pp_{prefix}_{hist_name}", hist_title, n_bins, delta_r_bins)
                    hdict[key].Sumw2()
    pp_hadron_cone_hists = {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PP Hadron in Jet Cone EEC n={n_exp}, gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                pp_hadron_cone_hists[key] = ROOT.TH1D(f"pp_hadron_cone_{hist_name}", hist_title, n_bins, delta_r_bins)
                pp_hadron_cone_hists[key].Sumw2()
    pbpb_newcon_cone_hists = {}
    for n_exp in [0,1,2]:
        for gamma_pt_bin in gamma_pt_bins:
            for p_ch_T_cut in p_ch_T_cuts:
                key = (n_exp, gamma_pt_bin[0], gamma_pt_bin[1], p_ch_T_cut)
                hist_name = f"eec_n{n_exp}_jetpt{gamma_pt_bin[0]}to{gamma_pt_bin[1]}_pch{p_ch_T_cut}"
                hist_title = f"PbPb NewConRecom in Jet Cone EEC n={n_exp}, gamma pT {gamma_pt_bin[0]}-{gamma_pt_bin[1]}, p_ch>{p_ch_T_cut};R_L;EEC"
                pbpb_newcon_cone_hists[key] = ROOT.TH1D(f"pbpb_newcon_cone_{hist_name}", hist_title, n_bins, delta_r_bins)
                pbpb_newcon_cone_hists[key].Sumw2()
    processed_pb_events = 0
    processed_pp_events = 0
    for evt_idx in range(start_file, end_file):
        print(f"Processing PbPb event {evt_idx}")
        pbpb_path = os.path.join(pbpb_datapath, f"event{evt_idx}")
        hadjet_file = os.path.join(pbpb_path, "hadjet.dat")
        gamma_file = os.path.join(pbpb_path, "gamma.dat")
        if not (os.path.exists(hadjet_file) and os.path.exists(gamma_file)):
            print(f"Missing files for PbPb event {evt_idx}")
            continue
        try:
            current_hadjet_df = pd.read_csv(hadjet_file, sep=r'\s+', names=["jet_no","px","py","pz","E","eta"], engine='python')
            gamma_df = pd.read_csv(gamma_file, sep=r'\s+', names=["px","py","pz","E"], engine='python')
        except:
            print(f"Error reading files for PbPb event {evt_idx}")
            continue
        if len(current_hadjet_df) != 1 or len(gamma_df) == 0:
            print(f"Empty dataframes in PbPb event {evt_idx}")
            continue
        current_hadjet_df['phi'] = map_ang_mpitopi(np.arctan2(current_hadjet_df["py"], current_hadjet_df["px"]))
        current_hadjet_df['pt'] = np.sqrt(current_hadjet_df["px"]**2 + current_hadjet_df["py"]**2)
        gamma_df['pt'] = np.sqrt(gamma_df["px"]**2 + gamma_df["py"]**2)
        jet_row = current_hadjet_df.iloc[0]
        jet_eta, jet_phi = jet_row["eta"], jet_row["phi"]
        jet_pt = jet_row["pt"]
        if not event_passes_paper_selection(gamma_df, current_hadjet_df):
            print(f"PbPb event {evt_idx} fails the photon/jet selection")
            continue
        if jet_pt / gamma_df["pt"].iloc[0] > MAX_XJG:
            print(f"PbPb event {evt_idx} has x_jgamma > {MAX_XJG}")
            continue
        
        pbpb_newcon_particles = load_newconrecom_particles(pbpb_path, jet_eta, jet_phi)
        if pbpb_newcon_particles.empty:
            print(f"No newcon particles found for PbPb event {evt_idx}")
            continue
        pb_max_pt = pbpb_newcon_particles["pt"].max()
        print(f"PbPb max newcon particle pT: {pb_max_pt}")
        
        active_pt_bins = []
        for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
            if pt_min <= jet_pt < pt_max:
                active_pt_bins.append((pt_min, pt_max))
        if not active_pt_bins:
            print(f"PbPb jet pT {jet_pt} not in any bin")
            continue
        match_index, matched_pp_idx, matched_pp_max_pt = find_matching_pp_event(
            pb_max_pt, available_pp_events
        )
        if match_index != -1:
            available_pp_events.pop(match_index)
        if matched_pp_idx == -1:
            print(f"No matching PP event found for PbPb max newcon pT {pb_max_pt}, skipping event")
            continue
        print(f"Found matching PP event {matched_pp_idx} with max hadron pT {matched_pp_max_pt} (PbPb max newcon pT: {pb_max_pt})")
        
        pp_path = os.path.join(pp_datapath, f"event{matched_pp_idx}")
        try:
            pp_hadjet_df = pd.read_csv(os.path.join(pp_path, "hadjet.dat"), 
                                    sep=r'\s+', names=["jno","px","py","pz","E","eta"], engine='python')
            pp_gamma_df = pd.read_csv(os.path.join(pp_path, "gamma.dat"), 
                                    sep=r'\s+', names=["px","py","pz","E"], engine='python')
            pp_hadjet_df['pt'] = np.sqrt(pp_hadjet_df["px"]**2 + pp_hadjet_df["py"]**2)
            pp_hadjet_df['phi'] = map_ang_mpitopi(np.arctan2(pp_hadjet_df["py"], pp_hadjet_df["px"]))
            pp_jet_row = pp_hadjet_df.iloc[0]
            pp_jet_eta, pp_jet_phi = pp_jet_row["eta"], pp_jet_row["phi"]
            pp_jet_pt = pp_jet_row["pt"]
        except Exception as e:
            print(f"Error reading PP event {matched_pp_idx}, skipping PbPb event {evt_idx}: {e}")
            continue
        pp_hadron_particles = load_hadron_particles(pp_path, pp_jet_eta, pp_jet_phi)
        pbpb_newcon_particles, pp_hadron_particles = pbpb_newcon_particles, pp_hadron_particles
        pbpb_spec_particles = load_spec_particles(pbpb_path, jet_eta, jet_phi)
        pbpb_signal_particles = pd.concat([pbpb_newcon_particles, pbpb_spec_particles], ignore_index=True)
        
        current_hydro_torem = evt_idx % 400
        available_events = list(set(range(400)) - {current_hydro_torem})
        selected_events = random.sample(available_events, 2)
        hydro_m1_evt = evt_idx
        hydro_m2_evt = evt_idx
        hydro_m1_path = os.path.join(mb_datapath, f"event{hydro_m1_evt}/m1")
        hydro_m2_path = os.path.join(mb_datapath, f"event{hydro_m2_evt}/m2")
        signal_event_plane = event_plane_of(pbpb_path)
        hydro_m1_particles = load_mixed_event_particles(hydro_m1_path, jet_eta, jet_phi, signal_event_plane)
        hydro_m2_particles = load_mixed_event_particles(hydro_m2_path, jet_eta, jet_phi, signal_event_plane)
        
        rotated_hadron_particles = rotate_particles_to_match_axes(
            pp_hadron_particles, pp_jet_eta, pp_jet_phi, jet_eta, jet_phi
        )
        
        pp_mb_evt = evt_idx
        pp_mb_path = os.path.join(mb_datapath, f"event{pp_mb_evt}/mixed")
        pp_spec_particles = load_mixed_event_particles(pp_mb_path, jet_eta, jet_phi, signal_event_plane)
        pp_signal_particles = pd.concat([rotated_hadron_particles, pp_spec_particles], ignore_index=True)
        
        pp_m1_particles = hydro_m1_particles.copy()
        pp_m2_particles = hydro_m2_particles.copy()
        
        all_filtered_particles = {}
        required_dfs = [
            pbpb_signal_particles, hydro_m1_particles, hydro_m2_particles,
            pbpb_newcon_particles, pbpb_spec_particles,
            pp_signal_particles, rotated_hadron_particles,
            pp_m1_particles, pp_m2_particles
        ]
        if any(df.empty or 'pt' not in df.columns for df in required_dfs):
            print(f"Skipping event {evt_idx} due to empty DataFrame or missing 'pt' column")
            continue
        all_filtered_particles = {}
        for p_ch_T_cut in p_ch_T_cuts:
            all_filtered_particles[p_ch_T_cut] = {
                'pbpb_signal': pbpb_signal_particles[pbpb_signal_particles["pt"] >= p_ch_T_cut],
                'pbpb_hydro_m1': hydro_m1_particles[hydro_m1_particles["pt"] >= p_ch_T_cut],
                'pbpb_hydro_m2': hydro_m2_particles[hydro_m2_particles["pt"] >= p_ch_T_cut],
                'pbpb_newcon': pbpb_newcon_particles[pbpb_newcon_particles["pt"] >= p_ch_T_cut],
                'pbpb_spec': pbpb_spec_particles[pbpb_spec_particles["pt"] >= p_ch_T_cut],
                'pp_signal': pp_signal_particles[pp_signal_particles["pt"] >= p_ch_T_cut],
                'pp_hadron_cone': rotated_hadron_particles[rotated_hadron_particles["pt"] >= p_ch_T_cut],
                'pp_m1': pp_m1_particles[pp_m1_particles["pt"] >= p_ch_T_cut],
                'pp_m2': pp_m2_particles[pp_m2_particles["pt"] >= p_ch_T_cut],
                'pp_spec': pp_spec_particles[pp_spec_particles["pt"] >= p_ch_T_cut]
            }
        for p_ch_T_cut in p_ch_T_cuts:
            filtered = all_filtered_particles[p_ch_T_cut]
            signal_filtered = filtered['pbpb_signal']
            hydro_m1_filtered = filtered['pbpb_hydro_m1']
            hydro_m2_filtered = filtered['pbpb_hydro_m2']
            newcon_filtered = filtered['pbpb_newcon']
            spec_filtered = filtered['pbpb_spec']
            if len(signal_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(signal_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pbpb_signal_hists[key], eta, phi, pt, weight, jet_pt, n_exp, delta_r_max)
            if len(signal_filtered) > 0 and len(hydro_m1_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(signal_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(hydro_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pbpb_sm1_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, jet_pt, n_exp, delta_r_max)
            if len(hydro_m1_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(hydro_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pbpb_m1m1_hists[key], eta, phi, pt, weight, jet_pt, n_exp, delta_r_max)
            if len(hydro_m1_filtered) > 0 and len(hydro_m2_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(hydro_m1_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(hydro_m2_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pbpb_m1m2_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, jet_pt, n_exp, delta_r_max)
            spec_filtered = filtered['pbpb_spec']
            if len(spec_filtered) > 0 and len(hydro_m1_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(spec_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(hydro_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pbpb_spec_m1_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, jet_pt, n_exp, delta_r_max)
            if len(newcon_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(newcon_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pbpb_newcon_cone_hists[key], eta, phi, pt, weight, jet_pt, n_exp, delta_r_max)
        for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
            if pt_min <= jet_pt < pt_max:
                pbpb_jet_counts.Fill(i)
        processed_pb_events += 1
        for p_ch_T_cut in p_ch_T_cuts:
            filtered = all_filtered_particles[p_ch_T_cut]
            signal_filtered = filtered['pp_signal']
            hadron_cone_filtered = filtered['pp_hadron_cone']
            pp_m1_filtered = filtered['pp_m1']
            pp_m2_filtered = filtered['pp_m2']
            pp_spec_filtered = filtered['pp_spec']
            if len(signal_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(signal_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pp_signal_hists[key], eta, phi, pt, weight, pp_jet_pt, n_exp, delta_r_max)
            if len(signal_filtered) > 0 and len(pp_m1_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(signal_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(pp_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pp_sm1_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, pp_jet_pt, n_exp, delta_r_max)
            if len(pp_m1_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(pp_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pp_m1m1_hists[key], eta, phi, pt, weight, pp_jet_pt, n_exp, delta_r_max)
            if len(pp_m1_filtered) > 0 and len(pp_m2_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(pp_m1_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(pp_m2_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pp_m1m2_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, pp_jet_pt, n_exp, delta_r_max)
            if len(hadron_cone_filtered) >= 2:
                eta, phi, pt, weight = particles_to_arrays(hadron_cone_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_pairs(pp_hadron_cone_hists[key], eta, phi, pt, weight, pp_jet_pt, n_exp, delta_r_max)
            if len(pp_spec_filtered) > 0 and len(pp_m1_filtered) > 0:
                eta1, phi1, pt1, weight1 = particles_to_arrays(pp_spec_filtered)
                eta2, phi2, pt2, weight2 = particles_to_arrays(pp_m1_filtered)
                for n_exp in [0,1,2]:
                    for pt_bin in active_pt_bins:
                        key = (n_exp, pt_bin[0], pt_bin[1], p_ch_T_cut)
                        fill_histogram_cross_pairs(pp_spec_m1_hists[key], eta1, phi1, pt1, weight1, eta2, phi2, pt2, weight2, pp_jet_pt, n_exp, delta_r_max)
        for i, (pt_min, pt_max) in enumerate(gamma_pt_bins):
            if pt_min <= jet_pt < pt_max:
                pp_jet_counts.Fill(i)
        processed_pp_events += 1
        print(f"Processed PP event {matched_pp_idx}")
        print(f"Progress: {evt_idx-start_file+1}/{end_file-start_file} event pairs")
        print(f"Successfully processed: {processed_pb_events} PbPb events, {processed_pp_events} PP events")
    print(f"Completed processing with {processed_pb_events} PbPb events and {processed_pp_events} PP events")
    outfile = ROOT.TFile(outfilename, "RECREATE")
    pbpb_dir = outfile.mkdir("PbPb")
    pp_dir = outfile.mkdir("PP")
    counts_dir = outfile.mkdir("JetCounts")
    pp_hadron_cone_dir = pp_dir.mkdir("hadron_cone")
    pp_dir.cd()
    pp_signal_dir = pp_dir.mkdir("signal")
    pp_sm1_dir = pp_dir.mkdir("sm1")
    pp_m1m1_dir = pp_dir.mkdir("m1m1")
    pp_m1m2_dir = pp_dir.mkdir("m1m2")
    counts_dir.cd()
    pbpb_jet_counts.Write()
    pp_jet_counts.Write()
    pbpb_signal_dir = pbpb_dir.mkdir("signal")
    pbpb_sm1_dir = pbpb_dir.mkdir("sm1")
    pbpb_m1m1_dir = pbpb_dir.mkdir("m1m1")
    pbpb_m1m2_dir = pbpb_dir.mkdir("m1m2")
    pbpb_spec_m1_dir = pbpb_dir.mkdir("spec_m1")
    pp_spec_m1_dir = pp_dir.mkdir("spec_m1")
    pbpb_newcon_cone_dir = pbpb_dir.mkdir("newcon_cone")
    pbpb_newcon_cone_dir.cd()
    for key, hist in pbpb_newcon_cone_hists.items():
        hist.Write()
    pbpb_signal_dir.cd()
    for key, hist in pbpb_signal_hists.items():
        hist.Write()
    pbpb_sm1_dir.cd()
    for key, hist in pbpb_sm1_hists.items():
        hist.Write()
    pbpb_m1m1_dir.cd()
    for key, hist in pbpb_m1m1_hists.items():
        hist.Write()
    pbpb_m1m2_dir.cd()
    for key, hist in pbpb_m1m2_hists.items():
        hist.Write()
    pp_signal_dir.cd()
    for key, hist in pp_signal_hists.items():
        hist.Write()
    pp_sm1_dir.cd()
    for key, hist in pp_sm1_hists.items():
        hist.Write()
    pp_m1m1_dir.cd()
    for key, hist in pp_m1m1_hists.items():
        hist.Write()
    pp_m1m2_dir.cd()
    for key, hist in pp_m1m2_hists.items():
        hist.Write()
    pp_hadron_cone_dir.cd()
    for key, hist in pp_hadron_cone_hists.items():
        hist.Write()
    pbpb_spec_m1_dir.cd()
    for key, hist in pbpb_spec_m1_hists.items():
        hist.Write()
    pp_spec_m1_dir.cd()
    for key, hist in pp_spec_m1_hists.items():
        hist.Write()
    outfile.Close()
    print(f"Histograms written to {outfilename}")

if __name__ == '__main__':
    pbpb_datapath = "/home/CoLBT"
    pp_datapath = "/home/PP"
    hydro_datapath = "/home/Hydrobackground"
    mb_datapath = "/home/EEC_paper_macros/final_paper_macros/CoLBT_Minimum_Bias_Regional_deta"  # written by m12mixed_etabase_creation.py
    outfilename = "/home/EEC_paper_macros/final_paper_macros/EEC_embed_parton_match_expt.root"
    energy_energy_correlator_pbpbpp(pbpb_datapath, pp_datapath, hydro_datapath, mb_datapath, outfilename, start_file=0, end_file=7999, pp_start=0, pp_end=7999)

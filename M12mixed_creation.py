#selects minimum bias events based on region P multiplicity
import numpy as np
import pandas as pd
import os
import shutil
import bisect
from functools import lru_cache  # <-- 1. IMPORT lru_cache FROM THE CORRECT MODULE

# Import constants and binning
from spec_new import NY, NPT, NPHI, Y, PT, PHI, gala15w, INVP, gaulew48
from const import HBARC

def map_ang_mpitopi(x):
    return ((x + np.pi) % (2 * np.pi)) - np.pi

def load_spec_particles(filepath):
    try:
        event_charged_dat = os.path.join(filepath, "dNdEtaPtdPtdPhi_Charged.dat")
        if not os.path.exists(event_charged_dat):
            return None
        # Using fromfile is faster for simple binary-like text
        spec_data = np.fromfile(event_charged_dat, sep=' ').reshape(NY, NPT, NPHI) / (HBARC**3.0)
        
        eta_flat, pt_flat, phi_flat, eta_width_flat, pt_width_flat, phi_width_flat = get_spec_grid_constants()
        
        particle_counts_flat = (spec_data.flatten() * eta_width_flat * pt_width_flat * phi_width_flat * pt_flat)
        mask = particle_counts_flat > 1e-9 # Mask for non-zero counts
        
        return pd.DataFrame({
            "phi": phi_flat[mask],
            "weight": particle_counts_flat[mask]
        })
    except Exception:
        return None

# <-- 2. THE DECORATOR NOW CORRECTLY USES lru_cache FROM functools
@lru_cache(maxsize=1)
def get_spec_grid_constants():
    eta_width = np.empty_like(Y)
    eta_width[1:-1] = (Y[2:] - Y[:-2]) / 2.0
    eta_width[0] = (Y[1] - Y[0]) / 2.0
    eta_width[-1] = (Y[-1] - Y[-2]) / 2.0
    pt_width = gala15w * INVP
    phi_width = np.pi * np.concatenate((gaulew48, gaulew48[::-1]))
    
    eta_grid, pt_grid, phi_grid = np.meshgrid(Y, PT, PHI, indexing='ij')
    eta_width_grid, pt_width_grid, phi_width_grid = np.meshgrid(eta_width, pt_width, phi_width, indexing='ij')
    
    return (eta_grid.flatten(), pt_grid.flatten(), map_ang_mpitopi(phi_grid.flatten()),
            eta_width_grid.flatten(), pt_width_grid.flatten(), phi_width_grid.flatten())

def load_newconrecom_particles(filepath):
    try:
        newcon_path = os.path.join(filepath, "NewConRecom.dat")
        if not os.path.exists(newcon_path) or os.path.getsize(newcon_path) == 0:
            return None
        data = np.loadtxt(newcon_path, usecols=(1, 2), ndmin=2) # Only load px, py
        px, py = data[:, 0], data[:, 1]
        phi = map_ang_mpitopi(np.arctan2(py, px))
        return pd.DataFrame({"phi": phi, "weight": np.ones_like(phi)})
    except Exception:
        return None

def calc_event_plane_fast(phi_arr, weight_arr):
    q2_x = np.sum(weight_arr * np.cos(2 * phi_arr))
    q2_y = np.sum(weight_arr * np.sin(2 * phi_arr))
    return map_ang_mpitopi(np.arctan2(q2_y, q2_x) / 2.0) if (q2_x != 0 or q2_y != 0) else 0.0

def load_event_data(filepath):
    spec_df = load_spec_particles(filepath)
    newcon_df = load_newconrecom_particles(filepath)
    
    if spec_df is None and newcon_df is None:
        return None, 0.0
    
    if spec_df is None:
        combined = newcon_df
    elif newcon_df is None:
        combined = spec_df
    else:
        combined = pd.concat([spec_df, newcon_df], ignore_index=True, copy=False)
        
    phi_arr = combined["phi"].values
    weight_arr = combined["weight"].values
    event_plane = calc_event_plane_fast(phi_arr, weight_arr)
    return (phi_arr, weight_arr), event_plane

def calc_multiplicity_in_region_fast(phi_arr, weight_arr, jet_phi, event_plane):
    particles_phi_rel = map_ang_mpitopi(phi_arr - event_plane)
    jet_phi_rel = map_ang_mpitopi(jet_phi - event_plane)
    delta_phi = map_ang_mpitopi(particles_phi_rel - jet_phi_rel)
    mask = (np.abs(delta_phi - np.pi / 2) <= np.pi / 16) | (np.abs(delta_phi + np.pi / 2) <= np.pi / 16)
    return np.sum(weight_arr[mask])

def copy_event_files(source_path, dest_path, files_to_copy):
    os.makedirs(dest_path, exist_ok=True)
    for filename in files_to_copy:
        source_file = os.path.join(source_path, filename)
        dest_file = os.path.join(dest_path, filename)
        if os.path.exists(source_file):
            shutil.copy2(source_file, dest_file)

def is_mb_event(filepath):
    hadjet_file = os.path.join(filepath, "hadjet.dat")
    if not os.path.exists(hadjet_file):
        return True
    try:
        with open(hadjet_file, 'r') as f:
            return f.read().strip() == ""
    except IOError:
        return True

def main_analysis(pbpb_datapath, output_base_path, start_file, end_file, mb_start_file, mb_end_file):
    files_to_copy = ["NewConRecom.dat", "dNdEtaPtdPtdPhi_Charged.dat"]
    
    print("--- Pass 1: Cataloging all events... ---")
    event_catalog = {}
    mb_indices = []
    for idx in range(mb_start_file, mb_end_file):
        if idx % 1 == 0:
            print(f"Cataloging event {idx}/{mb_end_file-1}")
        
        pbpb_path = os.path.join(pbpb_datapath, f"event{idx}")
        if not os.path.isdir(pbpb_path):
            continue
            
        particle_data, event_plane = load_event_data(pbpb_path)
        if particle_data is None:
            continue
        
        is_mb = is_mb_event(pbpb_path)
        event_catalog[idx] = {'particles': particle_data, 'event_plane': event_plane, 'is_mb': is_mb}
        if is_mb:
            mb_indices.append(idx)
    
    print(f"--- Cataloging complete. Found {len(mb_indices)} MB events. ---")
    if not mb_indices:
        print("No minimum bias events found. Exiting.")
        return

    print("\n--- Pass 2: Processing signal events and finding matches... ---")
    signal_events_processed = 0
    for evt_idx in range(start_file, end_file):
        print(evt_idx)
        print(f"\nProcessing signal event {evt_idx}/{end_file-1}", end="")

        pbpb_path = os.path.join(pbpb_datapath, f"event{evt_idx}")
        try:
            hadjet_data = np.loadtxt(os.path.join(pbpb_path, "hadjet.dat"), ndmin=2)
            if hadjet_data.shape[0] != 1:
                print(" -> Skipped (Not a single-jet event)")
                continue
            jet_px, jet_py = hadjet_data[0, 1], hadjet_data[0, 2]
        except (IOError, ValueError):
            print(" -> Skipped (No valid jet file)")
            continue
        
        if evt_idx not in event_catalog:
            print(" -> Skipped (Not found in catalog)")
            continue

        signal_data = event_catalog[evt_idx]
        jet_phi = map_ang_mpitopi(np.arctan2(jet_py, jet_px))
        
        signal_multiplicity = calc_multiplicity_in_region_fast(
            signal_data['particles'][0], signal_data['particles'][1], jet_phi, signal_data['event_plane'])
        
        matching_mb_events = []
        
        start_pos = bisect.bisect_left(mb_indices, evt_idx)
        left, right = start_pos - 1, start_pos
        
        while len(matching_mb_events) < 3 and (left >= 0 or right < len(mb_indices)):
            check_left = False
            if left >= 0 and right < len(mb_indices):
                if abs(mb_indices[left] - evt_idx) < abs(mb_indices[right] - evt_idx):
                    check_left = True
            elif left >= 0:
                check_left = True

            if check_left:
                mb_idx = mb_indices[left]
                left -= 1
            else: 
                mb_idx = mb_indices[right]
                right += 1

            if mb_idx == evt_idx: continue

            mb_data = event_catalog[mb_idx]
            mb_multiplicity = calc_multiplicity_in_region_fast(
                mb_data['particles'][0], mb_data['particles'][1], jet_phi, mb_data['event_plane'])

            if abs(mb_multiplicity - signal_multiplicity) / (signal_multiplicity + 1e-9) <= 0.001:
                matching_mb_events.append(mb_idx)

        if len(matching_mb_events) >= 3:
            selected_matches = matching_mb_events[:3]
            print(f" -> Found 3 matches. Saving.")
            signal_events_processed += 1
            
            output_event_path = os.path.join(output_base_path, f"event{evt_idx}")
            m1, m2, mixed = selected_matches[0], selected_matches[1], selected_matches[2]

            copy_event_files(os.path.join(pbpb_datapath, f"event{m1}"), os.path.join(output_event_path, "m1"), files_to_copy)
            copy_event_files(os.path.join(pbpb_datapath, f"event{m2}"), os.path.join(output_event_path, "m2"), files_to_copy)
            copy_event_files(os.path.join(pbpb_datapath, f"event{mixed}"), os.path.join(output_event_path, "mixed"), files_to_copy)
            
            with open(os.path.join(output_event_path, "mb_event_info.txt"), 'w') as f:
                f.write(f"Signal event: {evt_idx}\n")
                f.write(f"Signal multiplicity in region: {signal_multiplicity:.2f}\n")
                f.write(f"Found {len(matching_mb_events)} matching MB events searching from nearest.\n")
                f.write(f"\nSelected MB events:\n")
                f.write(f"m1: event{m1}\n")
                f.write(f"m2: event{m2}\n")
                f.write(f"mixed: event{mixed}\n")
        else:
            print(f" -> Skipped (Found only {len(matching_mb_events)} matches)")

    print(f"\n\nAnalysis complete!")
    print(f"Created mixed event directories for {signal_events_processed} signal events.")
    print(f"Output saved to {output_base_path}")

if __name__ == '__main__':
    pbpb_datapath = "/home/CoLBT"
    output_base_path = "./CoLBT_Minimum_Bias_Regional"
    
    os.makedirs(output_base_path, exist_ok=True)

    main_analysis(
        pbpb_datapath,
        output_base_path,
        start_file=0,
        end_file=7999,
        mb_start_file=0,
        mb_end_file=7999
    )

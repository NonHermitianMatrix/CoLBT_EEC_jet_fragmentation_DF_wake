# View in RAW

Used to study jet fragmentation location using EEC and look at the effect of diffusion wake in QGP on isolation of EEC of jet shower hadrons.

To run this analysis, run the code like so:
1) Make sure const.py and spec_new.py are in the same directory as rest of the macros.
2) Run M12mixed_creation.py to make M_1, M_2, and Mixed events:
    First define these:
    pbpb_datapath = "/home/CoLBT"
    output_base_path = "./CoLBT_Minimum_Bias_Regional"
    and define these: main_analysis(
        pbpb_datapath,
        output_base_path,
        start_file=0, # in data
        end_file=7999, # in data
        mb_start_file=0, #in output
        mb_end_file=7999 # in output (suggested you make them same range or out range < in range to minimize event repetation, but others also work)
3) Run these macros to get EEC of pairings from {SS, SM1, SM2, M1M2} of PbPb, pp embedded events along with unnormalized EEC_{j,orij} for Pb and pp events and number of jets in some output root files:
   Define the following as per your dataset in these macros before running them:
   if __name__ == '__main__':
    pbpb_datapath  = "/home/CoLBT"
    pp_datapath    = "/home/PP"
    hydro_datapath = "/home/Hydrobackground"
    outfilename    = "/home/EEC_embed_parton_match.root"
    energy_energy_correlator_pbpbpp(pbpb_datapath, pp_datapath, hydro_datapath, outfilename, start_file=0, end_file=7999, pp_start=0, pp_end=7999)
     i) EEC_Pbparton_ppjet_match.py to match jet parton pt after traversing QGP to pp jet pt
     ii) EEC_pbjet_ppgamma_match.py to match pb jet gamma after being quenched by QGP to pp jet gamma
     iii) EEC_leading_had_match.py to match leading hadron pt in pbpb and pp jets
     iv) EEC_gamma_match.py to macth initial gamma pt of pbpb and pp jets
     v) EEC_model_augmented_gamma_match.py to get weighted EEC of case iv using data only available in model and not in experiments
     vi) EEC_augmented_gamma_match.py to get weighted EEC of case iv using data from model that is available in experiments
 5) Run EEC_comaparison_plots.py to get the normalized EEC_{j,orij} and the EEC_{j} for PbPb and pp embedded events made suing PbPb and pp constrints from step 3:
    Define the input as root file output of macros in step 3 and output as you want:
    input_file = ROOT.TFile.Open("/home/EEC_embed_augmented_expt_Regional.root", "READ")
    output_file = ROOT.TFile.Open("/home/EEC_embed_augmented_expt_Regional_opp.root", "RECREATE")

Expected data structure of CoLBT, PP and created minimum bias events directory:
Root Directory
├── /home/CoLBT/                          # PbPb collision events
│   ├── event0/
│   │   ├── hadjet.dat                    # Jet data (jet_no, px, py, pz, E, eta)
│   │   ├── gamma.dat                     # Photon data (px, py, pz, E)
│   │   ├── hadron.dat                    # Charged hadrons (pid, px, py, pz, E)
│   │   ├── NewConRecom.dat               # Reconstructed particles (pid, px, py, pz, E, mass, x, y, z, t)
│   │   └── dNdEtaPtdPtdPhi_Charged.dat   # Spectrum grid (NY×NPT×NPHI)
│   ├── event1/
│   │   └── [same files as event0]
│   └── event...N/
│
├── /home/PP/                             # pp collision events (reference)
│   ├── event0/
│   │   ├── hadjet.dat                    # Jet data
│   │   ├── gamma.dat                     # Photon data
│   │   └── hadron.dat                    # Hadron data
│   ├── event1/
│   │   └── [same files as event0]
│   └── event...N/
│
└── ./CoLBT_Minimum_Bias_Regional/        # Mixed/background events
    ├── event0/
    │   ├── m1/                           # First mixed event
    │   │   ├── dNdEtaPtdPtdPhi_Charged.dat
    │   │   └── NewConRecom.dat
    │   ├── m2/                           # Second mixed event
    │   │   ├── dNdEtaPtdPtdPhi_Charged.dat
    │   │   └── NewConRecom.dat
    │   └── mixed/                        # Combined mixed event
    │       ├── dNdEtaPtdPtdPhi_Charged.dat
    │       └── NewConRecom.dat
    ├── event1/
    │   └── [same structure as event0]
    └── event...N/

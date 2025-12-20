import ROOT

# Disable stat box and title globally
ROOT.gStyle.SetOptStat(0)
ROOT.gStyle.SetOptTitle(0)

def get_bin_width(hist, bin_num):
    return hist.GetBinWidth(bin_num)

def normalize_by_jets(hist, n_jets):
    if n_jets > 0:
        hist.Scale(1.0 / n_jets)

def normalize_by_rel_bin_width(hist):
    first_bin_width = get_bin_width(hist, 1)
    for i in range(1, hist.GetNbinsX() + 1):
        current_bin_width = get_bin_width(hist, i)
        ratio = current_bin_width / first_bin_width
        content = hist.GetBinContent(i)
        error = hist.GetBinError(i)
        hist.SetBinContent(i, content / ratio)
        hist.SetBinError(i, error / ratio)

def subtract_histograms(s, sm1, m1m2, m1m1, name):
    result = s.Clone(name)
    result.Add(sm1, -1)
    result.Add(m1m2, 1)
    result.Add(m1m1, -1) 
    return result

def extract_histogram_parameters(hist_name):
    parts = hist_name.split('_')
    try:
        for i, part in enumerate(parts):
            if part.startswith('n'):
                n_exp = part[1:]
            elif part.startswith('jetpt'):
                jetpt_parts = part[5:].split('to')
                jetpt_min = int(jetpt_parts[0])
                jetpt_max = int(jetpt_parts[1])
            elif part.startswith('pch'):
                pch_cut = part[3:]
        
        return {
            'n_exp': n_exp,
            'jetpt_min': jetpt_min,
            'jetpt_max': jetpt_max,
            'pch_cut': pch_cut
        }
    except:
        return None

def draw_info_text(x=0.55, y=0.85):
    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.035)
    latex.SetTextFont(42)
    latex.DrawLatex(x, y, "0-10% centrality, #sqrt{s_{NN}} = 5.02 TeV")

def create_combined_comparison_plots_with_variations(pbpb_results, pp_results, pbpb_newcon_cone_processed, pp_hadron_cone_processed, output_file):
    dirs_to_create = [
        "combined_comparison_plots",
        "combined_comparison_plots_o",
        "pbpb_only_plots",
        "pp_only_plots",
        "markers_only_plots",
        "pbpb_markers_pp_dashed",
        "pbpb_markers_pbpb_dashed",
        "pbpb_markers_both_dashed"
    ]
    
    for dir_name in dirs_to_create:
        if not output_file.GetDirectory(dir_name):
            output_file.mkdir(dir_name)
    
    pp_results_map = {}
    for key, hist in pp_results.items():
        pp_results_map[key] = hist
    
    plots_created = 0
    
    for pbpb_key, pbpb_hist in pbpb_results.items():
        params = extract_histogram_parameters(f"pbpb_{pbpb_key}")
        if not params:
            print(f"Warning: Could not extract parameters from PbPb result key: {pbpb_key}")
            continue
        
        n_exp = params['n_exp']
        jetpt_min = params['jetpt_min']
        jetpt_max = params['jetpt_max']
        pch_cut = params['pch_cut']
        
        pp_hist = pp_results_map.get(pbpb_key)
        if not pp_hist:
            print(f"Warning: No matching PP result found for {pbpb_key}")
            continue
        
        pbpb_newcon_key = f"pbpb_newcon_cone_eec_n{n_exp}_jetpt{jetpt_min}to{jetpt_max}_pch{pch_cut}"
        pbpb_newcon_hist = pbpb_newcon_cone_processed.get(pbpb_newcon_key)
        if not pbpb_newcon_hist:
            print(f"Warning: No matching PbPb newcon cone histogram found for {pbpb_key}")
            continue
        
        pp_hadron_key = f"pp_hadron_cone_eec_n{n_exp}_jetpt{jetpt_min}to{jetpt_max}_pch{pch_cut}"
        pp_hadron_hist = pp_hadron_cone_processed.get(pp_hadron_key)
        if not pp_hadron_hist:
            print(f"Warning: No matching PP hadron cone histogram found for {pbpb_key}")
            continue
        
        canvas_name_base = f"combined_{pbpb_key}"
        title_info = f"n_{n_exp}, p_{{T}}^{{jet}} > 50 GeV/c, p_{{T}}^{{#gamma}} > 100 GeV/c, p_{{T,h}} > {pch_cut} GeV/c"
        
        # Remove stats box from histograms
        pbpb_hist.SetStats(0)
        pp_hist.SetStats(0)
        pbpb_newcon_hist.SetStats(0)
        pp_hadron_hist.SetStats(0)
        
        # Remove title from histograms
        pbpb_hist.SetTitle("")
        pp_hist.SetTitle("")
        pbpb_newcon_hist.SetTitle("")
        pp_hadron_hist.SetTitle("")
        
        pbpb_graph = ROOT.TGraphErrors(pbpb_hist)
        for i in range(pbpb_graph.GetN()):
            pbpb_graph.SetPointError(i, 0, pbpb_hist.GetBinError(i+1))
        pbpb_graph.SetLineColor(4)
        pbpb_graph.SetMarkerColor(4)
        pbpb_graph.SetMarkerStyle(20)
        pbpb_graph.SetMarkerSize(0.8)
        pbpb_graph.SetLineWidth(2)
        
        pp_graph = ROOT.TGraphErrors(pp_hist)
        for i in range(pp_graph.GetN()):
            pp_graph.SetPointError(i, 0, pp_hist.GetBinError(i+1))
        pp_graph.SetLineColor(2)
        pp_graph.SetMarkerColor(2)
        pp_graph.SetMarkerStyle(24)
        pp_graph.SetMarkerSize(0.8)
        pp_graph.SetLineWidth(2)
        
        pbpb_newcon_graph = ROOT.TGraphErrors(pbpb_newcon_hist)
        for i in range(pbpb_newcon_graph.GetN()):
            pbpb_newcon_graph.SetPointError(i, 0, pbpb_newcon_hist.GetBinError(i+1))
        pbpb_newcon_graph.SetLineColor(4)
        pbpb_newcon_graph.SetMarkerColor(4)
        pbpb_newcon_graph.SetLineStyle(2)
        pbpb_newcon_graph.SetLineWidth(2)
        pbpb_newcon_graph.SetMarkerStyle(1)
        pbpb_newcon_graph.SetMarkerSize(0)
        
        pp_hadron_graph = ROOT.TGraphErrors(pp_hadron_hist)
        for i in range(pp_hadron_graph.GetN()):
            pp_hadron_graph.SetPointError(i, 0, pp_hadron_hist.GetBinError(i+1))
        pp_hadron_graph.SetLineColor(2)
        pp_hadron_graph.SetMarkerColor(2)
        pp_hadron_graph.SetLineStyle(7)
        pp_hadron_graph.SetLineWidth(2)
        pp_hadron_graph.SetMarkerStyle(1)
        pp_hadron_graph.SetMarkerSize(0)
        
        # Clone for inset with rebinning by 2
        pbpb_hist_inset = pbpb_hist.Clone("pbpb_hist_inset")
        pbpb_hist_inset.Rebin(1)
        pbpb_hist_inset.SetStats(0)
        pbpb_hist_inset.SetTitle("")
        pp_hist_inset = pp_hist.Clone("pp_hist_inset")
        pp_hist_inset.Rebin(1)
        pp_hist_inset.SetStats(0)
        pp_hist_inset.SetTitle("")
        pbpb_newcon_hist_inset = pbpb_newcon_hist.Clone("pbpb_newcon_hist_inset")
        pbpb_newcon_hist_inset.Rebin(1)
        pbpb_newcon_hist_inset.SetStats(0)
        pbpb_newcon_hist_inset.SetTitle("")
        pp_hadron_hist_inset = pp_hadron_hist.Clone("pp_hadron_hist_inset")
        pp_hadron_hist_inset.Rebin(1)
        pp_hadron_hist_inset.SetStats(0)
        pp_hadron_hist_inset.SetTitle("")
        
        # Inset graphs with thinner markers
        pbpb_graph_inset = ROOT.TGraphErrors(pbpb_hist_inset)
        for i in range(pbpb_graph_inset.GetN()):
            pbpb_graph_inset.SetPointError(i, 0, pbpb_hist_inset.GetBinError(i+1))
        pbpb_graph_inset.SetLineColor(4)
        pbpb_graph_inset.SetMarkerColor(4)
        pbpb_graph_inset.SetMarkerStyle(20)
        pbpb_graph_inset.SetMarkerSize(0.3)
        pbpb_graph_inset.SetLineWidth(1)
        
        pp_graph_inset = ROOT.TGraphErrors(pp_hist_inset)
        for i in range(pp_graph_inset.GetN()):
            pp_graph_inset.SetPointError(i, 0, pp_hist_inset.GetBinError(i+1))
        pp_graph_inset.SetLineColor(2)
        pp_graph_inset.SetMarkerColor(2)
        pp_graph_inset.SetMarkerStyle(24)
        pp_graph_inset.SetMarkerSize(0.3)
        pp_graph_inset.SetLineWidth(1)
        
        pbpb_newcon_graph_inset = ROOT.TGraphErrors(pbpb_newcon_hist_inset)
        for i in range(pbpb_newcon_graph_inset.GetN()):
            pbpb_newcon_graph_inset.SetPointError(i, 0, pbpb_newcon_hist_inset.GetBinError(i+1))
        pbpb_newcon_graph_inset.SetLineColor(4)
        pbpb_newcon_graph_inset.SetMarkerColor(4)
        pbpb_newcon_graph_inset.SetLineStyle(2)
        pbpb_newcon_graph_inset.SetLineWidth(1)
        pbpb_newcon_graph_inset.SetMarkerStyle(1)
        pbpb_newcon_graph_inset.SetMarkerSize(0)
        
        pp_hadron_graph_inset = ROOT.TGraphErrors(pp_hadron_hist_inset)
        for i in range(pp_hadron_graph_inset.GetN()):
            pp_hadron_graph_inset.SetPointError(i, 0, pp_hadron_hist_inset.GetBinError(i+1))
        pp_hadron_graph_inset.SetLineColor(2)
        pp_hadron_graph_inset.SetMarkerColor(2)
        pp_hadron_graph_inset.SetLineStyle(7)
        pp_hadron_graph_inset.SetLineWidth(1)
        pp_hadron_graph_inset.SetMarkerStyle(1)
        pp_hadron_graph_inset.SetMarkerSize(0)
        
        all_hists = [pbpb_hist, pp_hist, pbpb_newcon_hist, pp_hadron_hist]
        max_value = max([h.GetMaximum() for h in all_hists]) * 1.3
        min_value = min([h.GetMinimum() for h in all_hists])
        
        if min_value >= 0:
            min_value = min_value * 0.8 if min_value > 0 else -max_value * 0.1
        else:
            min_value = min_value * 1.2
        
        output_file.cd("combined_comparison_plots")
        canvas = ROOT.TCanvas(canvas_name_base, "", 1000, 700)
        canvas.SetLogx()
        canvas.SetLeftMargin(0.12)
        canvas.SetRightMargin(0.05)
        canvas.SetTopMargin(0.08)
        canvas.SetBottomMargin(0.12)
        
        pbpb_hist.SetMaximum(max_value)
        pbpb_hist.SetMinimum(min_value)
        pbpb_hist.SetLineColor(0)
        pbpb_hist.GetXaxis().SetTitle("#Delta R")
        pbpb_hist.GetYaxis().SetTitle("EEC(#Delta R)")
        pbpb_hist.GetXaxis().SetTitleSize(0.045)
        pbpb_hist.GetYaxis().SetTitleSize(0.045)
        pbpb_hist.GetXaxis().SetLabelSize(0.04)
        pbpb_hist.GetYaxis().SetLabelSize(0.04)
        pbpb_hist.GetXaxis().SetTitleOffset(1.1)
        pbpb_hist.GetYaxis().SetTitleOffset(1.3)
        pbpb_hist.Draw("HIST")
        
        pbpb_graph.Draw("PE SAME")
        pp_graph.Draw("PE SAME")
        pbpb_newcon_graph.Draw("L SAME")
        pbpb_newcon_graph.Draw("PE SAME")
        pp_hadron_graph.Draw("L SAME")
        pp_hadron_graph.Draw("PE SAME")
        
        legend = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend.SetFillStyle(0)
        legend.SetBorderSize(0)
        legend.SetTextSize(0.035)
        legend.SetTextFont(42)
        legend.SetHeader("EEC of Charged Hadrons")
        legend.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend.AddEntry(pbpb_newcon_graph, "EEC_{j,orij} [Pb+Pb]", "l")
        legend.AddEntry(pp_graph, "EEC_{j,aug} [p+p]", "p")
        legend.AddEntry(pp_hadron_graph, "EEC_{j,orij} [p+p]", "l")
        legend.Draw()
        
        zero_line = ROOT.TLine(pbpb_hist.GetXaxis().GetXmin(), 0, pbpb_hist.GetXaxis().GetXmax(), 0)
        zero_line.SetLineStyle(3)
        zero_line.SetLineColor(ROOT.kGray+1)
        zero_line.SetLineWidth(1)
        zero_line.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        
        inset_pad = ROOT.TPad("inset_pad", "inset_pad", 0.52, 0.38, 0.92, 0.7)
        inset_pad.SetLogx()
        inset_pad.SetLeftMargin(0.04)
        inset_pad.SetRightMargin(0.05)
        inset_pad.SetTopMargin(0.10)
        inset_pad.SetBottomMargin(0.08)
        inset_pad.Draw()
        inset_pad.cd()
        
        inset_frame = pbpb_hist_inset.Clone("inset_frame")
        inset_frame.SetStats(0)
        inset_frame.SetTitle("")
        inset_frame.GetXaxis().SetRangeUser(0.09, 1)
        inset_frame.SetMinimum(0)
        inset_frame.SetMaximum(750e-6)
        inset_frame.GetXaxis().SetLabelSize(0.06)
        inset_frame.GetYaxis().SetLabelSize(0.06)
        inset_frame.GetXaxis().SetTitleSize(0)
        inset_frame.GetYaxis().SetTitleSize(0)
        inset_frame.SetLineColor(0)
        # Move the exponent to the top left of the inset
        inset_frame.GetYaxis().SetMaxDigits(3)
        ROOT.TGaxis.SetExponentOffset(-0.05, 0.01, "y")
        inset_frame.Draw("HIST")
        
        pbpb_graph_inset.Draw("PE SAME")
        pp_graph_inset.Draw("PE SAME")
        pbpb_newcon_graph_inset.Draw("L SAME")
        pbpb_newcon_graph_inset.Draw("PE SAME")
        pp_hadron_graph_inset.Draw("L SAME")
        pp_hadron_graph_inset.Draw("PE SAME")
        
        zero_line_inset = ROOT.TLine(0.09, 0, 1, 0)
        zero_line_inset.SetLineStyle(3)
        zero_line_inset.SetLineColor(ROOT.kGray+1)
        zero_line_inset.SetLineWidth(1)
        zero_line_inset.Draw("same")
        
        canvas.cd()
        canvas.Write()
        
        # Reset exponent offset for main plots
        ROOT.TGaxis.SetExponentOffset(0, 0, "y")
        
        output_file.cd("combined_comparison_plots_o")
        canvas_dashed = ROOT.TCanvas(f"dashed_{canvas_name_base}", "", 1000, 700)
        canvas_dashed.SetLogx()
        canvas_dashed.SetLeftMargin(0.12)
        canvas_dashed.SetRightMargin(0.05)
        canvas_dashed.SetTopMargin(0.08)
        canvas_dashed.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_newcon_graph.Draw("L SAME")
        pbpb_newcon_graph.Draw("PE SAME")
        pp_hadron_graph.Draw("L SAME")
        pp_hadron_graph.Draw("PE SAME")
        
        legend_dashed = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_dashed.SetFillStyle(0)
        legend_dashed.SetBorderSize(0)
        legend_dashed.SetTextSize(0.035)
        legend_dashed.SetTextFont(42)
        legend_dashed.SetHeader("EEC")
        legend_dashed.AddEntry(pbpb_newcon_graph, "EEC_{j,orij} [Pb+Pb]", "l")
        legend_dashed.AddEntry(pp_hadron_graph, "EEC_{j,orij} [p+p]", "l")
        legend_dashed.Draw()
        
        zero_line_dashed = zero_line.Clone()
        zero_line_dashed.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_dashed.Write()
        
        output_file.cd("pbpb_only_plots")
        canvas_pbpb = ROOT.TCanvas(f"pbpb_{canvas_name_base}", "", 1000, 700)
        canvas_pbpb.SetLogx()
        canvas_pbpb.SetLeftMargin(0.12)
        canvas_pbpb.SetRightMargin(0.05)
        canvas_pbpb.SetTopMargin(0.08)
        canvas_pbpb.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_graph.Draw("PE SAME")
        
        legend_pbpb = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_pbpb.SetFillStyle(0)
        legend_pbpb.SetBorderSize(0)
        legend_pbpb.SetTextSize(0.035)
        legend_pbpb.SetTextFont(42)
        legend_pbpb.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend_pbpb.Draw()
        
        zero_line_pbpb = zero_line.Clone()
        zero_line_pbpb.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_pbpb.Write()
        
        output_file.cd("pp_only_plots")
        canvas_pp = ROOT.TCanvas(f"pp_{canvas_name_base}", "", 1000, 700)
        canvas_pp.SetLogx()
        canvas_pp.SetLeftMargin(0.12)
        canvas_pp.SetRightMargin(0.05)
        canvas_pp.SetTopMargin(0.08)
        canvas_pp.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pp_graph.Draw("PE SAME")
        
        legend_pp = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_pp.SetFillStyle(0)
        legend_pp.SetBorderSize(0)
        legend_pp.SetTextSize(0.035)
        legend_pp.SetTextFont(42)
        legend_pp.AddEntry(pp_graph, "EEC_{j,aug} [p+p]", "p")
        legend_pp.Draw()
        
        zero_line_pp = zero_line.Clone()
        zero_line_pp.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_pp.Write()
        
        output_file.cd("markers_only_plots")
        canvas_markers = ROOT.TCanvas(f"markers_{canvas_name_base}", "", 1000, 700)
        canvas_markers.SetLogx()
        canvas_markers.SetLeftMargin(0.12)
        canvas_markers.SetRightMargin(0.05)
        canvas_markers.SetTopMargin(0.08)
        canvas_markers.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_graph.Draw("PE SAME")
        pp_graph.Draw("PE SAME")
        
        legend_markers = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_markers.SetFillStyle(0)
        legend_markers.SetBorderSize(0)
        legend_markers.SetTextSize(0.035)
        legend_markers.SetTextFont(42)
        legend_markers.SetHeader("EEC of Charged Hadrons")
        legend_markers.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend_markers.AddEntry(pp_graph, "EEC_{j,aug} [p+p]", "p")
        legend_markers.Draw()
        
        zero_line_markers = zero_line.Clone()
        zero_line_markers.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_markers.Write()
        
        output_file.cd("pbpb_markers_pp_dashed")
        canvas_pbpb_pp_dashed = ROOT.TCanvas(f"pbpb_pp_dashed_{canvas_name_base}", "", 1000, 700)
        canvas_pbpb_pp_dashed.SetLogx()
        canvas_pbpb_pp_dashed.SetLeftMargin(0.12)
        canvas_pbpb_pp_dashed.SetRightMargin(0.05)
        canvas_pbpb_pp_dashed.SetTopMargin(0.08)
        canvas_pbpb_pp_dashed.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_graph.Draw("PE SAME")
        pp_hadron_graph.Draw("L SAME")
        pp_hadron_graph.Draw("PE SAME")
        
        legend_pbpb_pp_dashed = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_pbpb_pp_dashed.SetFillStyle(0)
        legend_pbpb_pp_dashed.SetBorderSize(0)
        legend_pbpb_pp_dashed.SetTextSize(0.035)
        legend_pbpb_pp_dashed.SetTextFont(42)
        legend_pbpb_pp_dashed.SetHeader("EEC of Charged Hadrons")
        legend_pbpb_pp_dashed.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend_pbpb_pp_dashed.AddEntry(pp_hadron_graph, "EEC_{j,orij} [p+p]", "l")
        legend_pbpb_pp_dashed.Draw()
        
        zero_line_pbpb_pp_dashed = zero_line.Clone()
        zero_line_pbpb_pp_dashed.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_pbpb_pp_dashed.Write()
        
        output_file.cd("pbpb_markers_pbpb_dashed")
        canvas_pbpb_pbpb_dashed = ROOT.TCanvas(f"pbpb_pbpb_dashed_{canvas_name_base}", "", 1000, 700)
        canvas_pbpb_pbpb_dashed.SetLogx()
        canvas_pbpb_pbpb_dashed.SetLeftMargin(0.12)
        canvas_pbpb_pbpb_dashed.SetRightMargin(0.05)
        canvas_pbpb_pbpb_dashed.SetTopMargin(0.08)
        canvas_pbpb_pbpb_dashed.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_graph.Draw("PE SAME")
        pbpb_newcon_graph.Draw("L SAME")
        pbpb_newcon_graph.Draw("PE SAME")
        
        legend_pbpb_pbpb_dashed = ROOT.TLegend(0.15, 0.75, 0.45, 0.92)
        legend_pbpb_pbpb_dashed.SetFillStyle(0)
        legend_pbpb_pbpb_dashed.SetBorderSize(0)
        legend_pbpb_pbpb_dashed.SetTextSize(0.035)
        legend_pbpb_pbpb_dashed.SetTextFont(42)
        legend_pbpb_pbpb_dashed.SetHeader("EEC of Charged Hadrons")
        legend_pbpb_pbpb_dashed.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend_pbpb_pbpb_dashed.AddEntry(pbpb_newcon_graph, "EEC_{j,orij} [Pb+Pb]", "l")
        legend_pbpb_pbpb_dashed.Draw()
        
        zero_line_pbpb_pbpb_dashed = zero_line.Clone()
        zero_line_pbpb_pbpb_dashed.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_pbpb_pbpb_dashed.Write()
        
        output_file.cd("pbpb_markers_both_dashed")
        canvas_both_dashed = ROOT.TCanvas(f"pbpb_both_dashed_{canvas_name_base}", "", 1000, 700)
        canvas_both_dashed.SetLogx()
        canvas_both_dashed.SetLeftMargin(0.12)
        canvas_both_dashed.SetRightMargin(0.05)
        canvas_both_dashed.SetTopMargin(0.08)
        canvas_both_dashed.SetBottomMargin(0.12)
        
        pbpb_hist.Draw("HIST")
        pbpb_graph.Draw("PE SAME")
        pbpb_newcon_graph.Draw("L SAME")
        pbpb_newcon_graph.Draw("PE SAME")
        pp_hadron_graph.Draw("L SAME")
        pp_hadron_graph.Draw("PE SAME")
        
        legend_both_dashed = ROOT.TLegend(0.15, 0.70, 0.45, 0.92)
        legend_both_dashed.SetFillStyle(0)
        legend_both_dashed.SetBorderSize(0)
        legend_both_dashed.SetTextSize(0.035)
        legend_both_dashed.SetTextFont(42)
        legend_both_dashed.SetHeader("EEC of Charged Hadrons")
        legend_both_dashed.AddEntry(pbpb_graph, "EEC_{j,aug} [Pb+Pb]", "p")
        legend_both_dashed.AddEntry(pbpb_newcon_graph, "EEC_{j,orij} [Pb+Pb]", "l")
        legend_both_dashed.AddEntry(pp_hadron_graph, "EEC_{j,orij} [p+p]", "l")
        legend_both_dashed.Draw()
        
        zero_line_both_dashed = zero_line.Clone()
        zero_line_both_dashed.Draw("same")
        
        draw_info_text(0.55, 0.85)
        
        canvas_both_dashed.Write()
        
        plots_created += 1
    
    return plots_created

def process_data(rebin_factor=8):
    input_file = ROOT.TFile.Open("/home/EEC_paper_macros/EEC_embed_mb_aug_test.root", "READ")
    output_file = ROOT.TFile.Open("/home/EEC_paper_macros/EEC_embed_mb_aug_test_opp.root", "RECREATE")
    
    print("=== DEBUG: Available histograms in input file ===")
    input_file.ls()
    print("=== END DEBUG ===")

    pbpb_jet_counts = None
    pp_jet_counts = None

    pbpb_jet_counts = input_file.Get("JetCounts/pbpb_jet_counts")
    pp_jet_counts = input_file.Get("JetCounts/pp_jet_counts")

    print(f"First attempt - PbPb jet counts: {pbpb_jet_counts}")
    print(f"First attempt - PP jet counts: {pp_jet_counts}")

    if not pbpb_jet_counts or not pp_jet_counts:
        pbpb_jet_counts = input_file.Get("JetCountsandFallBack/pbpb_jet_counts")
        pp_jet_counts = input_file.Get("JetCountsandFallBack/pp_jet_counts")
        print(f"Fallback attempt - PbPb jet counts: {pbpb_jet_counts}")
        print(f"Fallback attempt - PP jet counts: {pp_jet_counts}")

    if not pbpb_jet_counts or not pp_jet_counts:
        print("Error: Could not find jet counts in either location")
        input_file.ls()
        return

    pbpb_n_jets = pbpb_jet_counts.GetBinContent(1)
    pp_n_jets = pp_jet_counts.GetBinContent(1)

    print(f"PbPb number of jets: {pbpb_n_jets}")
    print(f"PP number of jets: {pp_n_jets}")
    pbpb_jet_counts_pt = {}
    pp_jet_counts_pt = {}

    jetpt_ranges_for_counts = ["jetpt0to500"]

    jetpt_to_bin = {
        "jetpt0to500": 1,
    }

    for jetpt in jetpt_ranges_for_counts:
        bin_number = jetpt_to_bin[jetpt]
        pbpb_jet_counts_pt[jetpt] = pbpb_jet_counts.GetBinContent(bin_number)
        pp_jet_counts_pt[jetpt] = pp_jet_counts.GetBinContent(bin_number)
        print(f"PbPb {jetpt} jet count (bin {bin_number}): {pbpb_jet_counts_pt[jetpt]}")
        print(f"PP {jetpt} jet count (bin {bin_number}): {pp_jet_counts_pt[jetpt]}")
        
    collision_types = ["pbpb", "pp"]
    directories = ["signal", "sm1", "m1m1", "m1m2", "spec_m1"]
    n_values = ["n0", "n1", "n2"]
    jetpt_ranges = ["jetpt0to500"]
    pch_values = ["pch0.0", "pch1.0", "pch2.0", "pch3.0"]
    
    pbpb_dirs = ["signal", "sm1", "m1m1", "m1m2", "spec_m1", "newcon_cone"]
    pp_dirs = ["signal", "sm1", "m1m1", "m1m2", "hadron_cone"]
    
    pbpb_results = {}
    pp_results = {}
    pbpb_newcon_cone_processed = {}
    pp_hadron_cone_processed = {}
    
    for n in n_values:
        for jetpt in jetpt_ranges:
            for pch in pch_values:
                
                pbpb_hists = []
                pp_hists = []
                
                for dir_name in pbpb_dirs:
                    if dir_name == "newcon_cone":
                        hist_name = f"pbpb_{dir_name}_eec_{n}_{jetpt}_{pch}"
                    else:
                        hist_name = f"pbpb_{dir_name}_eec_{n}_{jetpt}_{pch}"
                    path = f"PbPb/{dir_name}/{hist_name}"
                    hist = input_file.Get(path)
                    if hist:
                        cloned_hist = hist.Clone(f"{hist_name}_raw")
                        
                        cloned_hist.SetDirectory(0)
                        if rebin_factor > 1:
                            cloned_hist.Rebin(rebin_factor)
                        cloned_hist.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                        pbpb_hists.append(cloned_hist)
                
                for i, dir_name in enumerate(pp_dirs):
                    if dir_name == "hadron_cone":
                        hist_name = f"pp_{dir_name}_eec_{n}_{jetpt}_{pch}"
                    else:
                        hist_name = f"pp_{dir_name}_eec_{n}_{jetpt}_{pch}"
                    path = f"PP/{dir_name}/{hist_name}"
                    hist = input_file.Get(path)
                    if hist:
                        cloned_hist = hist.Clone(f"{hist_name}_raw")
                        cloned_hist.SetDirectory(0)
                        if rebin_factor > 1:
                            cloned_hist.Rebin(rebin_factor)
                        cloned_hist.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                        pp_hists.append(cloned_hist)
                
                pbpb_cone_hists = []
                pp_cone_hists = []
                
                if len(pbpb_hists) > 5:  
                    pbpb_cone_hists.append(pbpb_hists[5])
                    
                    pbpb_cone_normalized = pbpb_hists[5].Clone()
                    normalize_by_jets(pbpb_cone_normalized, pbpb_jet_counts_pt[jetpt])
                    normalize_by_rel_bin_width(pbpb_cone_normalized)
                    pbpb_newcon_cone_processed[f"pbpb_newcon_cone_eec_{n}_{jetpt}_{pch}"] = pbpb_cone_normalized
                if len(pp_hists) > 4:  
                    pp_cone_hists.append(pp_hists[4])
                    
                    pp_cone_normalized = pp_hists[4].Clone()
                    normalize_by_jets(pp_cone_normalized, pp_jet_counts_pt[jetpt])
                    normalize_by_rel_bin_width(pp_cone_normalized)
                    pp_hadron_cone_processed[f"pp_hadron_cone_eec_{n}_{jetpt}_{pch}"] = pp_cone_normalized
                    
                if len(pbpb_hists) >= 4:
                    s = pbpb_hists[0]
                    sm1 = pbpb_hists[1]
                    m1m1 = pbpb_hists[2]
                    m1m2 = pbpb_hists[3]
                    
                    subtracted_raw = subtract_histograms(s, sm1, m1m2, m1m1, f"pbpb_subtracted_raw_{n}_{jetpt}_{pch}")
                    subtracted_raw.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    subtracted_jet_norm = subtracted_raw.Clone(f"pbpb_subtracted_jet_norm_{n}_{jetpt}_{pch}")
                    normalize_by_jets(subtracted_jet_norm, pbpb_jet_counts_pt[jetpt])
                    subtracted_jet_norm.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    subtracted_jet_norm_rel_binwidth = subtracted_jet_norm.Clone(f"pbpb_subtracted_jet_norm_rel_binwidth_{n}_{jetpt}_{pch}")
                    normalize_by_rel_bin_width(subtracted_jet_norm_rel_binwidth)
                    subtracted_jet_norm_rel_binwidth.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    clone = subtracted_jet_norm_rel_binwidth.Clone()
                    clone.SetDirectory(0)
                    pbpb_results[f"subtracted_jet_norm_rel_binwidth_{n}_{jetpt}_{pch}"] = clone
                    
                if len(pp_hists) >= 4:
                    s = pp_hists[0]
                    sm1 = pp_hists[1]
                    m1m1 = pp_hists[2]
                    m1m2 = pp_hists[3]
                    
                    subtracted_raw = subtract_histograms(s, sm1, m1m2, m1m1, f"pp_subtracted_raw_{n}_{jetpt}_{pch}")
                    subtracted_raw.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    subtracted_jet_norm = subtracted_raw.Clone(f"pp_subtracted_jet_norm_{n}_{jetpt}_{pch}")
                    normalize_by_jets(subtracted_jet_norm, pp_jet_counts_pt[jetpt])
                    subtracted_jet_norm.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    subtracted_jet_norm_rel_binwidth = subtracted_jet_norm.Clone(f"pp_subtracted_jet_norm_rel_binwidth_{n}_{jetpt}_{pch}")
                    normalize_by_rel_bin_width(subtracted_jet_norm_rel_binwidth)
                    subtracted_jet_norm_rel_binwidth.GetXaxis().SetTitle("|r_{i}-r_{j}|")
                    
                    pp_results[f"subtracted_jet_norm_rel_binwidth_{n}_{jetpt}_{pch}"] = subtracted_jet_norm_rel_binwidth.Clone()

    create_combined_comparison_plots_with_variations(pbpb_results, pp_results, pbpb_newcon_cone_processed, pp_hadron_cone_processed, output_file)
    
    output_file.Close()
    input_file.Close()

if __name__ == "__main__":
    rebin_factor = 2
    process_data(rebin_factor)

## Figure captions

**Fig. 1.** CSBM structure gain. Left: accuracy of Ephris, its no-edge control, the MLP, and GraphSAGE against homophily h at s = 0.5 (C = 3, high budget). Right: structure gain against the discriminant |C h - 1|/(C - 1) for C in {2, 3, 5}. Source: `outputs/e2_synthetic.json`, `outputs/e2c_c2.json`, `outputs/e2c_c5.json`; `outputs/figures/fig2_v2_csbm.pdf`.

**Fig. 2.** Finite-context phase diagram at C = 7, s = 0.5. Left: observed structure gain of Ephris over its no-edge control (pp) on the (h, k) grid. Right: reference prediction Delta_ref(alpha, k) of Proposition 3 with no free parameter. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`; `outputs/figures/fig7_v3_phase.pdf`.

**Fig. 3.** Left: reference prediction against observed structure gain for the 200 cells of the CSBM grid, with marker size increasing in k and one marker shape per C. Right: in-context efficiency gap A_C(m_feat(k)) - acc(no-edge) against k for each C. Source: `outputs/e11_csbm_grid.json`, `outputs/e11_theory_v3.json`; `outputs/figures/fig8_v3_efficiency.pdf`.

**Fig. 4.** Clean accuracy on seven public graphs under high and low label budgets (mean over five seeds; hardened baseline protocol) for Ephris and the strongest hardened baselines (MLP, H2GCN, GPRGNN, GraphSAGE, APPNP); the full set of eight baselines is in Table 6. Source: `outputs/e1_baselines.json`, `outputs/e6_hardened_baselines.json`, `outputs/e7_new_graphs.json`; `outputs/figures/fig1_v2_baselines.pdf`.

**Fig. 5.** Homophily sweeps on the five core graphs (common target grid h in {0.7, 0.5, 0.3, 0.2}): accuracy of Ephris, GraphSAGE, GCN, and the MLP control. Source: `outputs/e3_shift.json`; `outputs/figures/fig3_v2_homophily.pdf`.

**Fig. 6.** Mean OOD gap by shift family for Ephris and the baselines (four core graphs, hardened baselines for GraphSAGE, APPNP, GPRGNN, H2GCN, and MLP). Source: `outputs/e3_shift.json`, `outputs/e6b_shift_baselines.json`; `outputs/figures/fig4_v2_shift_families.pdf`.

**Fig. 7.** Normalization control for feature noise on Cora: GCN, GraphSAGE, and MLP under L1, L2, z-score, and PCA-128 input normalization, with Ephris and GILT for reference. Source: `outputs/e3c_noise_control.json`; `outputs/figures/fig5_v2_noise_control.pdf`.

**Fig. 8.** Training-free correction. Left: Cora low-budget accuracy at k = 3 and k = 5 for Ephris, the matched control Ephris-75, F2, F2R, and F2R-CV (three seeds). Right: distribution of F3's relative ECE change against the matched control across shifted cells. Source: `outputs/e4_fixes.json`, `outputs/e8_f2r.json`, `outputs/e8b_f2rcv.json`; `outputs/figures/fig6_v2_fixes.pdf`.

**Fig. 9.** Plug-in fusion versus the grid rule. Left: closed-form weight lambda_hat* (Brier) against the grid weight lambda_cv selected by F2R-CV for all 48 budget cells (six graphs, k in {3, 5}, five seeds), with the diagonal dashed; the two weights agree with Spearman 0.865. Right: accuracy on the six citation-graph budget cells (Cora, Citeseer, PubMed at k = 3 and k = 5, five seeds) for Ephris, F2R-CV, and the plug-in rule. Source: `outputs/e12_plugin_fusion.json`, `outputs/e12_stats.json`; `outputs/figures/fig9_v3_fusion.pdf`.

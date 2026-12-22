"""Generate LaTeX tables, figure PDFs and numerical summaries from saved outputs.

Run scripts/collect_results.py first. The default output is manuscript_assets/.
"""
import os, glob, pickle, textwrap
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse
from ru_shap.inference import cv_bias_aware, robustness_value, unpack
from ru_shap.experiment_utils import repo_root

_ap = argparse.ArgumentParser(description="Generate the paper's tables, number macros and figures.")
_ap.add_argument("--results", default=os.path.join(repo_root(), "results"))
_ap.add_argument("--out", default=os.path.join(repo_root(), "manuscript_assets"))
_args = _ap.parse_args()
P4 = P5 = _args.results
HERE = _args.results
MS = _args.out
TAB, FIG = os.path.join(MS, "tables"), os.path.join(MS, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)
Z = norm.ppf(0.975)

# Fixed colors by estimator.
COL = {"RU-v4a": "#257de0", "RU-FC": "#f47230", "Classical-EM": "#7a7a7a", "TSGS": "#00b894", "DI": "#6a4ce2",
       "cellMCD": "#ec4647", "cellMCD_a0.5": "#ee7fac", "MCD": "#f2a600", "Pairwise-Spearman": "#008a17", "RU-v3": "#9c9c9c"}
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.edgecolor": "#666666",
                     "axes.linewidth": 0.6, "xtick.color": "#444444", "ytick.color": "#444444", "lines.linewidth": 1.2,
                     "legend.frameon": False, "pdf.fonttype": 42, "axes.axisbelow": True})

NUM, AUDIT = {}, []


DIG = dict(zip("0123456789", ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]))


def num(name, value, fmt, source, how):
    name = "".join(DIG.get(ch, ch) for ch in name if ch.isalnum())
    s = fmt.format(value) if not isinstance(value, str) else value
    NUM[name] = s
    AUDIT.append(dict(macro=name, value=s, raw=value if not isinstance(value, str) else "", source=source, computation=how))
    return s


def tex_table(df, path, caption, label, colfmt=None, note=None, size="\\small"):
    colfmt = colfmt or "l" + "r" * (df.shape[1])
    df = df.copy()
    if df.index.nlevels == 1 and df.index.name:
        df.columns.name = df.index.name; df.index.name = None
    body = df.to_latex(escape=False, index=True, column_format=colfmt, na_rep="--")
    body = body.replace("\\toprule", "\\toprule").replace("\\begin{tabular}", "\\begin{tabular}")
    s = (f"\\begin{{table}}[!htbp]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
         + "\\begin{adjustbox}{max width=\\linewidth}\n" + body + "\\end{adjustbox}\n")
    if note:
        s += f"\\par\\smallskip\\begin{{minipage}}{{0.95\\linewidth}}\\footnotesize {note}\\end{{minipage}}\n"
    s += "\\end{table}\n"
    open(os.path.join(TAB, path), "w").write(s)


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%")


WINE_DONE = False


def _have(*patterns):
    ok = all(glob.glob(os.path.join(P4, q)) for q in patterns)
    if not ok:
        print("skipping section: missing", ", ".join(patterns))
    return ok


# 1. variance bias and estimator selection
if _have("fc_select_popbias.csv", "fc_select_dev.csv"):
    try:
        pb = pd.read_csv(f"{P4}/fc_select_popbias.csv")
        pbt = pb.groupby(["method", "miss"]).var_relbias.agg(["mean", "std", "count"]).reset_index()
        for _, r in pbt.iterrows():
            tag = {"v4a": "Vfoura", "FC(.05,.01)": "FCa", "FC(.05,.001)": "FCb", "FC(.01,.001)": "FCc"}[r.method]
            num(f"PopVarBias{tag}{'Complete' if r.miss == 0 else 'Mcar'}", 100 * r["mean"], "{:+.1f}\\%",
                "results/fc_select_popbias.csv", f"mean var_relbias over {int(r['count'])} reps, method={r.method}, miss={r.miss}")
        dev = pd.read_csv(f"{P4}/fc_select_dev.csv")
        L = np.log(dev.pivot_table(index=["scenario", "rep"], columns="method", values="rmse"))
        rel = L.sub(L["v4a"], axis=0).groupby(level=0).mean()
        cont = rel.drop(index="clean_p6_n1000")
        selrows = []
        for m in ["FC(.05,.01)", "FC(.05,.001)", "FC(.01,.001)"]:
            tag = {"FC(.05,.01)": "FCa", "FC(.05,.001)": "FCb", "FC(.01,.001)": "FCc"}[m]
            num(f"Sel{tag}Mean", cont[m].mean(), "{:.3f}", "results/fc_select_dev.csv", f"mean over contaminated calibration scenarios of mean log RMSE ratio {m}/v4a")
            num(f"Sel{tag}Worst", cont[m].max(), "{:.3f}", "results/fc_select_dev.csv", f"max over contaminated calibration scenarios, {m}")
            selrows.append({"Candidate": m, "Mean log-ratio": f"{cont[m].mean():.3f}", "Worst log-ratio": f"{cont[m].max():.3f}",
                            "Var. bias (complete)": f"{100*pbt[(pbt.method==m)&(pbt.miss==0)]['mean'].iloc[0]:+.1f}\\%",
                            "Var. bias (MCAR 20\\%)": f"{100*pbt[(pbt.method==m)&(pbt.miss>0)]['mean'].iloc[0]:+.1f}\\%",
                            "Qualifies": "yes" if (cont[m].mean() <= .05 and cont[m].max() <= .10) else "no"})
        selrows.append({"Candidate": "v4a (retained)", "Mean log-ratio": "0", "Worst log-ratio": "0",
                        "Var. bias (complete)": f"{100*pbt[(pbt.method=='v4a')&(pbt.miss==0)]['mean'].iloc[0]:+.1f}\\%",
                        "Var. bias (MCAR 20\\%)": f"{100*pbt[(pbt.method=='v4a')&(pbt.miss>0)]['mean'].iloc[0]:+.1f}\\%", "Qualifies": "--"})
        tex_table(pd.DataFrame(selrows).set_index("Candidate"), "tab_selection.tex",
                  "Prespecified selection between v4a and the consistency-corrected FC candidates. Log RMSE ratios versus v4a "
                  "on the contaminated calibration scenarios (15 replications each); estimated variance bias at $n=6000$ (3 replications).",
                  "tab:selection", "lrrrrr",
                  "Rule (fixed before calibration): an FC candidate qualifies if its mean log-ratio is $\\le 0.05$ and its worst "
                  "log-ratio is $\\le 0.10$; among qualifying candidates the smallest clean variance bias is chosen; otherwise v4a is retained.")
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 2. clean evaluation
if _have("clean_eval/*.pkl"):
    try:
        rows = []
        for f in glob.glob(f"{P4}/clean_eval/*.pkl"):
            r = pickle.load(open(f, "rb"))
            mu0, S0 = unpack(r["theta0"], 5)
            for est, v in r["res"].items():
                mu, S = unpack(v["theta"], 5)
                d = np.sqrt(np.diag(S)); Rm = S / np.outer(d, d); iu = np.triu_indices(5, 1)
                for k, ph in v["phi"].items():
                    rows.append(dict(setting=r["setting"], rep=r["rep"], est=est, func=k, mu_bias=np.mean(mu - mu0),
                                     var_relbias=np.mean(np.diag(S) / np.diag(S0) - 1), corr_bias=np.mean(Rm[iu] - S0[iu]),
                                     err=ph - r["truth"][k], se=None if v["se"] is None else v["se"][k]))
        ce = pd.DataFrame(rows)
        out = []
        for (s, est), b in ce.groupby(["setting", "est"]):
            lin = b[b.func == "linear"]; El = np.vstack(lin.err.values); E = np.vstack(b.err.values)
            R_ = len(lin)
            o = dict(setting=s, est=est, reps=R_, absbias_sd=np.mean(np.abs(El.mean(0)) / El.std(0, ddof=1)),
                     rmse=np.sqrt(np.mean(E ** 2)), var_relbias=lin.var_relbias.mean(), var_se=lin.var_relbias.std(ddof=1) / np.sqrt(R_),
                     mu_bias=lin.mu_bias.mean(), mu_se=lin.mu_bias.std(ddof=1) / np.sqrt(R_), corr_bias=lin.corr_bias.mean())
            if b.se.iloc[0] is not None:
                SE = np.vstack(b.se.values); cov = (np.abs(E) <= Z * SE).mean(1)
                o["cov"] = cov.mean(); o["cov_se"] = cov.std(ddof=1) / np.sqrt(len(cov))
                o["sdse"] = np.median(np.vstack([np.vstack(g.err.values).std(0, ddof=1) / np.vstack(g.se.values).mean(0) for _, g in b.groupby("func")]))
            out.append(o)
        cs = pd.DataFrame(out)
        ns = [250, 500, 1000, 2000, 5000]
        trend = cs[cs.setting.str.contains("_ar0.5_mcar10")].copy(); trend["n"] = trend.setting.str.extract(r"n(\d+)_").astype(int)
        for n_ in ns:
            for est, tag in [("v4a", "Vfoura"), ("FC", "FC"), ("classical", "Cl")]:
                r = trend[(trend.n == n_) & (trend.est == est)].iloc[0]
                w = {250: "a", 500: "b", 1000: "c", 2000: "d", 5000: "e"}[n_]
                num(f"Clean{tag}AbsBias{w.upper()}", r.absbias_sd, "{:.3f}", "results/clean_eval/*.pkl", f"mean |MC bias|/MC sd, linear f, n={n_}, {est}")
                num(f"Clean{tag}Rmse{w.upper()}", r.rmse, "{:.3f}", "results/clean_eval/*.pkl", f"attribution RMSE pooled over f, n={n_}, {est}")
                if est != "FC":
                    num(f"Clean{tag}Cov{w.upper()}", r["cov"], "{:.3f}", "results/clean_eval/*.pkl", f"95% sandwich coverage, n={n_}, {est}")
        tt = []
        for n_ in ns:
            g = trend[trend.n == n_].set_index("est")
            tt.append({"$n$": n_, "reps": int(g.loc["v4a", "reps"]),
                       "$|b|/$sd v4a": f"{g.loc['v4a','absbias_sd']:.3f}", "$|b|/$sd FC": f"{g.loc['FC','absbias_sd']:.3f}",
                       "$|b|/$sd ML": f"{g.loc['classical','absbias_sd']:.3f}",
                       "v4a RMSE": f"{g.loc['v4a','rmse']:.3f}", "FC RMSE": f"{g.loc['FC','rmse']:.3f}", "ML RMSE": f"{g.loc['classical','rmse']:.3f}",
                       "v4a cov.": f"{g.loc['v4a','cov']:.3f} ({g.loc['v4a','cov_se']:.3f})", "ML cov.": f"{g.loc['classical','cov']:.3f} ({g.loc['classical','cov_se']:.3f})"})
        tex_table(pd.DataFrame(tt).set_index("$n$"), "tab_clean_n.tex",
                  "Clean Gaussian data (AR(1) $\\rho=0.5$, $p=5$, MCAR 10\\%): attribution bias relative to Monte Carlo sd (linear $f$), attribution RMSE "
                  "(pooled over the linear and nonlinear test functions) and coverage of nominal 95\\% variance-only intervals (Monte Carlo s.e.). FC has no implemented SE.",
                  "tab:clean_n", "rrrrrrrrrr", size="\\footnotesize")
        # structure table (supplement)
        st = cs[cs.setting.str.startswith("n1000_") & ~cs.setting.str.contains("_ar0.5_")].copy()
        st["structure"] = st.setting.str.split("_").str[1]; st["missing"] = st.setting.str.split("_").str[2]
        st_rows = []
        for (sname, mname), g in st.groupby(["structure", "missing"]):
            g = g.set_index("est")
            st_rows.append({"Structure": esc(sname), "Missingness": esc(mname),
                            "v4a var. bias": f"{g.loc['v4a','var_relbias']:+.3f}", "FC var. bias": f"{g.loc['FC','var_relbias']:+.3f}",
                            "v4a $\\mu$ bias": f"{g.loc['v4a','mu_bias']:+.3f}", "ML $\\mu$ bias": f"{g.loc['classical','mu_bias']:+.3f}",
                            "v4a $|$b$|$/sd": f"{g.loc['v4a','absbias_sd']:.2f}", "FC $|$b$|$/sd": f"{g.loc['FC','absbias_sd']:.2f}",
                            "v4a cov.": f"{g.loc['v4a','cov']:.3f}", "ML cov.": f"{g.loc['classical','cov']:.3f}"})
        st_df = pd.DataFrame(st_rows).set_index(["Structure", "Missingness"])
        tex_table(st_df, "tabS_clean_structure.tex", "Clean-data evaluation across dependence structures and missingness mechanisms ($n=1000$, $p=5$, 40 replications). "
                  "Variance bias is the mean relative bias of the diagonal of $\\hat\\Sigma$; $\\mu$ bias is the mean location bias.", "tab:S_clean_structure", "llrrrrrrrr", size="\\footnotesize")
        lin_ = ce[(ce.func == "linear") & ~ce.setting.str.contains("mar")].pivot_table(index=["setting", "rep"], columns="est", values="mu_bias")
        dmu = (lin_["v4a"] - lin_["classical"])
        num("LocPairedDiffMax", dmu.groupby(level=0).mean().abs().max(), "{:.4f}", "results/clean_eval/*.pkl",
            "max over MCAR/complete settings of |mean paired difference| in location bias, v4a minus ML")
        num("LocPairedDiffSE", (dmu.groupby(level=0).std() / np.sqrt(dmu.groupby(level=0).size())).max(), "{:.4f}", "results/clean_eval/*.pkl",
            "max over settings of MC s.e. of that paired difference")
        mar = st[st.missing == "mar20"]
        num("MarMuBiasWorst", mar[mar.est == "v4a"].mu_bias.min(), "{:.3f}", "results/clean_eval/*.pkl", "most negative mean location bias of v4a under MAR 20% (n=1000)")
        num("MarCovLo", mar[mar.est == "v4a"]["cov"].min(), "{:.2f}", "results/clean_eval/*.pkl", "min v4a coverage under MAR 20%")
        num("MarCovHi", mar[mar.est == "v4a"]["cov"].max(), "{:.2f}", "results/clean_eval/*.pkl", "max v4a coverage under MAR 20%")
        num("CleanSdSeVfouraE", trend[(trend.n == 5000) & (trend.est == "v4a")].sdse.iloc[0], "{:.2f}", "results/clean_eval/*.pkl", "median MC sd / mean SE for v4a at n=5000")

        # figure: clean bias and coverage vs n
        fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.3))
        for est, lab in [("v4a", "RU-v4a"), ("FC", "RU-FC"), ("classical", "Classical-EM")]:
            g = trend[trend.est == est].sort_values("n")
            ax[0].plot(g.n, g.absbias_sd, marker="o", ms=3.5, color=COL[lab], label=lab)
            if est != "FC":
                ax[1].errorbar(g.n, g["cov"], yerr=1.96 * g.cov_se, marker="o", ms=3.5, color=COL[lab], label=lab, capsize=2, lw=1.2)
        ax[0].set_xscale("log"); ax[1].set_xscale("log")
        ax[0].set_xlabel("$n$"); ax[0].set_ylabel("$|$bias$|$ / sd (linear $f$)"); ax[0].legend(fontsize=7)
        ax[1].axhline(0.95, color="#444444", lw=0.8, ls="--"); ax[1].set_xlabel("$n$"); ax[1].set_ylabel("coverage of 95% variance-only CI")
        ax[1].legend(fontsize=7, loc="lower left")
        for a in ax:
            a.set_xticks(ns, [str(x) for x in ns]); a.minorticks_off()
        fig.tight_layout(); fig.savefig(f"{FIG}/fig_clean_n.pdf"); plt.close(fig)
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 3. intervals
if _have("interval_val_attr_level.csv.gz"):
    try:
        d = pd.read_csv(f"{P4}/interval_val_attr_level.csv.gz")
        SETN = {"I1_clean_n500": "I1 clean", "I2_cellpos_g3_e05_n1000": "I2 cell+", "I3_cellsym_g4_e10_n500_block": "I3 cell$\\pm$",
                "I4_rowwise_g3_e10_n500": "I4 row", "I5_mixed_g4_e10_n1000_mar20": "I5 mixed/MAR", "I6_clustered_g4_e08_n500": "I6 clustered"}
        IV = [("V4a variance-only (two-step)", "variance-only"), ("SI eps_bar=0 (clean-model bias only)", "SI($\\bar\\varepsilon=0$)"),
              ("SI union eps_bar=0.05", "SI($0.05$)"), ("SI union eps_bar=0.10", "SI($0.10$)"), ("SI union eps_bar=0.20", "SI($0.20$)"),
              ("SI known eps, matched family", "SI(known $\\varepsilon$)"), ("Oracle bias-aware", "oracle BA"), ("Classical ML sandwich", "classical ML")]
        covtab, widtab, worst = {}, {}, {}
        for s, b in d.groupby("setting"):
            covtab[SETN[s]] = {lab: b.groupby("rep")[f"cov|{nm}"].mean().mean() for nm, lab in IV}
            widtab[SETN[s]] = {lab: b[f"wid|{nm}"].median() for nm, lab in IV}
            worst[SETN[s]] = {lab: b.groupby(["feature", "func"])[f"cov|{nm}"].mean().min() for nm, lab in IV}
        cov_df, wid_df, wor_df = pd.DataFrame(covtab), pd.DataFrame(widtab), pd.DataFrame(worst)
        order = list(SETN.values())
        comb = pd.DataFrame({c: [f"{cov_df.loc[i, c]:.3f} / {wid_df.loc[i, c]:.2f}" for i in cov_df.index] for c in order}, index=cov_df.index)
        comb.index.name = "Interval"
        tex_table(comb, "tab_intervals.tex",
                  "Coverage / median width of intervals for $\\varphi_j(x;\\theta_0)$ (v4a, 25 replications per setting, 5 features $\\times$ 2 test functions "
                  "$\\times$ 10 evaluation points). SI($\\bar\\varepsilon$): contamination-aware sensitivity interval with the union family; "
                  "oracle BA uses the Monte Carlo bias and sd and is not feasible in practice.",
                  "tab:intervals", "l" + "c" * 6, size="\\scriptsize")
        for s in order:
            tg = {"I1 clean": "A", "I2 cell+": "B", "I3 cell$\\pm$": "C", "I4 row": "D", "I5 mixed/MAR": "E", "I6 clustered": "F"}[s]
            for nm, lab in IV:
                key = {"variance-only": "Var", "SI($\\bar\\varepsilon=0$)": "SIzero", "SI($0.05$)": "SIa", "SI($0.10$)": "SIb", "SI($0.20$)": "SIc",
                       "SI(known $\\varepsilon$)": "SIknown", "oracle BA": "Oracle", "classical ML": "Classical"}[lab]
                num(f"Cov{key}{tg}", cov_df.loc[lab, s], "{:.3f}", "results/interval_val_attr_level.csv.gz", f"mean over reps of coverage, {lab}, {s}")
                num(f"Wid{key}{tg}", wid_df.loc[lab, s], "{:.2f}", "results/interval_val_attr_level.csv.gz", f"median width, {lab}, {s}")
        wr = wid_df.loc["SI($0.10$)"] / wid_df.loc["oracle BA"]
        num("OracleWidthRatioMin", wr.min(), "{:.1f}", "results/interval_val_attr_level.csv.gz", "min over settings of median width SI(.10)/oracle")
        num("OracleWidthRatioMax", wr.max(), "{:.1f}", "results/interval_val_attr_level.csv.gz", "max over settings of median width SI(.10)/oracle")
        num("WorstSIbMin", wor_df.loc["SI($0.10$)"].min(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "min over settings of worst feature x function coverage, SI(0.10)")
        num("WorstVarMin", wor_df.loc["variance-only"].min(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "min over settings worst coverage, variance-only")
        inst = d.groupby(["setting", "rep"]).apply(lambda b: (b.se / b.se.median()).max() > 10).groupby(level=0).mean()
        num("SeInstabMax", inst.max(), "{:.2f}", "results/interval_val_attr_level.csv.gz", "max over settings of fraction of reps with an SE > 10x replication median")
        # family misspecification (supplement)
        fam = {}
        for s, b in d.groupby("setting"):
            fam[SETN[s]] = {f"{f_} {e}": b.groupby("rep")[f"cov|SI {f_} eps_bar={e}"].mean().mean()
                            for e in ("0.05", "0.10", "0.20") for f_ in ("union", "cell-only", "row-only")}
        fam_df = pd.DataFrame(fam)[order].round(3)
        single05 = pd.DataFrame(fam)[order].loc[["cell-only 0.05", "row-only 0.05"]]
        num("SingleFamMin", single05.values.min(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "min coverage of single-family SI at eps_bar=.05 over settings")
        num("SingleFamMax", single05.values.max(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "max coverage of single-family SI at eps_bar=.05"); fam_df.index.name = "Family, $\\bar\\varepsilon$"
        tex_table(fam_df.map(lambda v: f"{v:.3f}"), "tabS_family.tex", "Coverage under family and bound misspecification: SIs built from the cell-only, row-only and union families "
                  "at three bounds, evaluated in all six settings.", "tab:S_family", "l" + "c" * 6, size="\\footnotesize")
        wor_df2 = wor_df[order].round(3); wor_df2.index.name = "Interval"
        tex_table(wor_df2.map(lambda v: f"{v:.3f}"), "tabS_worst.tex", "Worst coverage over (feature $\\times$ function) cells within each interval-validation setting.", "tab:S_worst", "l" + "c" * 6, size="\\footnotesize")
        # robustness value
        rv = []
        for s, b in d.groupby("setting"):
            from_env = lambda fam_, e: b[f"B_{fam_}_{e}"]
            G = (from_env("cell", "0.10") + from_env("row", "0.10") - b.E0) / 0.10
            es = robustness_value(b.est.values, b.se.values, G.values)
            ok = np.sign(b.est.values) == np.sign(b.truth.values)
            rv.append({"Setting": SETN[s], "median $\\varepsilon^*$": f"{np.median(es):.3f}", "$P(\\varepsilon^*\\ge0.05)$": f"{np.mean(es >= .05):.3f}",
                       "sign correct $|\\varepsilon^*\\ge0.05$": f"{np.mean(ok[es >= .05]):.3f}", "sign correct $|\\varepsilon^*=0$": f"{np.mean(ok[es == 0]):.3f}"})
            num(f"RvSign{list(SETN).index(s)}", np.mean(ok[es >= .05]), "{:.3f}", "results/interval_val_attr_level.csv.gz", f"sign correctness given eps*>=.05, {s}")
        rvdf = pd.DataFrame(rv).set_index("Setting")
        tex_table(rvdf, "tabS_robval.tex", "Robustness value $\\varepsilon^*_j$ (union family, envelope linearised at $\\bar\\varepsilon=0.10$).", "tab:S_robval", "lrrrr", size="\\footnotesize")
        num("RvSignMin", min(float(NUM["RvSign" + DIG[str(i)]]) for i in range(6)), "{:.3f}", "derived", "min over settings of sign correctness given eps*>=.05")

        # figure: coverage-width
        fig, ax = plt.subplots(figsize=(4.6, 2.9))
        mk = dict(zip(order, "osD^vP"))
        names = ["variance-only", "SI($\\bar\\varepsilon=0$)", "SI($0.05$)", "SI($0.10$)", "SI($0.20$)"]
        palS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"]
        for s, c in zip(order, palS):
            ax.plot([wid_df.loc[n_, s] for n_ in names], [cov_df.loc[n_, s] for n_ in names], marker=mk[s], ms=3.5, color=c, lw=1, label=s.replace("$\\pm$", "±"))
            ax.scatter(wid_df.loc["oracle BA", s], cov_df.loc["oracle BA", s], marker="*", s=55, color=c, edgecolor="#222222", lw=0.4, zorder=5)
        ax.axhline(0.95, color="#444444", lw=0.8, ls="--"); ax.set_xscale("log")
        ax.set_xticks([0.2, 0.3, 0.5, 1.0, 1.5], ["0.2", "0.3", "0.5", "1.0", "1.5"]); ax.minorticks_off()
        ax.set_xlabel("median interval width (log scale)"); ax.set_ylabel("coverage")
        ax.legend(fontsize=6.5, loc="lower right", ncol=2)
        ax.annotate("along each line: variance-only → SI(0) → SI(.05) → SI(.10) → SI(.20); star = oracle", xy=(0.01, 1.02), xycoords="axes fraction", fontsize=6.3, color="#444444")
        fig.tight_layout(); fig.savefig(f"{FIG}/fig_si_coverage_width.pdf"); plt.close(fig)
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 4. diagnostic
if _have("interval_val_attr_level.csv.gz"):
    try:
        dd = d.copy()
        scale = dd.groupby(["setting", "func", "rep", "point"]).truth.transform(lambda s: np.mean(np.abs(s)))
        dd["unrel"] = (np.abs(dd.est_cl - dd.truth) > 0.25 * scale).astype(int)
        dd["D_c"] = (dd.est_cl - dd.est + dd.b0) / (dd.se_diff * np.sqrt(1 + dd.n / 2000))
        dd["D_u"] = (dd.est_cl - dd.est) / dd.se_diff
        thr_b = norm.ppf(1 - 0.05 / 10)
        diag = []; SENS = []
        rng = np.random.default_rng(0)
        for s, b in dd.groupby("setting"):
            a = np.abs(b.D_c); r = {"Setting": SETN[s], "prevalence": f"{b.unrel.mean():.3f}",
                                    "flag 1.96": f"{(a > Z).mean():.3f}", "flag Bonf.": f"{(a > thr_b).mean():.3f}",
                                    "flag 1.96 (uncentred)": f"{(np.abs(b.D_u) > Z).mean():.3f}"}
            if 0 < b.unrel.mean() < 1:
                auc = roc_auc_score(b.unrel, a); reps = b.rep.unique(); boots = []
                for _ in range(200):
                    rs = rng.choice(reps, len(reps)); bb = pd.concat([b[b.rep == x] for x in rs])
                    if 0 < bb.unrel.mean() < 1:
                        boots.append(roc_auc_score(bb.unrel, np.abs(bb.D_c)))
                r["ROC AUC [95\\% CI]"] = f"{auc:.3f} [{np.quantile(boots,.025):.3f}, {np.quantile(boots,.975):.3f}]"
                flb = a > thr_b
                if not s.startswith("I1"): SENS.append(flb[b.unrel == 1].mean())
                r["sens. (Bonf.)"] = f"{flb[b.unrel == 1].mean():.3f}"; r["spec. (Bonf.)"] = f"{1 - flb[b.unrel == 0].mean():.3f}"
                num(f"DiagAuc{list(SETN).index(s)}", auc, "{:.3f}", "results/interval_val_attr_level.csv.gz", f"ROC AUC of |D_c| for unreliable classical attributions, {s}")
            diag.append(r)
            if s.startswith("I1"):
                num("DiagFalseAlarm", (a > Z).mean(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "clean I1: fraction |D_c|>1.96")
                num("DiagFalseAlarmBonf", (a > thr_b).mean(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "clean I1: fraction |D_c|>Bonferroni")
                num("DiagFalseAlarmUnc", (np.abs(b.D_u) > Z).mean(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "clean I1: uncentred contrast > 1.96")
                num("DiagFalseAlarmUncBonf", (np.abs(b.D_u) > thr_b).mean(), "{:.3f}", "results/interval_val_attr_level.csv.gz", "clean I1: uncentred > Bonferroni")
        num("DiagSensMin", min(SENS), "{:.2f}", "results/interval_val_attr_level.csv.gz", "min sensitivity at Bonferroni cutoff, contaminated settings")
        num("DiagSensMax", max(SENS), "{:.2f}", "results/interval_val_attr_level.csv.gz", "max sensitivity at Bonferroni cutoff")
        diag_df = pd.DataFrame(diag).set_index("Setting").fillna("--")
        tex_table(diag_df, "tab_diagnostic.tex", "Reliability diagnostic $D_c$. A classical attribution is called unreliable if its error exceeds 25\\% of the "
                  "mean absolute true attribution at that point. In the clean setting I1 the flag rates are false-alarm rates. "
                  "ROC CIs: cluster bootstrap over replications (200 resamples). Bonferroni cutoff $z_{1-0.05/(2p)}$, $p=5$.",
                  "tab:diagnostic", "lrrrrrrr", size="\\scriptsize")
        dd["bin"] = pd.cut(np.abs(dd.D_c), [0, 1, 1.96, 3, 5, np.inf], right=False)
        cal = dd[dd.eps > 0].groupby("bin", observed=True).agg(p=("unrel", "mean"), n=("unrel", "size"))
        for i, (k, r) in enumerate(cal.iterrows()):
            num(f"DiagCal{'ABCDE'[i]}", r.p, "{:.3f}", "results/interval_val_attr_level.csv.gz", f"P(unreliable) for |D_c| in {k}, contaminated settings pooled")
        fig, ax = plt.subplots(figsize=(3.2, 2.3))
        labs = ["[0,1)", "[1,1.96)", "[1.96,3)", "[3,5)", "≥5"]
        ax.bar(range(5), cal.p.values, color="#257de0", width=0.6)
        for i, (pv, nv) in enumerate(zip(cal.p.values, cal.n.values)):
            ax.text(i, pv + 0.02, f"{pv:.2f}", ha="center", fontsize=6.5, color="#222222")
        ax.set_xticks(range(5), labs); ax.set_ylim(0, 1.08); ax.set_xlabel("$|D_c|$"); ax.set_ylabel("share of unreliable\nclassical attributions")
        ax.grid(axis="x", visible=False)
        fig.tight_layout(); fig.savefig(f"{FIG}/fig_diag_calibration.pdf"); plt.close(fig)
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 5. final simulation
if _have("final_sim_raw.csv"):
    try:
        fs = pd.read_csv(f"{P4}/final_sim_raw.csv")
        methods = ["RU-v4a", "RU-FC", "RU-v3", "TSGS", "DI", "cellMCD", "cellMCD_a0.5", "MCD", "Pairwise-Spearman", "Classical-EM"]
        ok = fs[fs.fail == 0]
        m = ok.pivot_table(index="scenario", columns="method", values="rmse", aggfunc="mean")
        piv = ok.pivot_table(index=["scenario", "rep"], columns="method", values="rmse")
        SC = {"P1_cellsym_g4_e10_p8": "P1", "P2_rowwise_g3_e10_p6_n1000": "P2", "P3_mixed_g4_e10_p8_block_mar20": "P3", "P4_clean_p8": "P4",
              "Q1_cellpos_g2.5_e10_p5": "Q1", "Q2_cellsym_g8_e10_p10": "Q2", "Q3_clustered_g3.5_e08_p9": "Q3", "Q4_t5_cellsym_g4_e10_p6": "Q4",
              "Q5_t5_clean_p6": "Q5", "Q6_cellsym_g4_e10_p12_n1000": "Q6", "Q7_ML_RF_cellpos_g3_p5": "Q7", "Q8_ML_GBM_cellpos_g3_p5": "Q8"}
        ratio, lo, hi = {}, {}, {}
        for s, b in piv.groupby(level=0):
            ratio[s], lo[s], hi[s] = {}, {}, {}
            for c in methods[1:]:
                x = np.log(b[c] / b["RU-v4a"]).dropna()
                if len(x) > 2:
                    se_ = x.std(ddof=1) / np.sqrt(len(x)); tq = stats.t.ppf(.975, len(x) - 1)
                    ratio[s][c], lo[s][c], hi[s][c] = np.exp(x.mean()), np.exp(x.mean() - tq * se_), np.exp(x.mean() + tq * se_)
        RA, LO, HI = pd.DataFrame(ratio).T, pd.DataFrame(lo).T, pd.DataFrame(hi).T
        for s, tag in SC.items():
            num(f"Rmse{tag}Vfoura", m.loc[s, "RU-v4a"], "{:.3f}", "results/final_sim_raw.csv", f"mean RMSE v4a, {s}")
            for c in methods[1:]:
                if c in RA.columns and not np.isnan(RA.loc[s, c]):
                    key = c.replace("-", "").replace("_a0.5", "Half").replace("RU", "").replace("ClassicalEM", "Classical").replace("PairwiseSpearman", "Pairwise")
                    num(f"Ratio{tag}{key}", RA.loc[s, c], "{:.2f}", "results/final_sim_raw.csv", f"geometric-mean paired RMSE ratio {c}/v4a, {s}")
                    num(f"Ratio{tag}{key}CI", f"[{LO.loc[s, c]:.2f}, {HI.loc[s, c]:.2f}]", "{}", "results/final_sim_raw.csv", f"95% t-CI of paired ratio {c}/v4a, {s}")
        fr = fs.pivot_table(index="scenario", columns="method", values="fail", aggfunc="mean")
        num("FailCellMCDOverall", fs[fs.method == "cellMCD"].fail.mean(), "{:.3f}", "results/final_sim_raw.csv", "overall failure rate default cellMCD")
        num("FailRUAll", fs[fs.method.str.startswith("RU")].fail.mean(), "{:.3f}", "results/final_sim_raw.csv", "failure rate RU methods")
        num("FailCellMCDPthree", fr.loc["P3_mixed_g4_e10_p8_block_mar20", "cellMCD"], "{:.2f}", "results/final_sim_raw.csv", "cellMCD failure P3")
        rt = fs.groupby("method").time.mean()
        num("SlowMin", rt["RU-v4a"] / rt[["TSGS", "DI", "cellMCD", "cellMCD_a0.5"]].max(), "{:.1f}", "results/final_sim_raw.csv", "v4a time / slowest R baseline")
        num("SlowMax", rt["RU-v4a"] / rt[["TSGS", "DI", "cellMCD", "cellMCD_a0.5"]].min(), "{:.0f}", "results/final_sim_raw.csv", "v4a time / fastest R baseline")
        for c in methods:
            key = c.replace("-", "").replace("_a0.5", "Half").replace("RU", "").replace("ClassicalEM", "Classical").replace("PairwiseSpearman", "Pairwise")
            num(f"Time{key}", rt[c], "{:.2f}", "results/final_sim_raw.csv", f"mean seconds per fit, {c}")
        reps = fs.groupby("scenario").rep.nunique()
        # main table: ratios (with CI) for the main competitors
        mainc = ["RU-FC", "TSGS", "DI", "cellMCD_a0.5", "MCD", "Classical-EM"]
        T = []
        for s, tag in SC.items():
            r = {"Scen.": tag, "reps": int(reps[s]), "v4a RMSE": f"{m.loc[s,'RU-v4a']:.3f}"}
            for c in mainc:
                v = RA.loc[s, c] if c in RA.columns else np.nan
                sig = "" if np.isnan(v) else ("$^{\\uparrow}$" if LO.loc[s, c] > 1 else ("$^{\\downarrow}$" if HI.loc[s, c] < 1 else ""))
                r[{"RU-FC": "FC", "cellMCD_a0.5": "cellMCD$_{0.5}$", "Classical-EM": "ML"}.get(c, c)] = "--" if np.isnan(v) else f"{v:.2f}{sig}"
            T.append(r)
        tex_table(pd.DataFrame(T).set_index("Scen."), "tab_finalsim.tex",
                  "Final simulation (fresh seeds): mean attribution RMSE of v4a and geometric-mean paired RMSE ratios (method / v4a; "
                  "$>1$ favours v4a) on common successful fits. $^{\\uparrow}$ / $^{\\downarrow}$: 95\\% $t$-interval of the paired log-ratio "
                  "entirely above / below 0. cellMCD$_{0.5}$ is the cellMCD variant with $\\alpha=0.5$ (the default fails in P3).",
                  "tab:finalsim", "lrrrrrrrr", size="\\footnotesize",
                  note="Scenarios: P1 symmetric cellwise ($\\gamma=4$, $\\varepsilon=0.10$, $p=8$); P2 rowwise ($\\gamma=3$, $p=6$, $n=1000$); P3 mixed, block "
                       "dependence, MAR 20\\%; P4 clean; Q1 one-sided moderate cells ($\\gamma=2.5$); Q2 extreme cells ($\\gamma=8$, $p=10$); Q3 clustered; "
                       "Q4/Q5 multivariate $t_5$ contaminated / clean; Q6 $p=12$; Q7/Q8 random forest / gradient boosting $f$ (Monte Carlo SHAP). "
                       "Full definitions in Supplement S5.")
        # supplement: full mean RMSE table, failures, sign/rank, runtime
        se_ = ok.pivot_table(index="scenario", columns="method", values="rmse", aggfunc=lambda s: s.std(ddof=1) / np.sqrt(len(s)))
        full = pd.DataFrame({c: [f"{m.loc[s, c]:.3f} ({se_.loc[s, c]:.3f})" if not np.isnan(m.loc[s, c]) else "--" for s in SC] for c in methods}, index=list(SC.values()))
        full.columns = [esc(c) for c in full.columns]; full.index.name = "Scen."
        tex_table(full.iloc[:, :5], "tabS_rmse_a.tex", "Final simulation: mean RMSE (Monte Carlo s.e.), successful fits, part 1.", "tab:S_rmse_a", "lrrrrr", size="\\scriptsize")
        tex_table(full.iloc[:, 5:], "tabS_rmse_b.tex", "Final simulation: mean RMSE (Monte Carlo s.e.), successful fits, part 2.", "tab:S_rmse_b", "lrrrrr", size="\\scriptsize")
        rf = pd.DataFrame({c: [f"{RA.loc[s, c]:.2f} [{LO.loc[s, c]:.2f}, {HI.loc[s, c]:.2f}]" if c in RA.columns and not np.isnan(RA.loc[s, c]) else "--" for s in SC] for c in methods[1:]}, index=list(SC.values()))
        rf.columns = [esc(c) for c in rf.columns]; rf.index.name = "Scen."
        tex_table(rf.iloc[:, :5], "tabS_ratio_a.tex", "Paired RMSE ratios method / v4a with 95\\% $t$-intervals, part 1.", "tab:S_ratio_a", "lccccc", size="\\scriptsize")
        tex_table(rf.iloc[:, 5:], "tabS_ratio_b.tex", "Paired RMSE ratios method / v4a with 95\\% $t$-intervals, part 2.", "tab:S_ratio_b", "lcccc", size="\\scriptsize")
        frt = fr[methods].copy(); frt.index = [SC[s] for s in frt.index]; frt.columns = [esc(c) for c in frt.columns]; frt.index.name = "Scen."
        tex_table(frt.map(lambda v: f"{v:.2f}"), "tabS_fail.tex", "Numerical failure rates (fraction of replications in which the method returned no usable estimate).", "tab:S_fail", "l" + "r" * 10, size="\\scriptsize")
        sg = ok.pivot_table(index="scenario", columns="method", values="sign", aggfunc="mean")[methods]
        rk = ok.pivot_table(index="scenario", columns="method", values="rank", aggfunc="mean")[methods]
        for nm_, tb, cap in [("tabS_sign.tex", sg, "Sign recovery (fraction of attributions with the correct sign)."), ("tabS_rank.tex", rk, "Spearman rank correlation between estimated and true $|\\varphi|$.")]:
            tb = tb.copy(); tb.index = [SC[s] for s in tb.index]; tb.columns = [esc(c) for c in tb.columns]; tb.index.name = "Scen."
            tex_table(tb.map(lambda v: "--" if np.isnan(v) else f"{v:.3f}"), nm_, "Final simulation: " + cap, "tab:" + nm_[:-4].replace("tab", ""), "l" + "r" * 10, size="\\scriptsize")
        rtt = rt[methods].to_frame("seconds per fit").T; rtt.columns = [esc(c) for c in rtt.columns]
        tex_table(rtt.map(lambda v: f"{v:.3f}"), "tabS_runtime.tex", "Mean wall-clock time per fit (single thread for Python; R methods include the R call overhead of a batched bridge).", "tab:S_runtime", "l" + "r" * 10, size="\\scriptsize")

        # figure: paired ratios, small multiples by competitor
        comp = ["RU-FC", "TSGS", "DI", "cellMCD_a0.5", "MCD", "Classical-EM"]
        fig, axs = plt.subplots(1, 6, figsize=(7.0, 2.9), sharey=True)
        ys = np.arange(len(SC))[::-1]
        for a, c in zip(axs, comp):
            for y, s in zip(ys, SC):
                if c in RA.columns and not np.isnan(RA.loc[s, c]):
                    a.plot([LO.loc[s, c], HI.loc[s, c]], [y, y], color=COL[c], lw=1.2)
                    a.plot(RA.loc[s, c], y, "o", ms=3.2, color=COL[c])
            a.axvline(1, color="#444444", lw=0.8, ls="--"); a.set_xscale("log")
            a.set_title({"cellMCD_a0.5": "cellMCD (α=0.5)", "Classical-EM": "classical ML", "RU-FC": "RU-FC"}.get(c, c), fontsize=7.5)
            a.tick_params(axis="x", labelsize=6); a.minorticks_off()
            lo_, hi_ = np.nanmin(LO[c]), np.nanmax(HI[c]); a.set_xlim(min(0.6, lo_ * 0.9), max(1.6, hi_ * 1.1))
            cand = [0.5, 1, 2, 4, 8] if hi_ / lo_ > 4 else [0.7, 1, 1.5, 2, 3]
            tk = [t for t in cand if min(0.6, lo_ * 0.9) <= t <= max(1.6, hi_ * 1.1)]
            a.set_xticks(tk, [f"{t:g}" for t in tk])
        axs[0].set_yticks(ys, list(SC.values()))
        fig.supxlabel("paired RMSE ratio, method / RU-v4a (log scale; > 1 favours RU-v4a), with 95% CI", fontsize=7.5)
        fig.tight_layout(); fig.savefig(f"{FIG}/fig_finalsim_ratios.pdf"); plt.close(fig)
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 6. ablation
if _have("ablation_sens_raw.csv"):
    try:
        ab = pd.read_csv(f"{P4}/ablation_sens_raw.csv"); okab = ab[ab.fail == 0]
        La = np.log(okab.pivot_table(index=["scenario", "rep"], columns="variant", values="rmse"))
        rela = np.exp(La.sub(La["full v4a"], axis=0).groupby(level=0).mean()).T
        vb = okab[okab.scenario == "A_clean_p8"].groupby("variant").var_bias.mean()
        orderv = list(dict.fromkeys(ab.variant))
        rela = rela.loc[orderv]
        rela["clean var. bias"] = vb.loc[orderv]
        rela.columns = [{"A_cellpos_g2.5_p5": "cell$+$", "A_cellsym_g4_p8": "cell$\\pm$", "A_clean_p8": "clean", "A_mixed_g4_p8": "mixed",
                         "A_rowwise_g3_p6_n1000": "row"}.get(c, c) for c in rela.columns]
        rela.index = [esc(i).replace("[=v3]", "(= v3)").replace(" (pairwise start, no C-steps)", "").replace(" (no reweighting)", "")
                      .replace("-", "$-$", 1) if i.startswith("-") else esc(i).replace("[=v3]", "(= v3)").replace(" (no reweighting)", "") for i in rela.index]; rela.index.name = "Variant"
        tex_table(rela.map(lambda v: f"{v:.2f}" if abs(v) >= 0.1 or v == 0 else f"{v:+.3f}".replace("-0.000", "0.000").replace("+0.000", "0.000")), "tab_ablation.tex",
                  "Ablation (first seven rows) and one-at-a-time tuning sensitivity (remaining rows): geometric-mean RMSE ratio to full v4a "
                  "(30 replications per scenario), and the clean-data mean variance bias (absolute).", "tab:ablation", "lrrrrrr", size="\\scriptsize")
        rel_raw = np.exp(La.sub(La["full v4a"], axis=0).groupby(level=0).mean()).T
        for v_, key in [("-robust init (pairwise start, no C-steps)", "Init"), ("-cellwise robustification", "Cell"), ("-rowwise weights (Stage 2)", "Row"),
                        ("-row trimming in Stage 1 (h=1)", "Trim"), ("Stage 1 only (no reweighting)", "Stageone"), ("-consistency correction", "Cons")]:
            num(f"Abl{key}Max", rel_raw.loc[v_].max(), "{:.2f}", "results/ablation_sens_raw.csv", f"max RMSE ratio over scenarios, {v_}")
            num(f"Abl{key}Min", rel_raw.loc[v_].min(), "{:.2f}", "results/ablation_sens_raw.csv", f"min RMSE ratio over scenarios, {v_}")
        num("AblConsVarBias", vb.loc["-consistency correction"], "{:.3f}", "results/ablation_sens_raw.csv", "clean var bias without consistency correction")
        num("AblFullVarBias", vb.loc["full v4a"], "{:.3f}", "results/ablation_sens_raw.csv", "clean var bias full v4a (p=8 ablation scenario)")
        num("TuneHnineRow", rel_raw.loc["h=0.90", "A_rowwise_g3_p6_n1000"], "{:.2f}", "results/ablation_sens_raw.csv", "h=0.9 rowwise ratio")
        num("TuneVthreeRow", rel_raw.loc["row taper (2.326,3.09) [=v3]", "A_rowwise_g3_p6_n1000"], "{:.2f}", "results/ablation_sens_raw.csv", "v3 row taper rowwise ratio")
        tune = rel_raw.loc[orderv[7:]]
        num("TuneMaxDev", np.max(np.abs(np.log(tune.values))), "{:.2f}", "results/ablation_sens_raw.csv", "max |log ratio| tuning variants")
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 7. real data
if _have("realdata_A_raw.csv"):
    try:
        A = pd.read_csv(f"{P4}/realdata_A_raw.csv"); A = A[A.rep < 8]
        wineA = sorted(glob.glob(f"{P5}/wine/A_wine_*.pkl"))
        if wineA:
            WA = pd.DataFrame(sum([pickle.load(open(f, "rb")) for f in wineA], [])); WA = WA[WA.rep < 8]
            A = pd.concat([A, WA], ignore_index=True)
        rmc = ["RU-v4a", "RU-FC", "TSGS", "DI", "cellMCD_a0.5", "MCD", "Pairwise-Spearman", "Classical-EM"]
        okA = A[A.fail == 0]
        tA = okA.pivot_table(index=["dataset", "cond"], columns="method", values="rel_rmse", aggfunc="mean")
        nA = okA.pivot_table(index=["dataset", "cond"], columns="method", values="rel_rmse", aggfunc="size")
        failA = A.pivot_table(index="dataset", columns="method", values="fail", aggfunc="mean")
        CN = {"A0_mcar10": "A0 MCAR 10\\%", "A1_cellpos_g4_e05": "A1 cell$+$ 5\\%", "A2_cellsym_g4_e10": "A2 cell$\\pm$ 10\\%", "A3_rowwise_g4_e05": "A3 row 5\\%"}
        def realtab(dsets, path, cap, label):
            rows_ = []
            for ds in dsets:
                for cnd in CN:
                    if (ds, cnd) not in tA.index:
                        continue
                    r = {"Data": ds.capitalize(), "Cond.": CN[cnd]}
                    for c in rmc:
                        v = tA.loc[(ds, cnd), c] if c in tA.columns else np.nan
                        k = nA.loc[(ds, cnd), c] if c in nA.columns else np.nan
                        r[{"RU-v4a": "v4a", "RU-FC": "FC", "cellMCD_a0.5": "cellMCD$_{0.5}$", "Pairwise-Spearman": "Pairw.", "Classical-EM": "ML"}.get(c, c)] = \
                            "--" if np.isnan(v) else (f"{v:.3f}" + ("" if k == 8 else f"$^{{({int(k)})}}$"))
                    rows_.append(r)
            t_ = pd.DataFrame(rows_).set_index(["Data", "Cond."])
            tex_table(t_, path, cap, label, "ll" + "r" * len(rmc), size="\\scriptsize",
                      note="Relative RMSE = RMSE / RMS(reference). Reference: Gaussian conditional SHAP under ML moments of the uncorrupted "
                           "complete-case background --- an empirical benchmark, not ground truth. ``--'': all 8 fits failed; superscript: number of successful fits (of 8).")
        realtab(["pima", "concrete", "german"], "tab_realA.tex", "Real data, Experiment A (controlled corruption of real backgrounds, 8 replications per cell).", "tab:realA")
        for ds in ["pima", "concrete", "german"]:
            for cnd, k in zip(CN, "ABCD"):
                for c in ["RU-v4a", "TSGS", "Classical-EM"]:
                    if (ds, cnd) in tA.index and c in tA.columns and not np.isnan(tA.loc[(ds, cnd), c]):
                        num(f"RealA{ds.capitalize()}{k}{c.replace('-', '').replace('RU', '').replace('ClassicalEM', 'Classical')}", tA.loc[(ds, cnd), c], "{:.3f}",
                            "results/realdata_A_raw.csv", f"mean relative RMSE {c}, {ds}, {cnd}")
        for ds in ["concrete", "german"]:
            for c in ["DI", "Pairwise-Spearman", "cellMCD_a0.5", "MCD"]:
                num(f"FailA{ds.capitalize()}{c.replace('-', '').replace('_a0.5', 'Half').replace('PairwiseSpearman', 'Pairwise')}", failA.loc[ds, c], "{:.2f}",
                    "results/realdata_A_raw.csv", f"Exp A failure rate {c}, {ds}")

        def expB_table(r):
            nm, cols_, p = r["dataset"], r["cols"], r["p"]
            se, sd = np.maximum(r["se_v4a"], 1e-9), np.maximum(r["se_diff"], 1e-9)
            Bu = r["env"]["B_cell_0.10"] + r["env"]["B_row_0.10"] - r["E0"]
            h10 = cv_bias_aware((Bu / se).ravel()).reshape(se.shape) * se
            Dc = (r["phi_cl"] - r["phi_v4a"] + r["b0"]) / (sd * np.sqrt(1 + r["n"] / r["n_sim"]))
            es = robustness_value(r["phi_v4a"].ravel(), se.ravel(), (Bu / 0.10).ravel()).reshape(se.shape)
            g = pd.DataFrame({"mean $|\\hat\\varphi|$ ML": np.abs(r["phi_cl"]).mean(0), "mean $|\\hat\\varphi|$ v4a": np.abs(r["phi_v4a"]).mean(0),
                              "mean $|D_c|$": np.abs(Dc).mean(0), "share flagged": (np.abs(Dc) > norm.ppf(1 - 0.05 / (2 * p))).mean(0),
                              "median $\\varepsilon^*$": np.median(es, 0), "share sign-stable (SI .10)": (np.abs(r["phi_v4a"]) > h10).mean(0)},
                             index=[esc(c) for c in cols_])
            g.index.name = "Feature"
            return g, h10, Dc, es, se

        def realfig(r, h10, Dc, se, path):
            nm, cols_, p = r["dataset"], r["cols"], r["p"]
            fig, ax = plt.subplots(1, 3, figsize=(7.0, 0.30 * p + 1.5), gridspec_kw=dict(width_ratios=[0.9, 1.1, 1.1]))
            y = np.arange(p)
            ax[0].barh(y - 0.2, np.abs(r["phi_cl"]).mean(0), 0.38, color=COL["Classical-EM"], label="classical ML")
            ax[0].barh(y + 0.2, np.abs(r["phi_v4a"]).mean(0), 0.38, color=COL["RU-v4a"], label="RU-v4a")
            ax[0].set_yticks(y, cols_); ax[0].invert_yaxis(); ax[0].set_title("global mean |φ|", fontsize=7.5)
            ax[0].grid(axis="y", visible=False)
            score = np.abs(Dc).max(1)
            for a_, i, lab in ((ax[1], int(np.argmin(score)), "most stable"), (ax[2], int(np.argmax(score)), "least stable")):
                a_.errorbar(r["phi_v4a"][i], y + 0.15, xerr=h10[i], fmt="o", color=COL["RU-v4a"], ms=3, capsize=1.5, lw=0.8, label="v4a ± SI(ε̄=0.10)")
                a_.errorbar(r["phi_v4a"][i], y + 0.15, xerr=Z * se[i], fmt="none", color="#0b3f80", lw=2.0, label="v4a ± 1.96 SE")
                a_.scatter(r["phi_cl"][i], y - 0.15, marker="s", color=COL["Classical-EM"], s=12, label="classical ML", zorder=4)
                a_.axvline(0, color="#444444", lw=0.7); a_.set_yticks(y, cols_ if a_ is ax[1] else [""] * p); a_.invert_yaxis()
                a_.set_title(f"{lab} explanation\n(max $|D_c|$ = {score[i]:.1f})", fontsize=7.5); a_.grid(axis="y", visible=False)
            h1, l1 = ax[0].get_legend_handles_labels(); h2, l2 = ax[2].get_legend_handles_labels()
            fig.legend(h1 + h2, ["classical ML (|φ|)", "RU-v4a (|φ|)"] + l2, loc="lower center", ncol=5, fontsize=6.5)
            fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(path); plt.close(fig)

        for f in sorted(glob.glob(f"{P4}/realdata/B_*.pkl")) + sorted(glob.glob(f"{P5}/wine/B_wine.pkl")):
            r = pickle.load(open(f, "rb")); nm = r["dataset"]
            g, h10, Dc, es, se = expB_table(r)
            supp = nm == "wine"
            tex_table(g.map(lambda v: f"{v:.3f}"), f"tab{'S' if supp else ''}_realB_{nm}.tex",
                      f"{nm.capitalize()}, Experiment B ($n={r['n']}$, natural missing rate {r['miss_rate']:.3f}; {r['Xe'].shape[0]} explained observations; "
                      f"v4a flags {r['cell_flag_rate']:.3f} of observed cells and {r['row_flag_rate']:.3f} of rows). Share flagged: $|D_c|$ above the Bonferroni cutoff; "
                      f"sign-stable: SI($\\bar\\varepsilon=0.10$) excludes 0.", f"tab:realB_{nm}", "lrrrrrr", size="\\scriptsize")
            realfig(r, h10, Dc, se, f"{FIG}/fig_real_{nm}.pdf")
            C = nm.capitalize()
            num(f"RealB{C}CellFlag", 100 * r["cell_flag_rate"], "{:.0f}\\%", f.replace(HERE + "/..", ""), "fraction of observed cells flagged by v4a")
            num(f"RealB{C}RowFlag", 100 * r["row_flag_rate"], "{:.1f}\\%", f.replace(HERE + "/..", ""), "fraction of rows flagged by v4a")
            num(f"RealB{C}N", r["n"], "{:d}", f.replace(HERE + "/..", ""), "sample size")
            num(f"RealB{C}Neval", r["Xe"].shape[0], "{:d}", f.replace(HERE + "/..", ""), "explained observations")
            med = np.median(es, 0)
            num(f"RealB{C}EpsMin", med.min(), "{:.2f}", f.replace(HERE + "/..", ""), "min over features of median eps*")
            num(f"RealB{C}EpsMax", med.max(), "{:.2f}", f.replace(HERE + "/..", ""), "max over features of median eps*")
            num(f"RealB{C}SignStable", (np.abs(r["phi_v4a"]) > h10).mean(), "{:.2f}", f.replace(HERE + "/..", ""), "share of all attributions whose SI(.10) excludes 0")
            num(f"RealB{C}Flagged", (np.abs(Dc) > norm.ppf(1 - 0.05 / (2 * r['p']))).mean(), "{:.2f}", f.replace(HERE + "/..", ""), "share of all attributions flagged by D_c (Bonferroni)")
            if nm == "pima":
                main = ["glucose", "bmi", "age", "insulin", "skin"]
                idx = [r["cols"].index(c) for c in main]
                num("RealBPimaMainEpsMin", med[idx].min(), "{:.2f}", f.replace(HERE + "/..", ""), "min median eps* over glucose,bmi,age,insulin,skin")
                num("RealBPimaMainEpsMax", med[idx].max(), "{:.2f}", f.replace(HERE + "/..", ""), "max median eps* over the same features")

        if wineA:
            realtab(["wine"], "tabS_realA_wine.tex", "Supplementary dataset (red Wine Quality, prespecified): Experiment A, 8 replications per cell.", "tab:S_realA_wine")
            for cnd, k in zip(CN, "ABCD"):
                for c in rmc:
                    if ("wine", cnd) in tA.index and c in tA.columns and not np.isnan(tA.loc[("wine", cnd), c]):
                        num(f"RealAWine{k}{c.replace('-', '').replace('RU', '').replace('ClassicalEM', 'Classical').replace('_a0.5', 'Half').replace('PairwiseSpearman', 'Pairwise')}",
                            tA.loc[("wine", cnd), c], "{:.3f}", "results/wine/A_wine_*.pkl", f"mean relative RMSE {c}, wine, {cnd}")
            wf = failA.loc["wine"] if "wine" in failA.index else None
            if wf is not None:
                for c in rmc:
                    num(f"FailAWine{c.replace('-', '').replace('_a0.5', 'Half').replace('PairwiseSpearman', 'Pairwise').replace('RU', '').replace('ClassicalEM', 'Classical')}", wf[c], "{:.2f}",
                        "results/wine/A_wine_*.pkl", f"Exp A failure rate {c}, wine")
            WINE_DONE = True
        else:
            WINE_DONE = False

        # failures table (supplement)
        fa = failA[rmc].copy(); fa.columns = [esc(c) for c in fa.columns]; fa.index = [i.capitalize() for i in fa.index]; fa.index.name = "Dataset"
        tex_table(fa.map(lambda v: f"{v:.2f}"), "tabS_realA_fail.tex", "Experiment A: fit-failure rates by dataset (32 fits per method and dataset).", "tab:S_realA_fail", "l" + "r" * len(rmc), size="\\scriptsize")
    except Exception as _e:  # partial results (e.g. --reps 1 runs)
        print("section incomplete, skipped:", repr(_e))

# 7b. FC components, numerical checks
fcc = os.path.join(P5, "fc_components.csv")
if os.path.exists(fcc):
    fcd = pd.read_csv(fcc)
    g = fcd.groupby(["variant", "miss"]).var_relbias.agg(["mean", "sem"]).reset_index()
    tb = {}
    for _, r in g.iterrows():
        tb.setdefault(r.variant, {})["complete" if r.miss == 0 else "MCAR 20\\%"] = f"{100*r['mean']:+.2f}\\% ({100*r['sem']:.2f})"
    tbd = pd.DataFrame(tb).T.loc[["rows only", "cells only", "both", "both, alpha2=0.001"]]
    tbd.index = ["row component only", "cell component only", "both ($\\alpha_2=0.01$)", "both ($\\alpha_2=0.001$)"]; tbd.index.name = "\\fc{} component"
    tex_table(tbd, "tabS_fccomp.tex", "Variance bias of \\fc{} components at $n=6000$ ($p=6$, AR(1) $\\rho=0.5$), with Stage~1 started at the truth "
              "(mean over 4 replications, standard error in parentheses). The original seeds are used.", "tab:S_fccomp", "lrr", size="\\footnotesize")
    for v_, k_ in [("both", "Both"), ("rows only", "Rows"), ("cells only", "Cells"), ("both, alpha2=0.001", "BothSmall")]:
        for m_, mk_ in [(0.0, "Complete"), (0.2, "Mcar")]:
            num(f"FcComp{k_}{mk_}", 100 * fcd[(fcd.variant == v_) & (fcd.miss == m_)].var_relbias.mean(), "{:+.2f}\\%", "results/fc_components.csv", f"mean var bias {v_}, miss={m_}")
lines = []
for fn in ("math_checks.txt", "equivariance_check.txt"):
    pth = os.path.join(P5, fn)
    if os.path.exists(pth):
        lines += [f"{fn}:"] + open(pth).read().strip().splitlines()
open(os.path.join(TAB, "tabS_mathchecks.tex"), "w").write("\\begin{verbatim}\n" + "\n".join(w for l in lines for w in textwrap.wrap(l, 92, subsequent_indent="    ")) + "\n\\end{verbatim}\n")

# 8. write macros + audit
num("WineDone", "yes" if WINE_DONE else "no", "{}", "results/wine", "whether the Wine experiment outputs were present")
with open(os.path.join(TAB, "numbers.tex"), "w") as fh:
    fh.write("% Auto-generated by scripts/make_tables_figures.py from the raw experiment outputs. Do not edit by hand.\n")
    for k, v in NUM.items():
        fh.write(f"\\newcommand{{\\N{k}}}{{{v}}}\n")
pd.DataFrame(AUDIT).to_csv(os.path.join(MS, "numeric_audit.csv"), index=False)
print(f"{len(NUM)} macros; tables in {TAB}; figures in {FIG}; wine included: {WINE_DONE}")

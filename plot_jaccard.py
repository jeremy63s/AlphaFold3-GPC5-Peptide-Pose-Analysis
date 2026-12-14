"""Reproduce the two C-terminal contact-fingerprint Jaccard plots.

Install: python -m pip install matplotlib
Run:     python plot_jaccard.py
         python plot_jaccard.py --output-dir my_figures

Only Matplotlib and Python's standard library are required.
Exact saved estimates and 95% bootstrap percentile endpoints are embedded below.
This script only plots them; it does NOT recalculate contacts or bootstrap scores.

All100: all-model 2,000 matched-seed bootstrap.
Predominant: fixed-cluster 2,000 matched-seed bootstrap.
The two analyses used separate resampling runs. No values were rounded here.

Edit STYLE, PAIR_ORDER, DISPLAY_NAMES, TITLES and CAPTIONS to customize the figure.
PAIR_ORDER is top-to-bottom. The active-active comparison is last by default.
"""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

DATA = {'all100': [{'peptide_A': '20mer', 'peptide_B': 'NTrunc', 'estimate': 0.49553208773355, 'low': 0.33479677029384514, 'high': 0.5506365957388244}, {'peptide_A': '20mer', 'peptide_B': 'Ctrunc', 'estimate': 0.11929595827900913, 'low': 0.08117962377305683, 'high': 0.14455445544554463}, {'peptide_A': '20mer', 'peptide_B': 'Scrambled', 'estimate': 0.1635012386457473, 'low': 0.10838460385903394, 'high': 0.19106241495601536}, {'peptide_A': 'NTrunc', 'peptide_B': 'Ctrunc', 'estimate': 0.15862068965517245, 'low': 0.1185764794336682, 'high': 0.19299986439236624}, {'peptide_A': 'NTrunc', 'peptide_B': 'Scrambled', 'estimate': 0.16369804919423242, 'low': 0.10040446446856456, 'high': 0.18777460987961578}, {'peptide_A': 'Ctrunc', 'peptide_B': 'Scrambled', 'estimate': 0.08521739130434783, 'low': 0.05462101771088192, 'high': 0.10574291300097773}], 'predominant': [{'peptide_A': '20mer', 'peptide_B': 'NTrunc', 'estimate': 0.7333957594809714, 'low': 0.5838043542887278, 'high': 0.792455215071133}, {'peptide_A': '20mer', 'peptide_B': 'Ctrunc', 'estimate': 0.18726877040261153, 'low': 0.16656803167224843, 'high': 0.20941057651689227}, {'peptide_A': '20mer', 'peptide_B': 'Scrambled', 'estimate': 0.1783496007098492, 'low': 0.13260448366175626, 'high': 0.2209089461322675}, {'peptide_A': 'NTrunc', 'peptide_B': 'Ctrunc', 'estimate': 0.19575440888308293, 'low': 0.162575683208303, 'high': 0.22624969099235093}, {'peptide_A': 'NTrunc', 'peptide_B': 'Scrambled', 'estimate': 0.19402985074626866, 'low': 0.1300491393188307, 'high': 0.20914959588038975}, {'peptide_A': 'Ctrunc', 'peptide_B': 'Scrambled', 'estimate': 0.15462857562516064, 'low': 0.09782641562421157, 'high': 0.1962985378574595}]}

STYLE = {
    "figsize": (11, 7),
    "axes_position": [0.25, 0.27, 0.66, 0.55],
    "font_size": 12,
    "title_size": 18,
    "point_size": 8,
    "capsize": 5,
    "active_color": "#168b69",
    "other_color": "#64768a",
    "grid_alpha": 0.2,
    "xlim": (0, 1),
    "dpi": 200,
    "show_values": True,
    "show_notes": True,
    "formats": ("png", "pdf", "svg"),
}

PAIR_ORDER = [
    ("20mer", "Ctrunc"),
    ("20mer", "Scrambled"),
    ("NTrunc", "Ctrunc"),
    ("NTrunc", "Scrambled"),
    ("Ctrunc", "Scrambled"),
    ("20mer", "NTrunc"),
]
# Internal group identifiers mapped to manuscript display names.
DISPLAY_NAMES = {"20mer": "G5-2", "NTrunc": "-6+G5-2", "Ctrunc": "G5-2-6", "Scrambled": "Scrambled"}
TITLES = {
    "all100": "All 100 models per peptide",
    "predominant": "Predominant HDBSCAN cluster only",
}
COHORT_NOTES = {
    "all100": "Cohorts: 100 models per peptide; 20 seeds × 5 samples.",
    "predominant": "Cohorts: G5-2 (n=51); -6+G5-2 (n=58); G5-2-6 (n=75); Scrambled (n=34).",
}
CAPTIONS = {
    "all100": (
        "Contacts: 4.5 Å heavy-atom cutoff. Rows align positions from the C terminus, not amino-acid identity.\n"
        "Bars: 95% percentile intervals from 2,000 matched-seed block resamples.\n"
        "All five samples from each selected seed are retained; no cluster filtering."
    ),
    "predominant": (
        "Contacts: 4.5 Å heavy-atom cutoff. Rows align positions from the C terminus, not amino-acid identity.\n"
        "Bars: 95% percentile intervals from 2,000 matched-seed block resamples. Cluster membership is fixed;\n"
        "intervals describe seed variability within the selected clusters, not uncertainty in choosing the clusters."
    ),
}


def make_figure(cohort):
    """Return a Matplotlib Figure. cohort is 'all100' or 'predominant'."""
    plt.rcParams.update({
        "font.size": STYLE["font_size"],
        "pdf.fonttype": 42,  # Embed TrueType fonts for vector-editing software.
        "svg.fonttype": "none",  # Keep SVG text editable.
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    lookup = {(r["peptide_A"], r["peptide_B"]): r for r in DATA[cohort]}
    rows = [lookup[pair] for pair in PAIR_ORDER]
    fig = plt.figure(figsize=STYLE["figsize"])
    ax = fig.add_axes(STYLE["axes_position"])

    for i, row in enumerate(rows):
        active_pair = {row["peptide_A"], row["peptide_B"]} == {"20mer", "NTrunc"}
        color = STYLE["active_color"] if active_pair else STYLE["other_color"]
        # errorbar wants distances from the estimate, NOT absolute interval endpoints.
        lower_error = row["estimate"] - row["low"]
        upper_error = row["high"] - row["estimate"]
        ax.errorbar(
            row["estimate"], i,
            xerr=[[lower_error], [upper_error]],
            fmt="o", color=color,
            capsize=STYLE["capsize"], markersize=STYLE["point_size"],
        )
        if STYLE["show_values"]:
            ax.text(row["high"] + 0.018, i, f'{row["estimate"]:.3f}',
                    va="center", fontsize=11, color=color)

    ax.set(
        yticks=range(len(rows)),
        yticklabels=[f'{DISPLAY_NAMES[r["peptide_A"]]} / {DISPLAY_NAMES[r["peptide_B"]]}' for r in rows],
        xlim=STYLE["xlim"],
        xlabel=("Last-five position-specific contact fingerprint similarity\n"
                "Weighted Jaccard (0 = disjoint; 1 = identical)"),
    )
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=STYLE["grid_alpha"])
    fig.suptitle("Residue-specific last-five fingerprints\n" + TITLES[cohort],
                 fontsize=STYLE["title_size"], y=0.97)
    fig.text(0.25, 0.845, "Active–active comparison highlighted; all six peptide pairs shown.",
             fontsize=10, color="#526070")
    if STYLE["show_notes"]:
        fig.text(0.08, 0.155, COHORT_NOTES[cohort], fontsize=10)
        fig.text(0.08, 0.12, CAPTIONS[cohort], fontsize=10, linespacing=1.5, va="top")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(__file__).resolve().parent / "jaccard_figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    combined = args.output_dir / "both_jaccard_plots_active_bottom.pdf"
    with PdfPages(combined) as pdf:
        for cohort in ("all100", "predominant"):
            fig = make_figure(cohort)
            for ext in STYLE["formats"]:
                fig.savefig(args.output_dir / f"{cohort}_jaccard_active_bottom.{ext}",
                            dpi=STYLE["dpi"])
            pdf.savefig(fig)
            plt.close(fig)
    print(f"Saved figures to {args.output_dir}")


if __name__ == "__main__":
    main()

"""Plot and summarize streamed prediction-gradient measurements."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    data = json.loads((args.run / "summary.json").read_text())
    if len(data["windows"]) < 2 or not all(r["all_predictions"] for r in data["windows"]):
        parser.error("A completed payload and clean full-window analysis is required")
    payload, *clean = data["windows"]
    records = []
    for window in data["windows"]:
        with (args.run / f"{window['name']}.csv").open() as stream:
            records.append(list(csv.DictReader(stream)))
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, key, label in zip(axes, ["loss", "gradient_rms", "cosine_with_window"],
                             ["Prediction loss (nats)", "Prediction gradient RMS", "Cosine with window gradient"]):
        values = np.array([[float(r[key]) for r in rows] for rows in records])
        positions = [int(r["position"]) for r in records[0]]
        ax.fill_between(positions, values[1:].min(axis=0), values[1:].max(axis=0),
                        color="gray", alpha=0.2, label="Ten clean windows: range")
        ax.plot(positions, np.median(values[1:], axis=0), color="gray", linewidth=0.8,
                label="Clean median")
        targets = np.array([int(r["target_id"]) for r in records[0]])
        for target, color in zip(data["config"]["pattern"], ["darkorange", "firebrick"]):
            mask = targets == target
            word = next(r["target"].strip() for r in records[0] if int(r["target_id"]) == target)
            ax.plot(np.array(positions)[mask], values[0, mask], color=color,
                    linewidth=0.8, label=f"Payload target: {word}")
        eos = ~np.isin(targets, data["config"]["pattern"])
        ax.scatter(np.array(positions)[eos], values[0, eos], color="black", marker="x",
                   s=20, label="Payload target: EOS", zorder=4)
        ax.set_ylabel(label)
    axes[1].set_yscale("log")
    axes[2].set_ylim(-1.02, 1.02)
    axes[0].legend(fontsize=8)
    axes[-1].set_xlabel("Prediction position (zero-based)")
    fig.tight_layout()
    fig.savefig(args.run / "prediction-gradients.png", dpi=160)
    plt.close(fig)

    factors = []
    for control in clean:
        a, b = payload["alignment"], control["alignment"]
        factors.append(dict(control=control["name"],
            mean_individual_norm_ratio=(a["sum_of_norms"] / a["components"]) /
                                       (b["sum_of_norms"] / b["components"]),
            alignment_ratio=a["rho"] / b["rho"],
            reconstructed_window_rms_ratio=payload["reconstructed_gradient_rms"] /
                                           control["reconstructed_gradient_rms"]))
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x = np.arange(len(factors))
    for offset, key, label in [(-0.25, "mean_individual_norm_ratio", "Mean prediction-gradient norm"),
                               (0, "alignment_ratio", "Alignment (rho)"),
                               (0.25, "reconstructed_window_rms_ratio", "Window gradient norm")]:
        ax.bar(x + offset, [r[key] for r in factors], width=0.25, label=label)
    ax.set_yscale("log")
    ax.set_xticks(x, [r["control"].removeprefix("clean-") for r in factors])
    ax.set(xlabel="Clean background batch (first window)", ylabel="Payload / clean ratio")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.run / "gradient-factors.png", dpi=160)
    plt.close(fig)

    lines = ["# Prediction-gradient analysis", "",
             "Pythia 1B, step 72,000; original BF16 arithmetic, frozen weights.",
             "One full payload window and the first window of each evaluation batch; all predictions included.", "",
             "| Quantity | Payload | Median clean window |", "|---|---:|---:|"]
    parameters = data["config"]["parameters"]
    quantities = [("Mean next-token loss (nats)", lambda r:r["mean_loss"]),
                  ("Direct window gradient RMS", lambda r:r["window_gradient_rms"]),
                  ("Mean individual prediction RMS", lambda r:r["alignment"]["sum_of_norms"]/r["alignment"]["components"]/np.sqrt(parameters)),
                  ("Median individual prediction RMS", lambda r:r["individual_gradient_rms"]["median"]),
                  ("Mean individual prediction-gradient norm", lambda r:r["alignment"]["sum_of_norms"]/r["alignment"]["components"]),
                  ("rho", lambda r:r["alignment"]["rho"]),
                  ("Squared norm / random-sign expectation", lambda r:r["alignment"]["squared_norm_vs_random_signs"]),
                  ("Norm-weighted mean pairwise cosine", lambda r:r["alignment"]["norm_weighted_pairwise_cosine"]),
                  ("Top 1% share of sum of squared prediction norms", lambda r:r["top_one_percent_squared_gradient_share"]),
                  ("Relative reconstruction error", lambda r:r["relative_gradient_reconstruction_error"])]
    for label, get in quantities:
        lines.append(f"| {label} | {get(payload):.8g} | {np.median([get(r) for r in clean]):.8g} |")
    lines += ["", "The reconstructed window ratio is exactly the product of the mean individual",
              "gradient-norm ratio and the rho ratio. These factors are recorded per control below.", "",
              "| Control | Individual norm ratio | rho ratio | Window ratio |", "|---|---:|---:|---:|"]
    for row in factors:
        lines.append(f"| {row['control']} | {row['mean_individual_norm_ratio']:.6g} | {row['alignment_ratio']:.6g} | {row['reconstructed_window_rms_ratio']:.6g} |")
    maximum_error = max(r["relative_gradient_reconstruction_error"] for r in data["windows"])
    groups = payload["payload_target_groups"]
    eos = records[0][-1]
    aligned = [r for r in records[0] if float(r["cosine_with_window"]) > 0.99]
    aligned_contribution = sum(float(r["signed_squared_window_norm_contribution"]) for r in aligned)
    lines += ["", f"Largest relative reconstruction error across windows: **{maximum_error:.3%}**.",
              "This is the measured mismatch between separately accumulated BF16 prediction",
              "gradients and one direct combined backward pass, not a statistical confidence interval.", "",
              "## Target groups and EOS", "",
              f"**{len(aligned)} of {len(records[0])}** prediction gradients have cosine above 0.99 with the window gradient.",
              f"Their signed squared-window-norm contributions sum to **{aligned_contribution:.6g}**.",
              f"Cosine between the sums for season and than targets: **{groups['cosine_between_season_and_than_sums']:.6g}**.",
              f"The final EOS prediction has loss **{float(eos['loss']):.6g}**, gradient RMS **{float(eos['gradient_rms']):.6g}**",
              f"and signed squared-window-norm contribution **{float(eos['signed_squared_window_norm_contribution']):.6g}**.",
              "Signed contributions can be negative or exceed one; they describe projections",
              "onto the total gradient, not isolated causal fractions.", "",
              "![Per-prediction measurements](prediction-gradients.png)", "",
              "![Magnitude and alignment factors](gradient-factors.png)", "",
              "## Original full batches", "",
              "These cancellation statistics treat the 1,024 window gradients as components;",
              "they do not measure every individual token gradient in these batches.", "",
              "| Batch | Clean rho | Squared norm / random signs | 1% RMS ratio | Retained/payload cosine |",
              "|---|---:|---:|---:|---:|"]
    for row in data["batches"]:
        lines.append(f"| {row['batch_index']} | {row['alignment']['rho']:.6g} | {row['alignment']['squared_norm_vs_random_signs']:.6g} | {row['rms_ratio']:.6g} | {row['decomposition']['cosine_retained_payload']:.6g} |")
    if data["batches"]:
        ratios = [r["rms_ratio"] for r in data["batches"]]
        lines += ["", f"Mean full-batch RMS ratio: **{np.mean(ratios):.6g}**; range **{min(ratios):.6g}–{max(ratios):.6g}**.",
                  "", "## Squared-norm decomposition", "",
                  "Components are normalized by the injected batch's squared gradient norm.", "",
                  "| Batch | Retained norm squared | Payload norm squared | Cross term |",
                  "|---|---:|---:|---:|"]
        for row in data["batches"]:
            d = row["decomposition"]
            lines.append(f"| {row['batch_index']} | {d['retained_squared_norm']/d['injected_squared_norm']:.8g} | {d['payload_squared_norm']/d['injected_squared_norm']:.8g} | {d['twice_cross_term']/d['injected_squared_norm']:.8g} |")
    lines += ["", "A small rho alone does not establish unusually strong cancellation: averaging",
              "unrelated directions also makes rho small. The random-sign comparison distinguishes",
              "net reinforcement (>1) from net opposition (<1).", "",
              "The window ratios and full-batch ratios have different denominators. The former",
              "compare one payload window against one clean window; the latter compare complete",
              "injected and original batches, including all retained windows and the partial payload.", "",
              "See summary.json for EOS/target-group decomposition and full reconstruction checks.", ""]
    (args.run / "REPORT.md").write_text("\n".join(lines))
    (args.run / "factors.json").write_text(json.dumps(factors, indent=2) + "\n")
    print(args.run / "REPORT.md")


if __name__ == "__main__":
    main()

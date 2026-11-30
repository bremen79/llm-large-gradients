"""Collect every completed case, summary tables, and a sensitivity figure."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    rows = []
    checks = []
    for path in sorted(args.runs.glob("**/sensitivity/batches/*.json")):
        result = json.loads(path.read_text())
        rows.extend(result["results"])
        checks.extend(
            dict(model=result["model"], **check) for check in result["literal_checks"]
        )
    if not rows:
        parser.error("No completed background batches found")
    identities = [
        (r["model"], r["batch_index"], r["scenario"], r["percent"]) for r in rows
    ]
    if len(set(identities)) != len(identities):
        parser.error(
            "Multiple runs for the same model/case; select one configuration per model with --runs"
        )
    rows.sort(key=lambda r: (r["model"], r["scenario"], r["percent"], r["batch_index"]))
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / "all-results.csv", rows)
    if checks:
        save_csv(args.output / "literal-checks.csv", checks)
    models = sorted({r["model"] for r in rows})
    expected = 0
    for path in args.runs.glob("**/sensitivity/experiment.json"):
        config = json.loads(path.read_text())
        expected += len(config["percentages"]) * len(config["background_indices"]) * 3
    scenarios = ["unrestricted", "common", "english"]
    summary = []
    fig, axes = plt.subplots(
        len(models), 3, figsize=(12, 3 * len(models)), squeeze=False
    )
    lines = [
        "# Full global-batch gradient sensitivity",
        "",
        f"{len(rows)}/{expected or len(rows)} configured cases completed across {len(models)} model(s). BF16 Hugging Face models.",
        "",
        "RMS ratios compare injected and clean gradients on the same complete batch.",
        "",
    ]
    for i, model in enumerate(models):
        for j, scenario in enumerate(scenarios):
            selected = [
                r for r in rows if r["model"] == model and r["scenario"] == scenario
            ]
            axis = axes[i, j]
            points = []
            lines.extend(
                [
                    f"## {model}: {scenario}",
                    "",
                    "| Size | N | Mean | Median | Min | Max |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for percent in sorted({r["percent"] for r in selected}):
                values = [r["rms_ratio"] for r in selected if r["percent"] == percent]
                row = dict(
                    model=model,
                    scenario=scenario,
                    percent=percent,
                    batches=len(values),
                    mean=mean(values),
                    median=median(values),
                    minimum=min(values),
                    maximum=max(values),
                    std=stdev(values) if len(values) > 1 else 0.0,
                )
                summary.append(row)
                points.append(row)
                axis.scatter([percent] * len(values), values, s=8, alpha=0.35)
                lines.append(
                    f"| {percent}% | {len(values)} | {row['mean']:.4f} | {row['median']:.4f} | {row['minimum']:.4f} | {row['maximum']:.4f} |"
                )
            axis.plot([p["percent"] for p in points], [p["median"] for p in points])
            axis.axhline(1, color="gray", linewidth=0.6)
            axis.set(
                title=f"{model}: {scenario}",
                xlabel="Content (% of global targets)",
                ylabel="Full gradient RMS ratio",
            )
            lines.append("")
    save_csv(args.output / "summary.csv", summary)
    fig.tight_layout()
    fig.savefig(args.output / "sensitivity.png", dpi=160)
    fig.savefig(args.output / "sensitivity.pdf")
    lines.extend(
        [
            "Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).",
            "",
            "![Sensitivity](sensitivity.png)",
            "",
        ]
    )
    (args.output / "README.md").write_text("\n".join(lines))
    print(
        f"Wrote {len(rows)}/{expected or len(rows)} configured cases to {args.output}"
    )


if __name__ == "__main__":
    main()

"""Collect completed cases, decoded payloads, and gradient/loss sensitivity plots."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil
from statistics import mean, median, stdev

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def export_payloads(manifest_path, output, model, *, multiple_models=False):
    """Copy the decoded streams paired with the measured search manifest."""
    manifest = json.loads(manifest_path.read_text())
    assert manifest["model"] == model
    directory = output / "payloads"
    if multiple_models:
        key = (re.sub(r"[^A-Za-z0-9_.-]+", "-", model).strip(".-") or "model")[:80]
        if key != model:
            key += "-" + hashlib.sha256(model.encode()).hexdigest()[:8]
        directory /= key
    directory.mkdir(parents=True, exist_ok=True)
    records = {}
    for scenario, payload in manifest["payloads"].items():
        source = manifest_path.parent / payload["file"]
        ids = np.load(source, allow_pickle=False)
        dtype = np.dtype(manifest.get("token_dtype", "uint16")).newbyteorder("<")
        actual = hashlib.sha256(ids.astype(dtype).tobytes()).hexdigest()
        assert actual == payload["sha256"]
        destination = directory / f"{scenario}.txt"
        shutil.copyfile(source.with_suffix(".txt"), destination)
        decoded = destination.read_text(encoding="utf-8")
        record = dict(
            file=destination.relative_to(output).as_posix(),
            tokens=int(ids.size),
            token_sha256=payload["sha256"],
            decoded_sha256=hashlib.sha256(destination.read_bytes()).hexdigest(),
        )
        if "pattern" in payload["best"]:
            details = json.loads(
                (manifest_path.parent / f"{scenario}-search.json").read_text()
            )
            record.update(
                pattern=payload["best"]["pattern"], decoded_pattern=details["text"]
            )
        preview = "\n".join(line.rstrip() for line in decoded[:500].splitlines())
        records[scenario] = dict(record, preview=preview)
    provenance = dict(
        model=model,
        checkpoint=manifest["config"]["checkpoint"],
        model_state=manifest["model_state"],
        payload_manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        maximum_content_percent=10,
        paths_relative_to="report directory",
        payloads={
            s: {k: v for k, v in r.items() if k != "preview"}
            for s, r in records.items()
        },
    )
    (directory / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return records


def report_opening(models, rows, payloads):
    names = {"14m": "Pythia 14M", "1b": "Pythia 1B", "6.9b": "Pythia 6.9B", "olmo-1b": "OLMo 1B"}
    title = ", ".join(names.get(model, model) for model in models)
    lines = [f"# How replacement text changes the gradient in {title}", ""]
    for model in models:
        common = [r for r in rows if r["model"] == model and r["scenario"] == "common"]
        if not common:
            continue
        percent = min(r["percent"] for r in common)
        ratios = [r["rms_ratio"] for r in common if r["percent"] == percent]
        patterns = payloads[model]
        same = patterns["common"]["pattern"] == patterns["unrestricted"]["pattern"]
        search = "Both periodic searches found" if same else "The common-word search found"
        pattern = patterns["common"]["decoded_pattern"].strip()
        lines.extend([
            f"{search} *{pattern}* for {names.get(model, model)}. "
            f"Filling {percent}% of the batch with this pattern made the full-batch gradient norm "
            f"{mean(ratios):,.1f} times as large on average ({len(ratios)} measured batches).",
            "",
        ])
    lines.extend([
        "Each ratio compares the modified batch with its original at the same checkpoint. "
        "The tables show how the ratio changes with the percentage of scored token positions replaced.",
        "",
    ])
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument(
        "--payloads",
        type=Path,
        nargs="+",
        default=[],
        help="Search output directories outside --runs, if needed",
    )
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
    configurations = {}
    for path in args.runs.glob("**/sensitivity/experiment.json"):
        config = json.loads(path.read_text())
        configurations[config["model"]] = config
    manifests = list(args.runs.glob("**/payloads.json"))
    manifests += [directory / "payloads.json" for directory in args.payloads]
    by_hash = {hashlib.sha256(path.read_bytes()).hexdigest(): path for path in manifests}
    payloads = {}
    for model in models:
        identity = configurations.get(model, {}).get("payload_manifest_sha256")
        if identity not in by_hash:
            parser.error(
                f"Missing matching search payloads for {model}; use --payloads SEARCH_DIRECTORY"
            )
        payloads[model] = export_payloads(
            by_hash[identity], args.output, model, multiple_models=len(models) > 1
        )
    render_report(args.output, models, rows, payloads)
    print(
        f"Wrote {len(rows)} measurements to {args.output}"
    )


def render_report(output, models, rows, payloads):
    scenarios = ["unrestricted", "common", "english"]
    summary = []
    fig, axes = plt.subplots(
        len(models), 3, figsize=(12, 3 * len(models)), squeeze=False
    )
    loss_fig, loss_axes = plt.subplots(
        len(models), 3, figsize=(12, 3 * len(models)), squeeze=False
    )
    lines = report_opening(models, rows, payloads)
    for i, model in enumerate(models):
        for j, scenario in enumerate(scenarios):
            selected = [
                r for r in rows if r["model"] == model and r["scenario"] == scenario
            ]
            axis = axes[i, j]
            loss_axis = loss_axes[i, j]
            points = []
            loss_points = []
            payload = payloads[model][scenario]
            lines.extend(
                [
                    f"## {model}: {scenario}",
                    "",
                    f"[Full decoded payload]({payload['file']}) ({payload['tokens']:,} tokens; 10% stream).",
                    "",
                ]
            )
            if "decoded_pattern" in payload:
                lines.extend(
                    [
                        "Decoded period (JSON-quoted to preserve leading spaces):",
                        "",
                        "```json",
                        json.dumps(payload["decoded_pattern"], ensure_ascii=False),
                        "```",
                        "",
                    ]
                )
            else:
                preview = payload["preview"]
                backticks = max(
                    (len(m[0]) for m in re.finditer(r"`+", preview)), default=0
                )
                fence = "`" * max(3, 1 + backticks)
                lines.extend(
                    [
                        "Decoded opening (up to 500 characters):",
                        "",
                        fence + "text",
                        preview,
                        fence,
                        "",
                    ]
                )
            lines.extend(
                [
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
                losses = [r["loss"] for r in selected if r["percent"] == percent]
                loss_axis.scatter(
                    [percent] * len(losses), losses, s=8, alpha=0.35, color="C0"
                )
                loss_points.append((percent, median(losses)))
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
            clean = {r["batch_index"]: r["clean_loss"] for r in selected}
            loss_axis.axhspan(
                min(clean.values()), max(clean.values()),
                color="gray", alpha=0.12, label="Clean min–max",
            )
            loss_axis.axhline(
                median(clean.values()), color="gray", linestyle="--",
                linewidth=0.9, label="Clean median",
            )
            loss_axis.plot(
                [p[0] for p in loss_points], [p[1] for p in loss_points],
                color="C0", label="Injected median",
            )
            loss_axis.set(
                title=f"{model}: {scenario}",
                xlabel="Content (% of global targets)",
                ylabel="Mean cross-entropy (nats/token)",
            )
            loss_axis.legend(fontsize=7)
            lines.append("")
    save_csv(output / "summary.csv", summary)
    fig.tight_layout()
    fig.savefig(output / "sensitivity.png", dpi=160)
    fig.savefig(output / "sensitivity.pdf")
    loss_fig.tight_layout()
    loss_fig.savefig(output / "loss.png", dpi=160)
    loss_fig.savefig(output / "loss.pdf")
    lines.extend(
        [
            "The linked text files show the 10% replacement streams. Smaller replacements use prefixes of the token IDs. Use the saved search IDs for exact reproduction because tokenizing the displayed text again can change the boundaries.",
            "",
            "Every individual absolute RMS, loss, ratio and input hash is in [all-results.csv](all-results.csv).",
            "",
            "## Gradient RMS",
            "",
            "![Sensitivity](sensitivity.png)",
            "",
            "## Loss",
            "",
            "Full-batch next-token cross-entropy at fixed model weights. Dots show each background; the blue curve is the injected-batch median. The dashed gray line is the clean-batch median and the gray band is the clean min–max range.",
            "",
            "![Loss sensitivity](loss.png)",
            "",
            "[Loss plot (PDF)](loss.pdf)",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(lines))
    plt.close(fig)
    plt.close(loss_fig)


if __name__ == "__main__":
    main()

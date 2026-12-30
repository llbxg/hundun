"""Render both benchmark reports as a GitHub Actions job summary."""

import json
from pathlib import Path
from statistics import median


def summary(report, paired):
    yield "## hundun benchmarks"
    yield ""
    yield (f"Baseline `{report['old']}` → candidate `{report['new']}`")
    yield ""
    yield " · ".join(f"{name} {report[name.lower()]}"
                     for name in ("Python", "NumPy", "SciPy", "Matplotlib"))
    yield ""
    yield ("Times are medians. Old/new above 1 means the candidate was "
           "faster in this run. Peak RSS includes imports and warm-up.")
    yield ""
    yield ("| Case | N | Old ms | New ms | Old/new | Peak MiB (old → new) "
           "| Max abs diff | Selection (old → new) |")
    yield "|---|---:|---:|---:|---:|---:|---:|---|"
    for case, row in report["cases"].items():
        old, new = row["old"], row["new"]
        a, b = median(old["ms"]), median(new["ms"])
        selection = "—"
        if old["selected"] is not None or new["selected"] is not None:
            selection = f"`{old['selected']}` → `{new['selected']}`"
        yield (f"| {case} | {row['n']} | {a:.3f} | {b:.3f} | {a/b:.2f}× "
               f"| {old['peak_mib']:.1f} → {new['peak_mib']:.1f} "
               f"| {row['max_abs_diff']:.5g} | {selection} |")

    yield ""
    yield "### Interleaved timings"
    yield ""
    yield "| Case | Old ms | New ms | Old/new | New ms without recording |"
    yield "|---|---:|---:|---:|---:|"
    for case, row in paired.items():
        a, b = median(row["old"]), median(row["new"])
        skip = f"{median(row['skip']):.3f}" if "skip" in row else "—"
        yield f"| {case} | {a:.3f} | {b:.3f} | {a/b:.2f}× | {skip} |"


if __name__ == "__main__":
    build = Path(__file__).resolve().parents[1] / "build"
    comparison = json.loads((build / "comparison.json").read_text())
    paired = json.loads((build / "paired.json").read_text())
    print("\n".join(summary(comparison, paired)))

"""Measure unit-test coverage and optionally refresh the README badge."""

import argparse
import io
import os
from pathlib import Path
import re
import subprocess
import sys

from coverage import Coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-badge", action="store_true")
    args = parser.parse_args()

    os.chdir(Path(__file__).resolve().parents[1])
    Path("build").mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "coverage", "run", "-m",
                    "unittest", "discover", "-s", "tests"], check=True)

    cov = Coverage()
    cov.load()
    report = io.StringIO()
    percent = cov.report(file=report)
    print(report.getvalue())
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a", encoding="utf-8") as output:
            output.write(f"## Line coverage {percent:.1f}%\n\n"
                         f"```text\n{report.getvalue()}```\n")
    else:
        cov.html_report()
        print("HTML report saved to build/coverage/index.html")

    path = Path("README.md")
    readme = path.read_text(encoding="utf-8")
    badge = f"https://img.shields.io/badge/coverage-{percent:.1f}%25-00816D"
    updated, matches = re.subn(
        r"https://img\.shields\.io/badge/coverage-[\d.]+%25-00816D",
        badge, readme)
    if matches != 1:
        raise ValueError("Expected one coverage badge in README.md")
    if updated != readme:
        if args.update_badge:
            path.write_text(updated, encoding="utf-8")
        else:
            prefix = "::warning file=README.md::" if summary else ""
            print(f"{prefix}Refresh the coverage badge with "
                  "uv run --locked python scripts/coverage_report.py "
                  "--update-badge")


if __name__ == "__main__":
    main()

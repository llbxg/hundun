"""Recheck trajectory and Lyapunov timings in interleaved order."""

from contextlib import ExitStack
import gc
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter_ns

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import CASES, ROOT, prepare  # noqa: E402


def worker():
    sys.path.insert(0, str(Path.cwd()))
    from hundun.equations import Henon, Logistic, Lorenz

    starts = {"Logistic": (Logistic, [0.2]), "Henon": (Henon, [0., 0.]),
              "Lorenz": (Lorenz, [1., 1., 1.])}
    final = {}
    for line in sys.stdin:
        case, mode = line.split()
        n = CASES[case]
        run = prepare(case, n, Path.cwd())
        gc.collect()
        if mode == "skip":
            cls, u = starts[case]
            initial = np.array(u)
            start = perf_counter_ns()
            model = cls(u=initial)
            model.solve_n_times(n, record_trajectory=False)
            elapsed = perf_counter_ns() - start
            np.testing.assert_array_equal(model.u, final[case])
            del model
        else:
            start = perf_counter_ns()
            result = run()
            elapsed = perf_counter_ns() - start
            if case in starts:
                final[case] = result[-1].copy()
            del result
        print(elapsed / 1e6, flush=True)


def main():
    output = ROOT / "build"
    comparison = json.loads((output / "comparison.json").read_text())
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        workers = {}
        results = {}
        for side in ("old", "new"):
            target = Path(tmp) / side
            archive = Path(tmp) / "source.tar"
            subprocess.run(["git", "archive", "-o", archive, comparison[side],
                            "hundun"], cwd=ROOT, check=True)
            with tarfile.open(archive) as src:
                src.extractall(target, filter="data")
            workers[side] = stack.enter_context(subprocess.Popen(
                [sys.executable, "-I", Path(__file__).resolve(), "--worker"],
                cwd=target, env=env, stdin=subprocess.PIPE,
                stdout=subprocess.PIPE, text=True))
        for case in ("Logistic", "Henon", "Lorenz", "transient",
                     "lyap_Logistic", "lyap_Henon", "lyap_Lorenz"):
            modes = ["old", "new"]
            if case in ("Logistic", "Henon", "Lorenz"):
                modes.append("skip")
            timings = results[case] = {mode: [] for mode in modes}
            for i in range(9):
                for mode in modes if i % 2 == 0 else reversed(modes):
                    proc = workers["old" if mode == "old" else "new"]
                    print(case, mode, file=proc.stdin, flush=True)
                    elapsed = float(proc.stdout.readline())
                    if i:
                        timings[mode].append(elapsed)
            print(case, {k: median(v) for k, v in timings.items()}, flush=True)
            (output / "paired.json").write_text(json.dumps(results, indent=2))
        for proc in workers.values():
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("Benchmark worker failed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker()
    else:
        main()

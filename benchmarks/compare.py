"""Compare two committed hundun revisions in isolated Linux processes."""

import gc
import json
import os
from pathlib import Path
import platform
import random
import resource
from statistics import median
import subprocess
import sys
import tarfile
import tempfile
from time import perf_counter_ns

import numpy as np


CASES = {
    "Logistic": 30000, "Henon": 30000, "Lorenz": 10000,
    "transient": 50000, "embedding": 20000, "acf": 5000, "mi": 5000,
    "fnn": 1000, "afn": 1000, "fnn_large": 3000, "afn_large": 3000,
    "wayland": 1000, "recurrence": 1200,
    "capacity": 1000, "information": 1000, "correlation": 1000,
    "lyap_Logistic": 10000, "lyap_Henon": 5000, "lyap_Lorenz": 3000,
}
REPEATS = 5
ROOT = Path(__file__).resolve().parents[1]


def prepare(case, n, directory):
    import hundun as hd
    from hundun import exploration as ex
    from hundun.equations import Henon, Logistic, Lorenz

    if Path(hd.__file__).resolve().parent != Path.cwd() / "hundun":
        raise RuntimeError(f"Unexpected import: {hd.__file__}")
    old = hd.__version__ == "0.1.39"
    starts = {"Logistic": (Logistic, np.array([0.2])),
              "Henon": (Henon, np.zeros(2)),
              "Lorenz": (Lorenz, np.ones(3))}
    if case == "fixtures":
        np.save(directory / "lorenz.npy",
                Lorenz.get_u_seq(25000, u0=np.ones(3), T_0=2000))
        np.save(directory / "henon.npy",
                Henon.get_u_seq(1000, u0=np.zeros(2), T_0=500))
        return
    if case in starts:
        model, u = starts[case]
        return lambda: model(u=u.copy()).solve_n_times(n)[1]
    if case == "transient":
        return lambda: Henon.on_attractor(u0=np.zeros(2), T_0=n, h=1).u
    if case.startswith("lyap_"):
        model, u = starts[case[5:]]
        kwargs = {"h": 0.01} if model is Lorenz else {}
        if old:
            return lambda: hd.calc_les(model, N=n, u0=u.copy(), **kwargs)[1]
        return lambda: hd.lyapunov.qr(
            model(u=u.copy(), **kwargs), N=n).exponents

    orbit = np.load(directory / "lorenz.npy")
    x = orbit[::5, 0][:n].copy()
    if case == "embedding":
        signal = orbit[:n, 0].copy()
        return lambda: ex.embedding(signal, T=10, D=6)
    if case in ("acf", "mi"):
        scan = ex.acf if case == "acf" else ex.mutual_info
        return lambda: scan(x, 80)
    if case == "recurrence":
        image = ex.calc_recurrence_plot if old else ex.recurrence.image
        return lambda: image(orbit[:n])
    if case in ("capacity", "information", "correlation"):
        points = np.load(directory / "henon.npy")[:n]
        scan = (getattr(ex, "calc_dimension_" + case) if old
                else getattr(ex.fractal, case))
        return lambda: scan(points, base=4, depsilon=0.05, loop=50,
                            min_correlation=0.99, batch_ave=8, plot=False)

    name = case.removesuffix("_large")
    scan = (getattr(ex, "est_dimension_w_" + name) if old
            else getattr(ex.dimension, name))
    options = {"Q": 3, "M": 25} if name == "wayland" else {}
    return lambda: scan(x, T=10 if name == "fnn" else 1, D_max=6,
                        plot=False, **options)


def worker(case, directory):
    sys.path.insert(0, str(Path.cwd()))
    run = prepare(case, CASES.get(case), directory)
    if run is None:
        return
    random.seed(42)
    run()  # Warm up without keeping the result alive.
    samples = []
    for i in range(REPEATS):
        gc.collect()
        random.seed(42)
        start = perf_counter_ns()
        result = run()
        samples.append((perf_counter_ns() - start) / 1e6)
        if i + 1 < REPEATS:
            del result
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    selected = None
    if isinstance(result, tuple):
        selected = np.asarray(result[0]).tolist()
        result = result[1]
    np.save(directory / f"{Path.cwd().name}.npy", result)
    print(json.dumps(dict(ms=samples, peak_mib=peak, selected=selected)))


def compare(base, head):
    import matplotlib
    import scipy

    if sys.platform != "linux":
        raise SystemExit("Peak RSS measurement requires Linux.")
    env = dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONHASHSEED="0")
    report = dict(python=platform.python_version(), numpy=np.__version__,
                  scipy=scipy.__version__, matplotlib=matplotlib.__version__,
                  cases={})
    path = ROOT / "build" / "comparison.json"
    path.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for side, ref in [("old", base), ("new", head)]:
            sha = subprocess.check_output(
                ["git", "rev-parse", "--verify", ref + "^{commit}"],
                cwd=ROOT, text=True).strip()
            report[side] = sha
            archive = work / "source.tar"
            subprocess.run(["git", "archive", "-o", archive, sha, "hundun"],
                           cwd=ROOT, check=True)
            with tarfile.open(archive) as src:
                src.extractall(work / side, filter="data")

        def invoke(side, case):
            return subprocess.check_output(
                [sys.executable, "-I", Path(__file__).resolve(), "--worker",
                 case, work], cwd=work / side, env=env, text=True)

        invoke("new", "fixtures")
        for i, (case, n) in enumerate(CASES.items()):
            row = {"n": n}
            for side in (("new", "old") if i % 2 else ("old", "new")):
                row[side] = json.loads(invoke(side, case))
            a, b = (np.load(work / f"{s}.npy") for s in ("old", "new"))
            if a.shape != b.shape:
                raise ValueError((case, a.shape, b.shape))
            row["max_abs_diff"] = float(np.max(np.abs(a - b)))
            if a.size <= 12:
                row["outputs"] = [a.tolist(), b.tolist()]
            speed = median(row["old"]["ms"]) / median(row["new"]["ms"])
            print(f"{case:16} {speed:8.2f}x  diff {row['max_abs_diff']:.5g}",
                  flush=True)
            report["cases"][case] = row
            path.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], Path(sys.argv[3]))
    else:
        compare("0.1.39", "HEAD")

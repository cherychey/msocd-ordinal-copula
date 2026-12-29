"""Run every experiment in the paper, in dependency order.

    python experiments/run_all.py                 # everything
    python experiments/run_all.py --quick         # pipeline check (a few minutes)
    python experiments/run_all.py --only theory simulation
    python experiments/run_all.py --n 4000        # smaller main factorial

The stages write to ``results/tables`` and are independent of each other, with one
exception: ``replication-analysis`` reads the three ``replication-*`` tables and
must therefore run after them, which is the order in ``DEFAULT_ORDER``.  Every
other stage is safe to rerun and overwrites only its own files.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))

from msocd.utils import LOGS_DIR, ensure_dirs, print_environment  # noqa: E402

#: (stage name, argv builder, human description)
STAGES: dict[str, tuple] = {
    "theory": (
        lambda a: ["run_theory.py", "--n", str(a.theory_n),
                   "--n-latent", str(a.theory_n // 10)],
        "Theorem 1/2 verification, tie-aware reversal study",
    ),
    "simulation": (
        lambda a: ["run_simulation.py", "--reps", str(a.reps),
                   "--reps-small", str(a.reps_small)],
        "controlled simulation with known ground truth",
    ),
    "digits": (
        lambda a: ["run_grid.py", "--dataset", "digits", "--table", "main"],
        "small real benchmark (main factorial)",
    ),
    "digits-ablation": (
        lambda a: ["run_grid.py", "--dataset", "digits", "--table", "ablation"],
        "small real benchmark (ablation)",
    ),
    "mnist": (
        lambda a: ["run_grid.py", "--dataset", "mnist", "--n", str(a.n),
                   "--table", "main"],
        "MNIST main factorial",
    ),
    "mnist-ablation": (
        lambda a: ["run_grid.py", "--dataset", "mnist", "--n", str(a.n),
                   "--table", "ablation"],
        "MNIST ablation",
    ),
    "cifar10": (
        lambda a: ["run_grid.py", "--dataset", "cifar10", "--n", str(a.n),
                   "--table", "main"],
        "CIFAR-10 main factorial",
    ),
    "cifar10-ablation": (
        lambda a: ["run_grid.py", "--dataset", "cifar10", "--n", str(a.n),
                   "--table", "ablation"],
        "CIFAR-10 ablation",
    ),
    "fullscale": (
        lambda a: ["run_fullscale.py", "--dataset", a.fullscale_dataset],
        "full-scale run (70000 / 60000 images)",
    ),
    "stability": (
        lambda a: ["run_stability.py", "--dataset", a.stability_dataset,
                   "--n", str(a.n)],
        "cluster stability and data-driven choice of k",
    ),
    "replication-mnist": (
        lambda a: ["run_replication.py", "--dataset", "mnist",
                   "--reps", str(a.repl_reps), "--n", str(a.repl_n)],
        "paired replication study, MNIST (Table 7)",
    ),
    "replication-cifar10": (
        lambda a: ["run_replication.py", "--dataset", "cifar10",
                   "--reps", str(a.repl_reps), "--n", str(a.repl_n)],
        "paired replication study, CIFAR-10 (Table 7)",
    ),
    "replication-ablation": (
        lambda a: ["run_replication.py", "--dataset", "mnist",
                   "--reps", str(a.repl_reps), "--n", str(a.repl_n),
                   "--descriptors", "msocd", "msocd_global", "msocd_pyr12",
                   "msocd_bop", "msocd_exc", "msocd_rac", "msocd_noent",
                   "msocd_k1", "msocd_k2", "msocd_k4",
                   "--clusterers", "kmeans",
                   "--stem", "replication_ablation_mnist"],
        "paired replication of the ablation (Table 4)",
    ),
    "replication-analysis": (
        lambda a: ["../scripts/analyse_replication.py", "--datasets",
                   "mnist", "cifar10", "replication_ablation_mnist"],
        "bootstrap intervals and signed-rank tests for the replication",
    ),
    "pairwise-analysis": (
        lambda a: ["../scripts/analyse_pairwise.py"],
        "direct paired contrasts of MSOCD against each competitor",
    ),
    "practical-mnist": (
        lambda a: ["run_practical.py", "--dataset", "mnist", "--n", str(a.n)],
        "stress test under unknown per-image tone curves, MNIST",
    ),
    "practical-cifar10": (
        lambda a: ["run_practical.py", "--dataset", "cifar10", "--n", str(a.n)],
        "stress test under unknown per-image tone curves, CIFAR-10",
    ),
    "invariance-control": (
        lambda a: ["run_invariance_control.py", "--reps", "100"],
        "controlled simulation with a fixed-quantization non-invariant sibling",
    ),
    "learned-mnist": (
        lambda a: ["run_learned_baseline.py", "--dataset", "mnist", "--n", str(a.n)],
        "shallow neural autoencoder baseline, MNIST",
    ),
    "learned-cifar10": (
        lambda a: ["run_learned_baseline.py", "--dataset", "cifar10", "--n", str(a.n)],
        "shallow neural autoencoder baseline, CIFAR-10",
    ),
}

DEFAULT_ORDER = ["theory", "simulation", "digits", "digits-ablation",
                 "mnist", "mnist-ablation", "cifar10", "cifar10-ablation",
                 "stability", "replication-mnist", "replication-cifar10",
                 "replication-ablation", "replication-analysis", "pairwise-analysis",
                 "practical-mnist", "practical-cifar10",
                 "invariance-control", "learned-mnist", "learned-cifar10", "fullscale"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", choices=sorted(STAGES), default=None)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=8000,
                    help="subsample size for the main factorial")
    ap.add_argument("--theory-n", type=int, default=3000)
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--reps-small", type=int, default=100)
    ap.add_argument("--repl-reps", type=int, default=20,
                    help="independent subsamples for the replication study")
    ap.add_argument("--repl-n", type=int, default=2000,
                    help="subsample size for the replication study")
    ap.add_argument("--fullscale-dataset", default="mnist",
                    choices=["mnist", "cifar10"])
    ap.add_argument("--stability-dataset", default="mnist",
                    choices=["digits", "mnist", "cifar10"])
    args = ap.parse_args(argv)

    if args.quick:
        args.theory_n, args.reps, args.reps_small, args.n = 300, 4, 3, 1200
        args.repl_reps, args.repl_n = 2, 400

    stages = args.only or DEFAULT_ORDER
    ensure_dirs()
    print_environment()
    print(f"\nstages: {', '.join(stages)}\n")

    failures: list[str] = []
    for stage in stages:
        builder, description = STAGES[stage]
        cmd = [sys.executable, "-u", str(HERE / builder(args)[0])] + builder(args)[1:]
        print(f"=== {stage}: {description} ===")
        print(f"    $ {' '.join(cmd[1:])}", flush=True)
        started = time.perf_counter()
        completed = subprocess.run(cmd, cwd=HERE.parent)
        elapsed = time.perf_counter() - started
        status = "ok" if completed.returncode == 0 else f"FAILED ({completed.returncode})"
        print(f"    -> {status} in {elapsed:.1f}s\n", flush=True)
        if completed.returncode != 0:
            failures.append(stage)

    print("=== summary ===")
    for stage in stages:
        print(f"  {stage:20s} {'FAILED' if stage in failures else 'ok'}")
    if failures:
        print(f"\n{len(failures)} stage(s) failed: {', '.join(failures)}")
        return 1
    print("\nNext: python scripts/make_figures.py && python scripts/make_macros.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

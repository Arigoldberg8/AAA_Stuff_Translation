"""Offline checks for step 6 (no data files needed).

1. The batched cross-fit ridge matches scikit-learn fold by fold.
2. A planted stuff effect is found, and a useless score is not.
3. Study pitchers' outcomes and the Triple-A split are refused before the locked test.
4. The locked test refuses to run without the tag, after any change to the plan,
   config or code, and a second time.

Run from the repo root:  python tests/test_step6_offline.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.evaluation import comparison as C  # noqa: E402
from src.evaluation import locked_test as L  # noqa: E402
from src.evaluation import outcomes as O  # noqa: E402


def refused(f, error=PermissionError):
    try:
        f()
    except error:
        return True
    return False


def main():
    rng = np.random.default_rng(0)
    n = 1500
    X = rng.normal(size=(n, 5)) * [1, 2, 0.1, 5, 1] + 3
    w, fold = rng.gamma(2, 1, n), rng.integers(0, 5, n)
    y = X @ [0.3, 0.1, 2, 0, 0.25] + rng.normal(size=n)
    p, a = C.crossfit(X, y, w, fold, [1, 10, 100])
    q = np.empty(n)
    for k in range(5):
        tr = fold != k
        v = w[tr] / w[tr].mean()
        m = np.average(X[tr], axis=0, weights=v)
        s = np.sqrt(np.average((X[tr] - m) ** 2, axis=0, weights=v))
        q[~tr] = Ridge(alpha=a[k]).fit((X[tr] - m) / s, y[tr], sample_weight=v).predict((X[~tr] - m) / s)
    print(f"largest difference from scikit-learn: {np.abs(p[0] - q).max():.1e}")
    assert np.abs(p[0] - q).max() < 1e-6

    d = pd.DataFrame(X, columns=["a", "b", "c", "e", "arsenal_score"]).assign(y=y, weight=w, fold=fold, pitcher=np.arange(n))
    d["useless"] = rng.normal(size=n)
    for col, real in [("arsenal_score", True), ("useless", False)]:
        t = d[["a", "b", "c", "e", "y", "weight", "fold", "pitcher"]].assign(arsenal_score=d[col])
        c = C.Comparison(t, {"results": list("abce"), "both": list("abce") + ["arsenal_score"]}, [1, 10, 100]).bootstrap(500, rng)
        found = c.stuff_coefficient()["lo98"] > 0
        print(f"{col}: gain {c.gain():+.3f}, weight above zero: {found}")
        assert found == real

    O.study_pitchers = lambda: {7}
    rows = pd.DataFrame({"season": [2023], "pitcher": [7], "start": [pd.Timestamp("2023-06-01")], "end": [pd.Timestamp("2024-12-31")]})
    assert refused(lambda: O.windows(rows)) and refused(lambda: O.same_period_table("aaa"))
    print("study outcomes and the Triple-A split are refused")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        git = lambda *x: subprocess.run(["git", "-C", tmp, "-c", "user.name=t", "-c", "user.email=t@t", *x], check=True, capture_output=True)
        for f in ["docs/analysis_plan.md", "config/project.yaml", "src/model.py"]:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_text("frozen\n")
        git("init"), git("add", "."), git("commit", "-m", "x")
        done = (root / "result.json",)
        run = lambda: L.check_guards(root, done)
        assert refused(run, SystemExit)                      # no tag
        git("tag", "plan-frozen")
        assert run()                                         # allowed
        (root / "src/model.py").write_text("changed\n")
        assert refused(run, SystemExit)                      # edited code
        git("commit", "-am", "y")
        assert refused(run, SystemExit)                      # edited and committed
        git("checkout", "plan-frozen", "--", "src/model.py")
        (root / "src/new.py").write_text("extra\n")
        assert refused(run, SystemExit)                      # new file
        (root / "src/new.py").unlink()
        assert run()
        done[0].write_text("{}")
        assert refused(run, SystemExit)                      # second run
    print("locked test guards hold")
    print("all step 6 checks passed")


if __name__ == "__main__":
    main()

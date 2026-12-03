"""Headless notebook execution (no Jupyter needed).

Runs every code cell of interactive/*.ipynb in one namespace with the Agg backend. When ipywidgets is not
installed, `interactive(...)` simply calls the function once with its DEFAULT control values. Figures and
printed text are embedded as cell outputs (so GitHub's notebook preview shows real results) when --write is given.
What this does NOT test: the widget UI itself, nor `%matplotlib inline` magics (stripped), nor animations.

    python scripts/run_notebooks.py [--write] [notebook ...]
"""
import argparse, base64, contextlib, io, json, os, sys, time, traceback
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt  # noqa: E402


def run_notebook(path: Path, write: bool) -> float:
    nb = json.loads(path.read_text())
    ns = {"__name__": "__main__"}
    t0 = time.time()
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("%"))
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"{path.name}[cell {i}]", "exec"), ns)
        except Exception:
            print(f"FAILED {path.name} cell {i}\n{traceback.format_exc()}")
            raise SystemExit(1)
        outs = []
        if buf.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue().splitlines(True)})
        for num in plt.get_fignums():
            b = io.BytesIO(); plt.figure(num).savefig(b, format="png", dpi=70, bbox_inches="tight")
            outs.append({"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(b.getvalue()).decode()}})
        plt.close("all")
        cell["outputs"] = outs
    if write:
        path.write_text(json.dumps(nb, indent=1))
    return time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--write", action="store_true"); ap.add_argument("names", nargs="*")
    a = ap.parse_args()
    files = [Path(n) for n in a.names] or sorted((ROOT / "interactive").glob("*.ipynb"))
    for f in files:
        print(f"{f.name}: OK in {run_notebook(f, a.write):.1f}s")

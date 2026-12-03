# Installation
Requires Python >= 3.10 (developed and tested on 3.12).
```bash
git clone https://github.com/DasDivyanshu/robot-dynamics-sim2real.git && cd robot-dynamics-sim2real
python -m venv .venv && source .venv/bin/activate      # optional
pip install -e ".[dev]"            # package + pytest, hypothesis, ruff
pip install -e ".[notebooks]"      # adds ipywidgets + jupyter for interactive controls
pytest                             # run the tests
python -m robot_dynamics.experiments list
python -m robot_dynamics.experiments run --experiment E06 --profile quick
```
Colab: use the *Open in Colab* link at the top of each notebook (or Colab -> File -> Open notebook -> GitHub); the first cell installs the package from the repository. Colab execution has not been tested by the author.
Dependencies: numpy, scipy, sympy, pandas, matplotlib, pyyaml (core); ipywidgets/jupyter (notebooks); pytest, hypothesis, ruff (dev).

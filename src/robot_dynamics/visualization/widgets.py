"""Thin wrapper over ipywidgets: interactive sliders in Jupyter/Colab, a plain call with defaults otherwise."""
from __future__ import annotations
from typing import Callable, Dict

try:
    import ipywidgets as _w
    HAVE_WIDGETS = True
except Exception:  # pragma: no cover - depends on environment
    _w = None
    HAVE_WIDGETS = False


def interactive(func: Callable, controls: Dict[str, tuple]):
    """controls: name -> (min, max, step, default) for sliders, or (option_list, default) for dropdowns,
    or (bool,) default checkbox. Returns the widget when ipywidgets is available, else runs once with defaults."""
    defaults, specs = {}, {}
    for k, v in controls.items():
        if len(v) == 4:
            lo, hi, st, d = v
            specs[k] = _w.FloatSlider(min=lo, max=hi, step=st, value=d, continuous_update=False,
                                     description=k, style={"description_width": "110px"},
                                     layout=_w.Layout(width="420px")) if HAVE_WIDGETS else None
            defaults[k] = d
        elif len(v) == 2:
            opts, d = v
            specs[k] = _w.Dropdown(options=opts, value=d, description=k) if HAVE_WIDGETS else None
            defaults[k] = d
        else:
            specs[k] = _w.Checkbox(value=v[0], description=k) if HAVE_WIDGETS else None
            defaults[k] = v[0]
    if HAVE_WIDGETS:
        out = _w.interactive_output(func, specs)
        ui = _w.VBox(list(specs.values()))
        from IPython.display import display
        display(ui, out)
        return ui
    func(**defaults)
    return None

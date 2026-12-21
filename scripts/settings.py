"""
The settings scripts/loop.py has chosen, in bench/params.json, and how a
script takes them on.

Each section names the settings of one step: "walls" for scripts/wallfit.py,
"ground" for the trees in the surface (scripts/surface.py), "roofs" for the
roof shapes (scripts/roofshapes.py and roofplanes.py). In "ground" and
"roofs" a setting is a constant of those scripts, by its own name, and
replaces the value written there; what is not named keeps it.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PARAMS = REPO / "bench" / "params.json"


def load(path=PARAMS):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def take_on(values, *modules):
    """Set each named constant on the modules that have it. Returns the names none of them has."""
    unknown = []
    for name, value in (values or {}).items():
        found = False
        for module in modules:
            if hasattr(module, name):
                setattr(module, name, type(getattr(module, name))(value))
                found = True
        if not found:
            unknown.append(name)
    return unknown

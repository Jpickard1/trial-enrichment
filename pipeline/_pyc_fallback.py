"""Let `spec_from_file_location(name, "X.py")` fall back to the cached bytecode when X.py is gone.

The eval adapters the embedders import (eval/adapters/{ethos,cehrbert,cehrgpt,cehr_common}.py)
are missing from the working tree and were never committed; only their __pycache__ files
survive.  Importing this module makes those imports resolve to the cached .pyc, so the embedders
run exactly the code that produced the stored embeddings.  It is a stop-gap: once the sources
are restored the fallback is never taken.
"""
from __future__ import annotations
import importlib.machinery, importlib.util, sys
from pathlib import Path

_orig = importlib.util.spec_from_file_location


def _spec(name, location=None, *a, **kw):
    p = Path(str(location)) if location is not None else None
    if p is not None and p.suffix == ".py" and not p.exists():
        # a module loaded from __pycache__ resolves its siblings relative to that directory
        cache = p.parent if p.parent.name == "__pycache__" else p.parent / "__pycache__"
        pyc = cache / f"{p.stem}.{sys.implementation.cache_tag}.pyc"
        if pyc.exists():
            if str(cache.parent) not in sys.path:
                sys.path.append(str(cache.parent))      # so `from base import ...` still resolves
            print(f"[pyc-fallback] {p.name} missing; loading {pyc}", file=sys.stderr)
            return _orig(name, str(pyc), loader=importlib.machinery.SourcelessFileLoader(name, str(pyc)))
    return _orig(name, location, *a, **kw)


importlib.util.spec_from_file_location = _spec

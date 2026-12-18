"""Run a module of rfpii_nn in isolated mode, from anywhere:

    python3 -I nn/run.py rfpii_nn.corpus sample ...

`-I` keeps the current folder, PYTHONPATH and the user's site-packages off
the import path (a planted `json.py` next to the data can't run); this
puts back only the folder this file is in, which holds the code.
"""
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if len(sys.argv) < 2:
    sys.exit("usage: python3 -I nn/run.py rfpii_nn.MODULE [ARGS...]")
mod = sys.argv[1]
if not mod.startswith("rfpii_nn."):
    sys.exit("only rfpii_nn modules")
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)

# Hybrid Shallow-Water Solver

Code accompanying the undergraduate thesis *Comparing and Coupling Fixed-Step
Godunov and Neural Solvers for the One-Dimensional Shallow Water Equations*.

The experiments compare full-grid Godunov, an eight-step neural solver, and
a conservative coupling of the two methods on one-dimensional dam breaks.

## Reproduce the dam-break comparison

Use Python 3.12 and a C compiler available as `gcc`.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests/shallow_water -q
python -m shallow_water.macro8_spatial_dam --out outputs/spatial_dam.json
```

[Methods, weights, and benchmark results](reports/shallow_water_macro8/README.md)

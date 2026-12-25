# Worked examples

Install the package from the project root, then run in this order:

```bash
python -m pip install .
python examples/simulated_ordinal_data.py
python examples/fit_ordinal_pnm.py
python examples/act_of_god_example.py
```

The first script writes `simulated_model.json` and `simulated_ordinal_data.csv`,
which are inputs to the second script. The third script is a self-contained
synthetic R/S illustration. All generated observations are synthetic.

For a one-command run on Unix-like systems, use `bash examples/run_all.sh`.

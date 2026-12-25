#!/usr/bin/env bash
set -euo pipefail
python examples/simulated_ordinal_data.py
python examples/fit_ordinal_pnm.py
python examples/act_of_god_example.py

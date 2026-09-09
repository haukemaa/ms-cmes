
This repository contains code to reproduce the results of the AISTATS 2026 paper titled "Constrained Bayesian Optimisation with Multiple Information Sources".

---

├── README.md               # This file
├── benchmark_problems/     # Containing the benchmark problems and multi-source extension
├── experiments/            # 
├────── configs/            # Configuration files for experiments
├────── logs/               # Log files during execution
├────── outputs/            # Location for saving output files
├────── run_benchmark.py    # Read config and run experiments
├────── run_mscmes.py       # Run MS-CMES BO Loop
├── pbs_scripts/            # Configuration files for experiments
├────── generated/          # Generated .pbs files based on config files
├────── templates/          # .pbs-file template
├────── submit_all.py       # Submit all jobs based on config files 
├── src/                    # Source code (models, training routines, etc.)
├────── ms_models_miso.py   # MISO-like GP model
├────── ms_utils.py         # Utilities for MS-CMES
└────── mscmes_miso.py      # MS-CMES acquisition function 

---

## Running Experiments

### Option 1: Run Locally (for testing or small-scale experiments)

python experiments/run_mscmes.py 

import yaml
import torch
import argparse
import platform
from joblib import Parallel, delayed
import os, sys
from pathlib import Path

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

import benchmark_problems.benchmarks as bmp  # your benchmark definitions
from benchmark_problems.benchmark_ms_extension import extend_benchmark_to_multi_source
from experiments.run_mscmes import run_mscmes_bo_loop
import cocoex

def main(config_path):
    
    # Load config
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)


    method              = cfg["method"]
    benchmark_name      = cfg["benchmark_name"]
    additional_name     = cfg["additional_name"]
    n_init              = cfg["n_init"]
    max_hf_evals        = cfg["max_hf_evals"]
    max_total_evals     = cfg["max_total_evals"]
    batch_size          = cfg["batch_size"]
    n_experiments       = cfg["n_experiments"]
    lengthscale_scaling = cfg.get("lengthscale_scaling", True)
    level               = cfg["level"]
    n_cores             = cfg.get("cores", 1)
    hf_cost             = cfg["hf_cost"]
    tr_flag             = cfg.get("tr_flag", True)
    path                = cfg.get("path", ".")
    K                   = cfg.get("K", 32)
    bbob_id             = cfg.get("bbob_id", None)
    bbob_dim            = cfg.get("bbob_dim", 40)
    device              = cfg.get("device", 'cpu')

    device = torch.device(device)
    dtype = torch.double

    if benchmark_name == "bbob-constrained":

        problem_ids = [bbob_id] # Example function IDs, adjust as needed
        
        for id in problem_ids:
            
            suite = cocoex.Suite(
                'bbob-constrained','',f'dimensions:{bbob_dim} instance_indices:1'
            )
            
            problem = suite[id-1] 
            
            M = bmp.bbob_benchmark(problem=problem, dtype=dtype, device=device)
            
            benchmark_name = problem.id   

            run_mscmes_bo_loop(
                M, 
                max_hf_evals=max_hf_evals,
                max_total_evals=max_total_evals,
                batch_size=batch_size,
                n_init=n_init,
                n_experiments=n_experiments,
                path=path,
                benchmark_name=benchmark_name,
                additional_name=additional_name,
                ts_cost=hf_cost,
                tr_flag=tr_flag,
                lengthscale_scaling=lengthscale_scaling,
                K = K,
                dtype=dtype,
                device=device,
                n_cores=n_cores
            )
    else:
        
        if benchmark_name == "100dRosenbrock":
            M = bmp.rosenbrock_100d(dtype=dtype, device=device)
        elif benchmark_name == 'pressure_vessel':
            M = bmp.pressure_vessel(dtype=dtype, device=device)
        else:
            raise ValueError(f"Unknown benchmark: {benchmark_name}")

        M = extend_benchmark_to_multi_source(M, level=level)

        if method == "mscmes":
            run_mscmes_bo_loop(
                M, 
                max_hf_evals=max_hf_evals,
                max_total_evals=max_total_evals,
                batch_size=batch_size,
                n_init=n_init,
                n_experiments=n_experiments,
                path=path,
                benchmark_name=benchmark_name,
                additional_name=additional_name,
                ts_cost=hf_cost,
                tr_flag=tr_flag,
                lengthscale_scaling=lengthscale_scaling,
                K = K,
                dtype=dtype,
                device=device,
                n_cores=n_cores
            )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    main(args.config)
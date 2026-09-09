import gpytorch
import torch
import os
import sys
from pathlib import Path
from botorch.models.cost import AffineFidelityCostModel

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

import benchmark_problems.benchmarks as bmp
from benchmark_problems.benchmark_ms_extension import * 
from botorch.models import MultiTaskGP
from src.mscmes_miso import *
from src.ms_utils import *
import cocoex

gpytorch.settings.cholesky_jitter._set_value

SMOKE_TEST = os.environ.get("SMOKE_TEST")

def run_mscmes_bo_loop(
        M,                          # Numerical model to optimise
        max_ts_evals,               # Maximum number of target source evaluations
        batch_size,                 # Batch size
        n_init,                     # Initial samples 
        n_experiments,              # Number of total experiments
        ts_cost,                    # Target source cost
        tr_flag=True,               # Use trust region or not
        K=10,                       # Number of MC samples
        dtype=torch.double,         # choose the data type
        device=torch.device('cpu'), # choose the device cpu/gpu
        ):
        
    
    # list of normalised source indeces
    source_list = [0.0, 1.0]

    for _ in range(n_experiments):

        train_X, train_Y, train_C = compute_doe(
            model=M, nts=n_init, nas=(5*n_init), source_list=source_list
            )

        cost_model = AffineFidelityCostModel(
            fidelity_weights    = {(train_X.shape[1]-1): ts_cost}, 
            fixed_cost          = 1 
            )
        cost_aware_utility = InverseCostWeightedUtility(cost_model=cost_model)

        tr_state = TrustRegionState(dim=train_X.shape[-1]-1, batch_size=batch_size,tkwargs={"device": device, "dtype": dtype})
        tr_state = update_state(state=tr_state, X=train_X, Y=train_Y, C=train_C)
        
        #current_cost = cost_model(train_X).sum()
        ts_evals = (train_X[:,-1] == source_list[-1]).sum().item()
        as_evals = (train_X[:,-1] == source_list[-2]).sum().item()
        total_evals = as_evals + ts_evals

        fidelity_idx = train_X.shape[-1]
            
        while ts_evals < max_ts_evals:
            
            print("Construct GP models...")
            model, C_model = get_all_models_miso(
                train_X=train_X,
                train_Y=train_Y,
                train_C=train_C,
                M=M,
                source_list=source_list
                )
                
            if tr_flag:
                bounds = get_tr_bounds(state=tr_state,X=train_X,Y=train_Y,C=train_C)  
            else: 
                bounds = torch.stack([torch.zeros_like(train_X[0,:]), torch.ones_like(train_X[0,:])],dim=0).to(dtype=dtype, device=device)
            
            candidate_set = bounds[0] + (bounds[1] - bounds[0]) * torch.rand(2048, M.bounds.size(1)+1, device=bounds.device, dtype=bounds.dtype)
            
            qMSCMES = qMultiSourceConstrainedMaxEntropySearch(
                model=model, 
                constraint_models=C_model,
                candidate_set=candidate_set,
                num_mv_samples=K,
                num_fantasies=1,
                project=project_callable,
                expand=expand_callable,
                cost_aware_utility=cost_aware_utility
                )
            
            X_next = get_new_candidate_batch(
                acqf=qMSCMES,
                bounds=bounds,
                fixed_features_list=[{fidelity_idx-1: 0.0}, {fidelity_idx-1: 1.0}],
                batch_size=batch_size,
                num_restarts=2,
                raw_samples=200
                )
            
            X_next = maintain_nested_D(X_next=X_next,source_list=source_list)
            
            print("Evaluate new candidates...")
            # Evaluate both the objective and constraints for the selected candidaates
            Y_next = torch.tensor([], dtype=dtype, device=device)
            C_next = torch.tensor([], dtype=dtype, device=device)

            for x in X_next:
                y, c        = M.eval_objective(x), M.eval_constraints(x)
                Y_next      = torch.cat((Y_next,y.unsqueeze(-1)),dim=0)
                C_next      = torch.cat((C_next,c.unsqueeze(-1)),dim=1)
            Y_next = Y_next.unsqueeze(-1)
            C_next = C_next.T 
           
            train_X     = torch.cat((train_X, X_next), dim=0)
            train_Y     = torch.cat((train_Y, Y_next), dim=0)
            train_C     = torch.cat((train_C, C_next), dim=0)

            tr_state = update_state(state=tr_state, X=X_next, Y=Y_next, C=C_next)  

            ts_evals = (train_X[:,-1] == source_list[-1]).sum().item()
            as_evals = (train_X[:,-1] == source_list[-2]).sum().item()
            total_evals = as_evals+ts_evals
            print(f"{as_evals} LF evaluations, {ts_evals} HF evaluations, {total_evals} Total, TR: {tr_state.length}")

            print_feasible_or_violation(train_X, train_Y, train_C)

if __name__ == '__main__':

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.double

    path = os.path.dirname(os.path.realpath(__file__))       

        
    bbob_dim = 40
    problem_ids = [39] # https://numbbo.github.io/coco-doc/bbob-constrained/functions.pdf

    suite = cocoex.Suite(
        f'bbob-constrained','',f'dimensions: {bbob_dim} instance_indices:1'
        )
    
    # loop over all problems in the suite
    for id in problem_ids:
        
        M = bmp.bbob_benchmark(problem=suite[id-1],dtype=dtype, device=device) # need to substract 1 here due to python indexingice)
        M = extend_benchmark_to_multi_source(M, level='weak')
        
        run_mscmes_bo_loop(
            M, 
            max_ts_evals=500, 
            batch_size=5, 
            n_init=10, 
            n_experiments=5, 
            ts_cost=0.001,
            dtype=torch.double, 
            device=torch.device('cpu'), 
        )








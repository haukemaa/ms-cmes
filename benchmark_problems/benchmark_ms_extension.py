import torch
import numpy as np

class extend_benchmark_to_multi_source:

    def __init__(self, 
                 M,
                 distortion_type: str = 'oscillation',
                 level: str = 'weak',  # 'strong', 'weak', or 'uncorrelated'
                 min_reference_value: float = 1e-3,
                 seed: int = 42):
        '''
        Wraps a benchmark problem M to provide an auxiliary source variant.

        distortion_type: 'bias', 'oscillation', or 'approximation'
        relative_fraction: how large distortions are relative to the problem's scale
        '''
        self.M = M
        self.eval_orig_objective = M.eval_objective
        self.eval_orig_constraints = M.eval_constraints

        self.distortion_type = distortion_type
        self.min_reference_value = min_reference_value

        self.num_constraints = M.num_constraints
        self.dim = M.dim
        self.name = M.name
        self.best_value = M.best_value
        self.bounds = M.bounds 
        self.level = level

        self.objective_scale = self._estimate_problem_scale()
        self.constraint_scales = self._estimate_constraint_scales()

        np.random.seed(seed)


    def _estimate_problem_scale(self):
        # Fall back to empirical mean magnitude
        xs = torch.rand(100, self.dim)
        ys = torch.abs(torch.tensor([self.eval_orig_objective(x) for x in xs]))
        return torch.mean(ys)
    
    def _estimate_constraint_scales(self):
        xs = torch.rand(100, self.dim)
        cs = torch.stack([self.eval_orig_constraints(x) for x in xs])  # shape: (100, num_constraints)
        cs = cs.abs()
        # For each constraint, take mean or min_reference_value if too small
        scales = torch.mean(cs, dim=0)
        scales = torch.maximum(scales, torch.tensor(self.min_reference_value, dtype=scales.dtype))
        return scales

    def _input_dependent_term(self, x):
        return torch.sin(2 * torch.pi * torch.sum(x) / self.dim)

    def eval_as_objective_and_constraint(self, x):
        y = self.eval_orig_objective(x)
        c = self.eval_orig_constraints(x)
        
        # Level logic
        if self.level == 'strong':
            self.relative_fraction = 0.1
        elif self.level == 'weak':
            self.relative_fraction = 1.0
        elif self.level == 'uncorrelated':
            rand_func = torch.sin(5 * x).sum(dim=-1) + torch.cos(3 * x).sum(dim=-1)
            y_new = rand_func * self.objective_scale
            c_new = torch.sin(5 * x.sum()) * torch.rand(1) * self.constraint_scales
            # For constraints, just return original constraints (or you can randomize similarly)
            return y_new, c_new
        
        distortion_mag = self.relative_fraction * self._estimate_problem_scale()
        constraint_distortion_mag = self.relative_fraction * self._estimate_constraint_scales()
        signal = self._input_dependent_term(x)

        if self.distortion_type == 'bias':
            y_new = y + distortion_mag * signal
            c_new = c + constraint_distortion_mag * signal

        elif self.distortion_type == 'oscillation':
            osc = 1 + (distortion_mag / max(abs(y), self.min_reference_value)) * signal
            y_new = y * osc
            # For each constraint, use its own scale
            c_new = torch.empty_like(c)
            for i in range(len(c)):
                osc_c = 1 + (constraint_distortion_mag[i] / max(abs(c[i]), self.min_reference_value)) * signal
                c_new[i] = c[i] * osc_c

        else:
            raise ValueError(f"Unknown distortion_type: {self.distortion_type}")

        return y_new, c_new

    def eval_objective(self,x):
        if int(x[-1]) == 1:
            return self.eval_orig_objective(x[:-1])
        else:
            y,_ = self.eval_as_objective_and_constraint(x[:-1])
            return y
    
    def eval_constraints(self,x):
        if int(x[-1]) == 1:
            return self.eval_orig_constraints(x[:-1])
        else:
            _,c = self.eval_as_objective_and_constraint(x[:-1])
            return c      
import botorch
import torch
import math
import numpy as np
from botorch.utils.transforms import unnormalize, normalize

def check_inputs(x):
    # otherwise unnormalised x's not within bounds
    assert x.min()>=0.0 and x.max()<=1.0

class pressure_vessel():
    '''
    Pressure Vessel Problem
    '''
    def __init__(
            self,
            dtype,
            device
            ):
        
        from botorch.test_functions import PressureVessel
        self.fun = PressureVessel(negate=True).to(dtype=dtype, device=device)
        
        self.best_value = 5868.764836
        self.dim = self.fun.dim
        self.lb, self.ub = self.fun.bounds
        self.bounds = self.fun.bounds
        self.num_constraints = self.fun.num_constraints
        self.name = 'pressurevessel'

    def objective(self,x):
        x[0] = round_nearest(x[0], increment=0.0625, bounds=self.bounds[0])
        x[1] = round_nearest(x[1], increment=0.0625, bounds=self.bounds[1])
        t = 0.6224 * x[0] * x[2] * x[3] \
                + 1.7781 * x[1] * x[2]**2 \
                + 3.1661 * x[0]**2 * x[3] \
                + 19.84 * x[0]**2 * x[2]
        return torch.tensor(t).clone().detach()

    def constraints(self,x,num_add_constraints=100):
        c1 = -x[0] + 0.0193*x[2]
        c2 = -x[1] + 0.00954*x[2]
        c3 = -torch.pi * x[2]**2 * x[3] - (4/3) * torch.pi * x[2]**3 + 1296000
        c4 = x[3] - 240 
        c = (c1, c2, c3, c4) 
        return torch.tensor(c).clone().detach()

    def eval_objective(self,x):
        """This is a helper function we use to unnormalize and evalaute a point"""
        check_inputs(x)
        return -self.objective(unnormalize(x, self.fun.bounds))

    def eval_constraints(self,x):
        check_inputs(x)
        return self.constraints(unnormalize(x, self.fun.bounds))
    
class rosenbrock_100d():

    def __init__(
        self,
        dtype,
        device
        ):
    
        from botorch.test_functions import Ackley
        
        self.dim = 100
        self.best_value = 0.0
        self.bounds = torch.ones((2, self.dim), dtype=dtype, device=device)
        self.bounds[0, :] = -2.0
        self.bounds[1, :] = 2.0
        self.lb, self.ub = self.bounds
        self.num_constraints = 2
        self.name = 'rosenbrock_100d'

    def objective(self, x):
        # x: (..., dim)
        if x.ndim == 1:
            x = x.unsqueeze(0)
        return torch.sum(100.0 * (x[..., 1:] - x[..., :-1] ** 2) ** 2 + (1 - x[..., :-1]) ** 2, dim=-1)[0]

    def eval_objective(self,x):
        """This is a helper function we use to unnormalize and evalaute a point"""
        return -self.objective(unnormalize(x, self.bounds))

    def constraints(self,x):

        g1 = x.sum()
        g2 = torch.norm(x, p=2) - 30
        g = (g1,g2)

        return torch.tensor(g).clone().detach()

    def eval_constraints(self,x):
        return self.constraints(unnormalize(x, self.bounds))
    
class bbob_benchmark():
    """
    BBOB Benchmark Wrapper
    """
    def __init__(self, problem, dtype, device):
        """
        Args:
            problem: An instance from a filtered BBOB suite, with attributes:
                - upper_bounds
                - lower_bounds
                - dimension
                - constraints(x)
                - __call__(x) for objective
            dtype: torch dtype
            device: torch device
        """
        self.problem = problem
        self.dim = problem.dimension
        self.lb = torch.tensor(problem.lower_bounds, dtype=dtype, device=device)
        self.ub = torch.tensor(problem.upper_bounds, dtype=dtype, device=device)
        self.bounds = torch.stack([self.lb, self.ub])
        self.num_constraints = problem.number_of_constraints
        self.name = getattr(problem, "name", "bbob")
        self.best_value = None  # Unknown for general BBOB

    def objective(self, x):
        # x should be a torch tensor
        # BBOB expects numpy input
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)
        return torch.tensor(self.problem(x_np), dtype=x.dtype, device=x.device)

    def constraints(self, x):
        # x should be a torch tensor
        x_np = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.array(x)
        c = self.problem.constraint(x_np)
        return torch.tensor(c, dtype=x.dtype, device=x.device)

    def eval_objective(self, x):
        check_inputs(x)
        # unnormalize to original bounds
        xx = unnormalize(x, self.bounds)
        return -self.objective(xx)

    def eval_constraints(self, x):
        check_inputs(x)
        xx = unnormalize(x, self.bounds)
        return self.constraints(xx)

def round_nearest(X, increment: float, bounds: tuple[float, float] | None ):
    r"""Rounds the input tensor to the nearest multiple of `increment`.

    Args:
        X: The input to be rounded.
        increment: The increment to round to.
        bounds: An optional tuple of two floats representing the lower and upper
            bounds on `X`. If provided, this will round to the nearest multiple
            of `increment` that lies within the bounds.

    Returns:
        The rounded input.
    """
    X_round = torch.round(X / increment) * increment
    if bounds is not None:
        X_round = torch.where(X_round < bounds[0], X_round + increment, X_round)
        X_round = torch.where(X_round > bounds[1], X_round - increment, X_round)
    return X_round


    


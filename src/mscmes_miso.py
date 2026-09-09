#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Adapted from: publicly available code under MIT licence.
# Original authors: Meta Platforms, Inc. (see LICENSE)
# https://github.com/meta-pytorch/botorch/

r"""
Acquisition functions for Multi-Source Max-value Entropy Search (MS-CMES)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from copy import deepcopy
from math import log
import math

import numpy as np
import torch
from botorch.acquisition.acquisition import AcquisitionFunction, MCSamplerMixin
from botorch.acquisition.cost_aware import InverseCostWeightedUtility
from botorch.acquisition.objective import PosteriorTransform
from botorch.models.cost import AffineFidelityCostModel
from botorch.models.model import Model
from botorch.models.utils import check_no_nans
from botorch.sampling.normal import SobolQMCNormalSampler
from botorch.utils.transforms import match_batch_shape, t_batch_mode_transform
from botorch.acquisition import qMaxValueEntropy

from scipy.optimize import brentq
from scipy.stats import norm
from torch import Tensor

from typing import Callable, Optional
from scipy.stats import ecdf, invgauss
from dataclasses import dataclass

CLAMP_LB = 1.0e-8

class qMultiSourceConstrainedMaxEntropySearch(AcquisitionFunction):
    r"""
    Multi-Source Max-value Entropy Search (MS-CMES).
    """
    def __init__(
        self,
        model: Model,
        constraint_models: Model,
        candidate_set: Tensor,
        project: Callable[[Tensor], Tensor],
        expand: Callable[[Tensor], Tensor],
        num_fantasies: int = 8,
        num_mv_samples: int = 10,
        num_y_samples: int = 128,
        cost_aware_utility: Optional[InverseCostWeightedUtility] = None,
        X_pending: Tensor | None = None,
        maximize: bool = True
    ) -> None:
        r"""
        Args:
            model: A fitted single-outcome model.
            constraint_model: List of fitted models for each constraint.
            candidate_set: A `n x d` Tensor including `n` candidate points to
                discretize the design space, which will be used to sample the
                max values from their posteriors.
            project: A callable mapping a `batch_shape x q x d` tensor of design
                points to a tensor of the same shape projected to the desired
                target set (e.g. the target fidelities in case of multi-fidelity
                optimization).
            expand: A callable mapping a `batch_shape x q x d` input tensor to
                a `batch_shape x (q + q_e)' x d`-dim output tensor, where the
                `q_e` additional points in each q-batch correspond to
                additional ("trace") observations.
            num_fantasies: Number of fantasies to generate. The higher this
                number the more accurate the model (at the expense of model
                complexity and performance) and it's only used when `X_pending`
                is not `None`.
            num_mv_samples: Number of max value samples.
            num_y_samples: Number of posterior samples at specific design point `X`.
            cost_aware_utility: A CostAwareUtility computing the cost-transformed
                utility from a candidate set and samples of increases in utility.
            maximize: If True, consider the problem a maximization problem.
        """
        
        super().__init__(model=model)
        MCSamplerMixin.__init__(
            self,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([num_y_samples])),
        )

        self.constraint_models  = constraint_models
        self.candidate_set      = candidate_set
        self.expand             = expand
        self.project            = project
        self._cost_sampler      = None
        self.X_pending          = None 
        self.use_gumbel         = False
        self.maximize           = maximize
        self.num_mv_samples     = num_mv_samples
        
        self.fantasies_sampler = SobolQMCNormalSampler(
            sample_shape=torch.Size([num_fantasies])
        )
        self.num_fantasies      = num_fantasies
        
        # used for `fantasize()` when setting `X_pending`
        self._init_model        = model  
        self._init_c_model      = constraint_models

        if cost_aware_utility is None:
            cost_model = AffineFidelityCostModel(fidelity_weights={-1: 1.0})
            cost_aware_utility = InverseCostWeightedUtility(cost_model=cost_model)
        self.cost_aware_utility = cost_aware_utility
        self._cost_sampler = None

        self._sample_max_values(num_mv_samples)
        self.set_X_pending(X_pending)  # this did not happen in the super constructor
        

    @property
    def cost_sampler(self):
        return self._cost_sampler
    

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        r"""Set pending points.

        Informs the acquisition function about pending design points,
        fantasizes the model on the pending points and draws max-value samples
        from the fantasized model posterior.

        Args:
            X_pending: `m x d` Tensor with `m` `d`-dim design points that have
                been submitted for evaluation but have not yet been evaluated.
        """
        if X_pending is not None:
            self.X_pending = X_pending.detach()
            # fantasize the model and use this as the new model
            self.model = self._init_model.fantasize(
                X=X_pending.detach(),
                sampler=self.fantasies_sampler,
            )
            self.constraint_models = self._init_c_model.fantasize(
                X=X_pending.detach(),
                sampler=self.fantasies_sampler,
            )
        else:
            self.X_pending = None
            self.model = self._init_model
            self.constraint_models = self._init_c_model

    #@t_batch_mode_transform() 
    def forward(self, X: Tensor) -> Tensor:
        r"""Evaluates `qMultiSourceConstrainedMaxvalueEntropySearch` at the design points `X`

        Args:
            X: A `batch_shape x 1 x d`-dim Tensor of `batch_shape` t-batches
                with `1` `d`-dim design point each.

        Returns:
            A `batch_shape`-dim Tensor of MS-CMES values at the design points `X`.
        """
        X = X.unsqueeze(-2) if X.ndim == 2 else X  # [batch_shape x 1 x d]
        
        acq = self.compute_ms_cmes(
            X=X.unsqueeze(-3),
            f_star=torch.transpose(self.posterior_max_values, 0, 1)
            )
        
        acq = self.cost_aware_utility(X=X, deltas=acq, sampler=self.cost_sampler)

        return acq # [batch_shape]
    
    def compute_ms_cmes(self, X, f_star):

        normal = torch.distributions.Normal(
            torch.zeros(1, device=X.device, dtype=X.dtype),
            torch.ones(1, device=X.device, dtype=X.dtype),
        )
    
        X_target_source = self.project(X)  # [batch_shape x 1 x d] X at target source
        X_all = torch.cat((X, X_target_source), dim=-2) # [batch_shape x 2 x d] X at target and auxiliary source

        # Compute the posterior, posterior mean, variance without noise
        # `_m` and `_M` in the var names means the current and the max fidelity.
        posterior = self.model.posterior(
            X_all, 
            observation_noise=False, 
            posterior_transform=None
        )

        posterior_c = self.constraint_models.posterior(
            X=X_all, 
            observation_noise=False
            ) 
        
        ## ----- COMPUTE OBJECTIVE -----

        mean_m = posterior.mean.mean(dim=-3).unsqueeze(-3)[...,-2,0]            # [batch_shape x 1]
        mean_M      = posterior.mean.mean(dim=-3).unsqueeze(-3)[...,-1,0]       # [batch_shape x 1]
        variance_M  = posterior.variance.mean(dim=-3).unsqueeze(-3)[...,-1,0]   # [batch_shape x 1]
 
        # OBJECTIVE
        gamma_f_M = (f_star - mean_M) / variance_M.sqrt().clamp_min(CLAMP_LB)   # [batch_shape x s_M]
        cdf_mvs = normal.cdf(gamma_f_M)                                         # [batch_shape x s_M]
        pdf_mvs = torch.exp(normal.log_prob(gamma_f_M))                         # [batch_shape x s_M]
        ratio = pdf_mvs / cdf_mvs.clamp_min(CLAMP_LB)                           # [batch_shape x s_M]      
        Delta = ratio * (gamma_f_M + ratio)                                     # [batch_shape x s_M]
        rho2 = self.model.compute_rho(X).squeeze(-1)                            # [1]
        variance_m_corr = variance_M * (1 - rho2 * Delta)                       # [batch_shape x s_M]

        ## ----- COMPUTE CONSTRAINTS -----

        mean_c_m        = posterior_c.mean.mean(dim=-3)[:,-2,:].unsqueeze(-2)       # [batch_shape x 1 x num_cons] -> mean over fantasies
        variance_c_M    = posterior_c.variance.mean(dim=-3)[:,-1,:].unsqueeze(-2)   # [batch_shape x 1 x num_cons]
        mean_c_M        = posterior_c.mean.mean(dim=-3)[:,-1,:].unsqueeze(-2)       # [batch_shape x 1 x num_cons]

        normalized_mvs = (torch.zeros_like(f_star).unsqueeze(-1) - mean_c_M) / variance_c_M.sqrt() # [batch_shape x s_M x num_cons]
        cdf_mvs = normal.cdf(normalized_mvs)
        pdf_mvs = torch.exp(normal.log_prob(normalized_mvs))
        ratio = pdf_mvs / cdf_mvs.clamp_min(CLAMP_LB)  
        Delta = ratio * (normalized_mvs + ratio)
        rho2_c = torch.stack([model.compute_rho(X) for model in self.constraint_models.models]).squeeze(-1).squeeze(-1).T
        variance_c_m_corr = variance_c_M * (1 - rho2_c.unsqueeze(-2) * Delta)       # [batch_shape x s_M x num_cons]

        ## ----- CHECK FOR NaNs

        check_no_nans(mean_m)
        check_no_nans(variance_m_corr) 
        check_no_nans(mean_c_m)
        check_no_nans(variance_c_m_corr)

        ## ----- COMPUTE ALPHA
             
        p_c_feas = feasibility_probability(mean_c_m, variance_c_m_corr.sqrt())
        p_c_feas_prod = p_c_feas.prod(dim=-1) # [batch_shape x s_M]
        
        gamma_f = (f_star - mean_m) / variance_m_corr.sqrt().clamp_min(CLAMP_LB) # [batch_shape x s_M]
        p_f = normal.cdf(gamma_f)  # P(f(x,s) <= f*)
        p_f_bar = 1-p_f
        
        Z = (1 - p_f_bar * p_c_feas_prod)  # [batch_shape x s_M] 
        
        acq = -Z.clamp_min(CLAMP_LB).mean(dim=-1).log().squeeze(-1) # [batch_shape x 1]
        
        return acq


    def _sample_max_values(
        self, num_samples: int, X_pending: Tensor | None = None
    ) -> None:
        r"""Draw samples from the posterior over maximum values on a discrete set.

        These samples are used to compute Monte Carlo approximations of expectations
        over the posterior over the FEASIBLE function maximum. This function sets
        `self.posterior_max_values`.

        Args:
            num_samples: The number of samples to draw.
            X_pending: A `m x d`-dim Tensor of `m` design points that have been
                submitted for function evaluation but have not yet been evaluated.

        Returns:
            A `num_samples x num_fantasies` Tensor of posterior max value samples
            (`num_fantasies=1` for non-fantasized models).
        """

        sample_max_values = self._sample_feasible_min_value_Thompson
        candidate_set = self.candidate_set

        with torch.no_grad():
            if X_pending is not None:
                # Append X_pending to candidate set
                X_pending = match_batch_shape(X_pending, self.candidate_set)
                candidate_set = torch.cat([self.candidate_set, X_pending], dim=0)

            # project the candidate_set to the highest fidelity,
            # which is needed for the multi-fidelity MES
            candidate_set = self.project(candidate_set)


            self.posterior_max_values = sample_max_values(
                model=self.model,
                constraint_models=self.constraint_models,
                candidate_set=candidate_set,
                num_samples=self.num_mv_samples
            )

    def _sample_feasible_min_value_Thompson(
        self,
        model: Model,
        constraint_models: list[Model],
        candidate_set: Tensor,
        num_samples: int,
        posterior_transform: PosteriorTransform | None = None,
    ) -> Tensor:
        """
        Samples the feasible min values by discrete Thompson sampling,
        falling back to minimum total constraint violation if needed.

        candidate_set are samples projected to highest fidelity, using 
        project function

        Returns:
            A `num_samples x num_fantasies` Tensor of feasible (or best infeasible)
            posterior min value samples.
        """
        
        # posterior on highest fidleity
        posterior = model.posterior(candidate_set, posterior_transform=posterior_transform)
        obj_samples = posterior.rsample(torch.Size([num_samples]))  # [S x N x F]

        num_fantasies = obj_samples.shape[-1]

        # Sample constraints
        c_post = constraint_models.posterior(candidate_set) # [K x S x N x F]
        constraint_samples = c_post.rsample(torch.Size([num_samples]))  # [K x S x N x F]

        # Compute feasibility mask
        feas_mask = (constraint_samples <= 0).all(dim=-1).unsqueeze(-1)  # [S x N x F]

        # Mask objective samples
        masked_obj_samples = obj_samples.clone()
        masked_obj_samples[~feas_mask] = -float('inf')

        # Compute total constraint violation (sum of ReLU violations)
        total_violation = torch.relu(constraint_samples).sum(dim=-1).unsqueeze(-1)  # [S x N x F]

        # Get indices of feasible or least-infeasible points
        min_values = torch.empty(obj_samples.shape[0],obj_samples.shape[-1], device=obj_samples.device)
        for s in range(num_samples):
            for f in range(num_fantasies):
                feas_obj = masked_obj_samples[s,:,f]
                min_values[s,f] = feas_obj.max()  
                if feas_mask[s,:,f].any():
                    feas_obj = masked_obj_samples[s,:,f]
                    min_values[s,f] = feas_obj.max()        
                    if torch.isinf(min_values).any():
                        # there still might be some inf values from infeasible points
                        # if any, replace with points of minimum total violation
                        masked_total_violation = total_violation.clone()
                        masked_total_violation[masked_total_violation == 0] = float('inf')
                        least_infeasible_idx = masked_total_violation.argmin(dim=1)  # shape (S, F)
                        # Gather the corresponding objective values
                        least_infeasible_obj = obj_samples.gather(1, least_infeasible_idx.unsqueeze(1)).squeeze(1)  # (S, F)
                        # Replace inf entries in min_values with least infeasible objective
                        inf_mask = torch.isinf(min_values)
                        min_values[inf_mask] = least_infeasible_obj[inf_mask]
                else:
                    idx = total_violation[s,:,f].argmin()
                    min_values[s,f] = obj_samples[s,idx,f]

        return min_values # should be num_samples x num_fantasies



@dataclass
class TrustRegionState:  
    dim: int
    batch_size: int
    tkwargs: dict
    length: float = 1.6
    length_min: float = 0.5**7
    length_max: float = 1.6
    failure_counter: int = 0
    failure_tolerance: int = float("nan")  # Note: Post-initialized
    success_counter: int = 0
    success_tolerance: int = 10  # Note: The original paper uses 3
    lf_counter: int = 0
    lf_tolerance: int = float("nan")  # Note: The original paper uses 10
    best_value: float = -float("inf")
    best_constraint_values: Tensor = torch.ones(2) * torch.inf
    restart_triggered: bool = False

    def __post_init__(self):
        self.failure_tolerance = math.ceil(max([4.0 / self.batch_size, float(self.dim) / (2*self.batch_size)]))

def feasibility_probability(mean: Tensor, std: Tensor) -> Tensor:
    """Compute feasibility probability Pr(c(x) <= 0) under Gaussian posterior."""
    from torch.distributions.normal import Normal
    normal = Normal(loc=0.0, scale=1.0)
    return normal.cdf(-mean / std.clamp_min(CLAMP_LB))

def get_best_index_for_batch(X: Tensor, Y: Tensor, C: Tensor):

    ts_mask = (X[..., -1] == 1.0)
    X, Y, C = X[ts_mask], Y[ts_mask], C[ts_mask]

    if ts_mask.sum() == 0:
        return ts_mask
    else: 
        """Return the index for the best point."""
        is_feas = (C <= 0).all(dim=-1)
        if is_feas.any():  # Choose best feasible candidate
            score = Y.clone()
            score[~is_feas] = -float("inf")
            return score.argmax()
        return C.clamp(min=0).sum(dim=-1).argmin()

def update_state(state, X, Y, C):
    
    ts_mask = (X[..., -1] == 1.0)
    X, Y, C = X[ts_mask], Y[ts_mask], C[ts_mask]

    # Pick the best point from the batch
    best_ind = get_best_index_for_batch(X=X, Y=Y, C=C)

    if best_ind.numel() > 0:
        y_next, c_next = Y[best_ind], C[best_ind]

        if (c_next <= 0).all():
            # At least one new candidate is feasible
            improvement_threshold = state.best_value + 1e-3 * math.fabs(state.best_value)
            if y_next > improvement_threshold or (state.best_constraint_values > 0).any():
                state.success_counter += 1
                state.failure_counter = 0
                state.best_value = y_next.item()
                state.best_constraint_values = c_next
            else:
                state.success_counter = 0
                state.failure_counter += 1
        else:
            # No new candidate is feasible
            total_violation_next = c_next.clamp(min=0).sum(dim=-1)
            total_violation_center = state.best_constraint_values.clamp(min=0).sum(dim=-1)
            if total_violation_next < total_violation_center:
                state.success_counter += 1
                state.failure_counter = 0
                state.best_value = y_next.item()
                state.best_constraint_values = c_next
            else:
                state.success_counter = 0
                state.failure_counter += 1

        # Update the length of the trust region according to the success and failure counters
        state = update_tr_length(state)
    else: 
        state.lf_counter += (~ts_mask).sum()

        
    return state

def update_tr_length(state):
    # Update the length of the trust region according to
    # success and failure counters
    # (Just as in original TuRBO paper)
    if state.success_counter == state.success_tolerance:  # Expand trust region
        state.length = min(2.0 * state.length, state.length_max)
        state.success_counter = 0
    elif state.failure_counter == state.failure_tolerance:  # Shrink trust region
        state.length /= 2.0
        state.failure_counter = 0

    if state.length < state.length_min:  # Restart when trust region becomes too small
        state.restart_triggered = True

    return state

def get_tr_bounds(state,X,Y,C): 
    
    ts_mask = (X[..., -1] == 1.0)
    X, Y, C = X[ts_mask], Y[ts_mask], C[ts_mask]
    
    assert X.min() >= 0.0 and X.max() <= 1.0 and torch.all(torch.isfinite(Y))

    # Create the TR bounds
    best_ind = get_best_index_for_batch(X=X, Y=Y, C=C)
    x_center = X[best_ind, :].clone()
    tr_lb = torch.clamp(x_center - state.length / 2.0, 0.0, 1.0)
    tr_ub = torch.clamp(x_center + state.length / 2.0, 0.0, 1.0)

    return torch.stack([tr_lb, tr_ub], dim=0)  # [2 x d]

        

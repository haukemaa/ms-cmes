from torch.quasirandom import SobolEngine
import torch
import gpytorch 
from torch import Tensor
from botorch.models import ModelListGP
from gpytorch.mlls.exact_marginal_log_likelihood import ExactMarginalLogLikelihood
from botorch.fit import fit_gpytorch_mll
from botorch.optim import optimize_acqf#, optimize_acqf_mixed
from botorch.exceptions import InputDataError, UnsupportedError
from .ms_models_miso import SingleTaskMisoGP

import warnings
from collections.abc import Callable

import torch
from botorch.acquisition.acquisition import (
    AcquisitionFunction,
    OneShotAcquisitionFunction,
)
from botorch.exceptions.errors import CandidateGenerationError
from botorch.exceptions.warnings import OptimizationWarning
from botorch.generation.gen import TGenCandidates
from botorch.optim.initializers import TGenInitialConditions

max_cholesky_size = float("inf")  # Always use Cholesky

def project_callable(X):
    Xp = X.clone()
    Xp[..., -1] = 1.0 
    return Xp

def expand_callable(X):
    return X

def get_initial_points(dim, nts, nas, source_list, nested, seed=0, dtype=torch.double, device = torch.device('cpu')):
    
    sobol = SobolEngine(dimension=dim, scramble=True, seed=seed)
    Xts = sobol.draw(n=nts).to(dtype=dtype, device=device) if nts > 0 else torch.tensor([])

    if nas == 0:
        f = torch.full((Xts.shape[0],1), fill_value=source_list[-1], dtype=torch.double)
        return torch.cat((Xts,f),dim=1)

    if nested:
        # For each TS sample, create its AS counterpart at the same location
        X_init = []
        for i in range(Xts.shape[0]):
            X_init.append(torch.cat((Xts[i].unsqueeze(0), torch.tensor([[source_list[-1]]], dtype=dtype, device=device)), dim=1))
            X_init.append(torch.cat((Xts[i].unsqueeze(0), torch.tensor([[source_list[-2]]], dtype=dtype, device=device)), dim=1))
        X_init = torch.cat(X_init, dim=0)
    else:
        Xas = sobol.draw(n=nas).to(dtype=dtype, device=device)
        X_init = torch.cat((Xas, Xts), dim=0)
        f = torch.cat(
            (
                torch.full((Xas.shape[0],1), fill_value=source_list[-2], dtype=torch.double),
                torch.full((Xts.shape[0],1), fill_value=source_list[-1], dtype=torch.double)
            ), 
            dim=0
        )
        X_init = torch.cat((X_init, f), dim=1)

    if nas>nts:
        Xas = sobol.draw(n=nas-nts).to(dtype=dtype, device=device)
        f = torch.full((Xas.shape[0],1), fill_value=source_list[-2], dtype=torch.double)
        Xas = torch.cat((Xas,f),dim=1)
        X_init = torch.cat((X_init,Xas),dim=0)

    return X_init

def maintain_nested_D(X_next, source_list):
    """
    For each TS sample in X_next (last dim == ts_value), 
    insert its AS counterpart (last dim == as_value) directly beneath it.
    """
    new_X = []
    for x in X_next:
        new_X.append(x)
        if x[-1].item() == source_list[-1]:
            x_as = x.clone()
            x_as[-1] = source_list[-2]
            new_X.append(x_as)
    return torch.stack(new_X, dim=0)


def compute_doe(model, nts, nas, source_list, nested=True, seed = 0, dtype=torch.double, device = torch.device('cpu')):
    
    
    train_X = get_initial_points(dim=model.dim, nts=nts, nas=nas, source_list=source_list, nested=nested, seed=seed)

    train_Y = torch.tensor([], dtype=dtype, device=device)
    train_C = torch.tensor([], dtype=dtype, device=device)

    for x in train_X:
        y = model.eval_objective(x)
        c = model.eval_constraints(x)
        train_Y = torch.cat((train_Y,y.unsqueeze(-1)),dim=0)
        train_C = torch.cat((train_C,c.unsqueeze(-1)),dim=1)

    train_Y = train_Y.unsqueeze(-1)
    train_C = train_C.T

    return train_X, train_Y, train_C

def print_feasible_or_violation(train_X, train_Y, train_C):
    """
    For each point, return Y if all constraints are satisfied (c <= 0 for all c),
    else return the minimum total constraint violation (sum of positive parts).
    Additionally, print whether a feasible point was found and the best value.
    """
    target_source_mask = train_X[:, -1] == 1.0
    train_Y = train_Y[target_source_mask]
    train_C = train_C[target_source_mask]
    
    # train_C: (n_points, n_constraints)
    # train_Y: (n_points, 1) or (n_points,)
    constraint_violations = (train_C > 0) * train_C  # only positive parts
    total_violation = constraint_violations.sum(dim=1, keepdim=True)  # (n_points, 1)
    is_feasible = (train_C <= 0).all(dim=1, keepdim=True)  # (n_points, 1) boolean

    if is_feasible.any():
        # At least one feasible point
        feasible_Y = train_Y[is_feasible.squeeze(-1)]
        best_feasible = feasible_Y.max().item()
        print(f"Best feasible objective value: {best_feasible:.4f}")
    else:
        # No feasible point
        min_violation = total_violation.min().item()
        print(f"No feasible point found. Minimum total constraint violation: {min_violation:.4f}")


def get_fitted_model_miso(X,Y,n_sources):
    
    model = SingleTaskMisoGP(X,Y,n_sources)
    mll = ExactMarginalLogLikelihood(model.likelihood, model)
    
    with gpytorch.settings.max_cholesky_size(max_cholesky_size):
        try: 
            fit_gpytorch_mll(mll)
        except:
            model_opti = torch.optim.Adam(model.parameters(), lr=0.01)
            for _ in range(100):
                model_output = model(X)
                loss         = -mll(model_output,Y.squeeze(-1))
                # backprop
                loss.backward()
                model_opti.step()
                model_opti.zero_grad()

    return model

def get_all_models_miso(train_X, train_Y, train_C, M, source_list=[0,1]):
    """
    Fit all models (objective and constraints) based on the training data.
    
    Args:
        train_X: Training input tensor of shape (n_samples, n_features + 1).
        train_Y: Training output tensor of shape (n_samples, n_tasks).
        train_C: Training constraint tensor of shape (n_samples, n_constraints).
    
    Returns:
        A tuple of fitted models (objective_model, constraint_models).
    """
    
    # Fit objective model
    model = get_fitted_model_miso(train_X, train_Y, n_sources=len(source_list))
    # Fit constraint models sequentially
    C_model = []
    for i in range(M.num_constraints):
        constraint_model = get_fitted_model_miso(
            train_X,
            train_C[:, i].unsqueeze(-1),
            n_sources=len(source_list)
        )
        C_model.append(constraint_model)
    
    return model, ModelListGP(*C_model)

def get_new_candidate_batch(
    acqf,
    bounds,
    fixed_features_list,
    batch_size,
    num_restarts,
    raw_samples
):

    with (
        gpytorch.settings.fast_pred_var(True), 
        gpytorch.settings.max_cholesky_size(0),
        gpytorch.settings.detach_test_caches(True),
    ):
        X_next, _ = optimize_acqf_mixed(
            acq_function=acqf,
            bounds=bounds,
            fixed_features_list=fixed_features_list,
            q=batch_size,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            options={"batch_limit": 10, "maxiter": 150}
        )

    return X_next



#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Adapted from: publicly available code under MIT licence.
# Original authors: Meta Platforms, Inc. (see LICENSE)

# def optimize_acqf_mixed(
#     acq_function: AcquisitionFunction,
#     bounds: Tensor,
#     q: int,
#     num_restarts: int,
#     fixed_features_list: list[dict[int, float]],
#     raw_samples: int | None = None,
#     options: dict[str, bool | float | int | str] | None = None,
#     inequality_constraints: list[tuple[Tensor, Tensor, float]] | None = None,
#     equality_constraints: list[tuple[Tensor, Tensor, float]] | None = None,
#     nonlinear_inequality_constraints: list[tuple[Callable, bool]] | None = None,
#     post_processing_func: Callable[[Tensor], Tensor] | None = None,
#     batch_initial_conditions: Tensor | None = None,
#     return_best_only: bool = True,
#     gen_candidates: TGenCandidates | None = None,
#     ic_generator: TGenInitialConditions | None = None,
#     timeout_sec: float | None = None,
#     retry_on_optimization_warning: bool = True,
#     ic_gen_kwargs: dict | None = None,
# ) -> tuple[Tensor, Tensor]:
#     r"""Optimize over a list of fixed_features and returns the best solution.

#     This is useful for optimizing over mixed continuous and discrete domains.
#     For q > 1 this function always performs sequential greedy optimization (with
#     proper conditioning on generated candidates).

#     Args:
#         acq_function: An AcquisitionFunction
#         bounds: A `2 x d` tensor of lower and upper bounds for each column of `X`
#             (if inequality_constraints is provided, these bounds can be -inf and
#             +inf, respectively).
#         q: The number of candidates.
#         num_restarts:  Number of starting points for multistart acquisition
#             function optimization.
#         raw_samples: Number of samples for initialization. This is required
#             if `batch_initial_conditions` is not specified.
#         fixed_features_list: A list of maps `{feature_index: value}`. The i-th
#             item represents the fixed_feature for the i-th optimization. All
#             indices (`feature_index`) should be non-negative.
#         options: Options for candidate generation.
#         inequality constraints: A list of tuples (indices, coefficients, rhs),
#             with each tuple encoding an inequality constraint of the form
#             `\sum_i (X[indices[i]] * coefficients[i]) >= rhs`
#         equality constraints: A list of tuples (indices, coefficients, rhs),
#             with each tuple encoding an inequality constraint of the form
#             `\sum_i (X[indices[i]] * coefficients[i]) = rhs`
#         nonlinear_inequality_constraints: A list of tuples representing the nonlinear
#             inequality constraints. The first element in the tuple is a callable
#             representing a constraint of the form `callable(x) >= 0`. In case of an
#             intra-point constraint, `callable()`takes in an one-dimensional tensor of
#             shape `d` and returns a scalar. In case of an inter-point constraint,
#             `callable()` takes a two dimensional tensor of shape `q x d` and again
#             returns a scalar. The second element is a boolean, indicating if it is an
#             intra-point or inter-point constraint (`True` for intra-point. `False` for
#             inter-point). For more information on intra-point vs inter-point
#             constraints, see the docstring of the `inequality_constraints` argument to
#             `optimize_acqf()`. The constraints will later be passed to the scipy
#             solver. You need to pass in `batch_initial_conditions` in this case.
#             Using non-linear inequality constraints also requires that `batch_limit`
#             is set to 1, which will be done automatically if not specified in
#             `options`.
#         post_processing_func: A function that post-processes an optimization
#             result appropriately (i.e., according to `round-trip`
#             transformations).
#         batch_initial_conditions: A tensor to specify the initial conditions. Set
#             this if you do not want to use default initialization strategy.
#         return_best_only: If False, outputs the solutions corresponding to all
#             random restart initializations of the optimization. Setting this keyword
#             to False is only allowed for `q=1`. Defaults to True.
#         gen_candidates: A callable for generating candidates (and their associated
#             acquisition values) given a tensor of initial conditions and an
#             acquisition function. Other common inputs include lower and upper bounds
#             and a dictionary of options, but refer to the documentation of specific
#             generation functions (e.g gen_candidates_scipy and gen_candidates_torch)
#             for method-specific inputs. Default: `gen_candidates_scipy`
#         ic_generator: Function for generating initial conditions. Not needed when
#             `batch_initial_conditions` are provided. Defaults to
#             `gen_one_shot_kg_initial_conditions` for `qKnowledgeGradient` acquisition
#             functions and `gen_batch_initial_conditions` otherwise. Must be specified
#             for nonlinear inequality constraints.
#         timeout_sec: Max amount of time optimization can run for.
#         retry_on_optimization_warning: Whether to retry candidate generation with a new
#             set of initial conditions when it fails with an `OptimizationWarning`.
#         ic_gen_kwargs: Additional keyword arguments passed to function specified by
#             `ic_generator`

#     Returns:
#         A two-element tuple containing

#         - A tensor of generated candidates. The shape is
#             -- `q x d` if `return_best_only` is True (default)
#             -- `num_restarts x q x d` if `return_best_only` is False
#         - a tensor of associated acquisition values of dim `num_restarts`
#             if `return_best_only=False` else a scalar acquisition value.
#     """
#     if not return_best_only and q > 1:
#         raise NotImplementedError("`return_best_only=False` is only supported for q=1.")

#     if not fixed_features_list:
#         raise ValueError("fixed_features_list must be non-empty.")

#     if isinstance(acq_function, OneShotAcquisitionFunction):
#         if not hasattr(acq_function, "evaluate") and q > 1:
#             raise ValueError(
#                 "`OneShotAcquisitionFunction`s that do not implement `evaluate` "
#                 "are currently not supported when `q > 1`. This is needed to "
#                 "compute the joint acquisition value."
#             )

#     ic_gen_kwargs = ic_gen_kwargs or {}

#     if q == 1:
#         timeout_sec = timeout_sec / len(fixed_features_list) if timeout_sec else None
#         ff_candidate_list, ff_acq_value_list = [], []
#         num_candidate_generation_failures = 0
#         for fixed_features in fixed_features_list:
#             try:
#                 candidates, acq_values = optimize_acqf(
#                     acq_function=acq_function,
#                     bounds=bounds,
#                     q=q,
#                     num_restarts=num_restarts,
#                     raw_samples=raw_samples,
#                     options=options or {},
#                     inequality_constraints=inequality_constraints,
#                     equality_constraints=equality_constraints,
#                     nonlinear_inequality_constraints=nonlinear_inequality_constraints,
#                     fixed_features=fixed_features,
#                     post_processing_func=post_processing_func,
#                     batch_initial_conditions=batch_initial_conditions,
#                     ic_generator=ic_generator,
#                     return_best_only=False,  # here we always return all candidates
#                     # and filter later
#                     gen_candidates=gen_candidates,
#                     timeout_sec=timeout_sec,
#                     retry_on_optimization_warning=retry_on_optimization_warning,
#                     **ic_gen_kwargs,
#                 )
#             except CandidateGenerationError:
#                 # if candidate generation fails, we skip this candidate
#                 num_candidate_generation_failures += 1
#                 continue
#             ff_candidate_list.append(candidates)
#             ff_acq_value_list.append(acq_values)

#         if len(ff_candidate_list) == 0:
#             raise CandidateGenerationError(
#                 "Candidate generation failed for all `fixed_features`."
#             )
#         elif num_candidate_generation_failures > 0:
#             warnings.warn(
#                 f"Candidate generation failed for {num_candidate_generation_failures} "
#                 "combinations of `fixed_features`. To suppress this warning, make "
#                 "sure all equality/inequality constraints can be satisfied by all "
#                 "`fixed_features` in `fixed_features_list`.",
#                 OptimizationWarning,
#                 stacklevel=3,
#             )

#         ff_acq_values = torch.stack(ff_acq_value_list)
#         max_res = torch.max(ff_acq_values, dim=-1)
#         best_batch_idx = torch.argmax(max_res.values)
#         best_batch_candidates = ff_candidate_list[best_batch_idx]
#         best_acq_values = ff_acq_value_list[best_batch_idx]
#         if not return_best_only:
#             return best_batch_candidates, best_acq_values

#         best_idx = max_res.indices[best_batch_idx]
#         return best_batch_candidates[best_idx], best_acq_values[best_idx]

#     # For batch optimization with q > 1 we do not want to enumerate all n_combos^n
#     # possible combinations of discrete choices. Instead, we use sequential greedy
#     # optimization.
#     base_X_pending = acq_function.X_pending
#     candidates = torch.tensor([], device=bounds.device, dtype=bounds.dtype)

#     timeout_sec = timeout_sec / q if timeout_sec else None
#     for _ in range(q):
#         candidate, acq_value = optimize_acqf_mixed(
#             acq_function=acq_function,
#             bounds=bounds,
#             q=1,
#             num_restarts=num_restarts,
#             raw_samples=raw_samples,
#             fixed_features_list=fixed_features_list,
#             options=options or {},
#             inequality_constraints=inequality_constraints,
#             equality_constraints=equality_constraints,
#             nonlinear_inequality_constraints=nonlinear_inequality_constraints,
#             post_processing_func=post_processing_func,
#             batch_initial_conditions=batch_initial_conditions,
#             gen_candidates=gen_candidates,
#             ic_generator=ic_generator,
#             ic_gen_kwargs=ic_gen_kwargs,
#             timeout_sec=timeout_sec,
#             retry_on_optimization_warning=retry_on_optimization_warning,
#             return_best_only=True,
#         )
#         candidates = torch.cat([candidates, candidate], dim=-2)

#     # compute joint acquisition value
#     if isinstance(acq_function, OneShotAcquisitionFunction):
#         acq_value = acq_function.evaluate(X=candidates, bounds=bounds)
#     else:
#         acq_value = acq_function(candidates)
#     return candidates, acq_value

def optimize_acqf_mixed(
    acq_function: AcquisitionFunction,
    bounds: Tensor,
    q: int,
    num_restarts: int,
    fixed_features_list: list[dict[int, float]],
    raw_samples: int | None = None,
    options: dict[str, bool | float | int | str] | None = None,
    inequality_constraints: list[tuple[Tensor, Tensor, float]] | None = None,
    equality_constraints: list[tuple[Tensor, Tensor, float]] | None = None,
    nonlinear_inequality_constraints: list[tuple[Callable, bool]] | None = None,
    post_processing_func: Callable[[Tensor], Tensor] | None = None,
    batch_initial_conditions: Tensor | None = None,
    return_best_only: bool = True,
    gen_candidates: TGenCandidates | None = None,
    ic_generator: TGenInitialConditions | None = None,
    timeout_sec: float | None = None,
    retry_on_optimization_warning: bool = True,
    ic_gen_kwargs: dict | None = None,
) -> tuple[Tensor, Tensor]:
    r"""Optimize over a list of fixed_features and returns the best solution.

    This is useful for optimizing over mixed continuous and discrete domains.
    For q > 1 this function always performs sequential greedy optimization (with
    proper conditioning on generated candidates).

    NOTE: This method does not support the kind of "inter-point constraints" that
    are supported by `optimize_acqf()`.

    Args:
        acq_function: An AcquisitionFunction
        bounds: A `2 x d` tensor of lower and upper bounds for each column of `X`
            (if inequality_constraints is provided, these bounds can be -inf and
            +inf, respectively).
        q: The number of candidates.
        num_restarts:  Number of starting points for multistart acquisition
            function optimization.
        raw_samples: Number of samples for initialization. This is required
            if `batch_initial_conditions` is not specified.
        fixed_features_list: A list of maps `{feature_index: value}`. The i-th
            item represents the fixed_feature for the i-th optimization.
        options: Options for candidate generation.
        inequality constraints: A list of tuples (indices, coefficients, rhs),
            with each tuple encoding an inequality constraint of the form
            `\sum_i (X[indices[i]] * coefficients[i]) >= rhs`
        equality constraints: A list of tuples (indices, coefficients, rhs),
            with each tuple encoding an inequality constraint of the form
            `\sum_i (X[indices[i]] * coefficients[i]) = rhs`
        nonlinear_inequality_constraints: A list of tuples representing the nonlinear
            inequality constraints. The first element in the tuple is a callable
            representing a constraint of the form `callable(x) >= 0`. The `callable()`
            takes in an one-dimensional tensor of shape `d` and returns a scalar.
            The second element is a boolean, indicating if it is an
            intra-point or inter-point constraint (`True` for intra-point. `False` for
            inter-point). Since inter-point constraints are not supported by this
            method, this has to be `True` and raises an error if being `False`.
        post_processing_func: A function that post-processes an optimization
            result appropriately (i.e., according to `round-trip`
            transformations).
        batch_initial_conditions: A tensor to specify the initial conditions. Set
            this if you do not want to use default initialization strategy.
        return_best_only: If False, outputs the solutions corresponding to all
            random restart initializations of the optimization. Setting this keyword
            to False is only allowed for `q=1`. Defaults to True.
        gen_candidates: A callable for generating candidates (and their associated
            acquisition values) given a tensor of initial conditions and an
            acquisition function. Other common inputs include lower and upper bounds
            and a dictionary of options, but refer to the documentation of specific
            generation functions (e.g gen_candidates_scipy and gen_candidates_torch)
            for method-specific inputs. Default: `gen_candidates_scipy`
        ic_generator: Function for generating initial conditions. Not needed when
            `batch_initial_conditions` are provided. Defaults to
            `gen_one_shot_kg_initial_conditions` for `qKnowledgeGradient` acquisition
            functions and `gen_batch_initial_conditions` otherwise. Must be specified
            for nonlinear inequality constraints.
        timeout_sec: Max amount of time optimization can run for.
        retry_on_optimization_warning: Whether to retry candidate generation with a new
            set of initial conditions when it fails with an `OptimizationWarning`.
        ic_gen_kwargs: Additional keyword arguments passed to function specified by
            `ic_generator`

    Returns:
        A two-element tuple containing

        - A tensor of generated candidates. The shape is
            -- `q x d` if `return_best_only` is True (default)
            -- `num_restarts x q x d` if `return_best_only` is False
        - a tensor of associated acquisition values of dim `num_restarts`
            if `return_best_only=False` else a scalar acquisition value.
    """
    const_err_message = (
        "Inter-point constraints are not supported for sequential optimization. "
        "But the {}th {} constraint is defined as inter-point."
    )
    # Check for existence of inter-point constraints
    # Code adapted from _validate_sequential_inputs
    if inequality_constraints is not None:
        for i, (indices, _, _) in enumerate(inequality_constraints):
            if indices.ndim > 1:
                raise UnsupportedError(const_err_message.format(i, "linear inequality"))
    if equality_constraints is not None:
        for i, (indices, _, _) in enumerate(equality_constraints):
            if indices.ndim > 1:
                raise UnsupportedError(const_err_message.format(i, "linear equality"))
    if nonlinear_inequality_constraints is not None:
        for i, (_, intra_point) in enumerate(nonlinear_inequality_constraints):
            if not intra_point:
                raise UnsupportedError(
                    const_err_message.format(i, "non-linear inequality")
                )

    if not return_best_only and q > 1:
        raise NotImplementedError("`return_best_only=False` is only supported for q=1.")

    if not fixed_features_list:
        raise ValueError("fixed_features_list must be non-empty.")

    if isinstance(acq_function, OneShotAcquisitionFunction):
        if not hasattr(acq_function, "evaluate") and q > 1:
            raise UnsupportedError(
                "`OneShotAcquisitionFunction`s that do not implement `evaluate` "
                "are currently not supported when `q > 1`. This is needed to "
                "compute the joint acquisition value."
            )

    ic_gen_kwargs = ic_gen_kwargs or {}

    if q == 1:
        timeout_sec = timeout_sec / len(fixed_features_list) if timeout_sec else None
        ff_candidate_list, ff_acq_value_list = [], []
        num_candidate_generation_failures = 0
        for fixed_features in fixed_features_list:
            try:
                candidates, acq_values = optimize_acqf(
                    acq_function=acq_function,
                    bounds=bounds,
                    q=q,
                    num_restarts=num_restarts,
                    raw_samples=raw_samples,
                    options=options or {},
                    inequality_constraints=inequality_constraints,
                    equality_constraints=equality_constraints,
                    nonlinear_inequality_constraints=nonlinear_inequality_constraints,
                    fixed_features=fixed_features,
                    post_processing_func=post_processing_func,
                    batch_initial_conditions=batch_initial_conditions,
                    ic_generator=ic_generator,
                    return_best_only=False,  # here we always return all candidates
                    # and filter later
                    gen_candidates=gen_candidates,
                    timeout_sec=timeout_sec,
                    retry_on_optimization_warning=retry_on_optimization_warning,
                    **ic_gen_kwargs,
                )
            except CandidateGenerationError:
                # if candidate generation fails, we skip this candidate
                num_candidate_generation_failures += 1
                continue
            ff_candidate_list.append(candidates)
            ff_acq_value_list.append(acq_values)

        if len(ff_candidate_list) == 0:
            raise CandidateGenerationError(
                "Candidate generation failed for all `fixed_features`."
            )
        elif num_candidate_generation_failures > 0:
            warnings.warn(
                f"Candidate generation failed for {num_candidate_generation_failures} "
                "combinations of `fixed_features`. To suppress this warning, make "
                "sure all equality/inequality constraints can be satisfied by all "
                "`fixed_features` in `fixed_features_list`.",
                OptimizationWarning,
                stacklevel=3,
            )

        ff_acq_values = torch.stack(ff_acq_value_list)
        max_res = torch.max(ff_acq_values, dim=-1)
        best_batch_idx = torch.argmax(max_res.values)
        best_batch_candidates = ff_candidate_list[best_batch_idx]
        best_acq_values = ff_acq_value_list[best_batch_idx]
        if not return_best_only:
            return best_batch_candidates, best_acq_values

        best_idx = max_res.indices[best_batch_idx]
        return best_batch_candidates[best_idx], best_acq_values[best_idx]

    # For batch optimization with q > 1 we do not want to enumerate all n_combos^n
    # possible combinations of discrete choices. Instead, we use sequential greedy
    # optimization.
    base_X_pending = acq_function.X_pending
    candidates = torch.tensor([], device=bounds.device, dtype=bounds.dtype)

    timeout_sec = timeout_sec / q if timeout_sec else None
    for _ in range(q):
        candidate, acq_value = optimize_acqf_mixed(
            acq_function=acq_function,
            bounds=bounds,
            q=1,
            num_restarts=num_restarts,
            raw_samples=raw_samples,
            fixed_features_list=fixed_features_list,
            options=options or {},
            inequality_constraints=inequality_constraints,
            equality_constraints=equality_constraints,
            nonlinear_inequality_constraints=nonlinear_inequality_constraints,
            post_processing_func=post_processing_func,
            batch_initial_conditions=batch_initial_conditions,
            gen_candidates=gen_candidates,
            ic_generator=ic_generator,
            ic_gen_kwargs=ic_gen_kwargs,
            timeout_sec=timeout_sec,
            retry_on_optimization_warning=retry_on_optimization_warning,
            return_best_only=True,
        )
        candidates = torch.cat([candidates, candidate], dim=-2)
        acq_function.set_X_pending(
            torch.cat([base_X_pending, candidates], dim=-2)
            if base_X_pending is not None
            else candidates
        )

    acq_function.set_X_pending(base_X_pending)

    # compute joint acquisition value
    if isinstance(acq_function, OneShotAcquisitionFunction):
        acq_value = acq_function.evaluate(X=candidates, bounds=bounds)
    else:
        acq_value = acq_function(candidates)
    return candidates, acq_value

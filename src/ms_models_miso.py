from __future__ import annotations
import torch
import numpy as np
from gpytorch.distributions import MultivariateNormal
from gpytorch.kernels import AdditiveKernel, ScaleKernel, MaternKernel
from gpytorch.constraints import GreaterThan
from gpytorch.priors import LogNormalPrior
from gpytorch.kernels import Kernel
from botorch.models.gp_regression import SingleTaskGP
from botorch.models.transforms.input import InputTransform
from botorch.models.transforms.outcome import OutcomeTransform
from botorch.utils.types import _DefaultType, DEFAULT
from gpytorch.likelihoods.likelihood import Likelihood
from linear_operator.operators import DenseLinearOperator
from torch import Tensor

max_cholesky_size = float("inf")  # Always use Cholesky


class SingleTaskMisoGP(SingleTaskGP):

    def __init__(
        self,
        train_X: Tensor,
        train_Y: Tensor,
        num_sources: int,
        source_feature: int = -1,
        train_Yvar: Tensor | None = None,
        likelihood: Likelihood | None = None,
        outcome_transform: OutcomeTransform | _DefaultType | None = DEFAULT,
        input_transform: InputTransform | None = None,
    ) -> None:
        r"""
        Args:
            train_X: A `batch_shape x n x (d + s)` tensor of training features,
                where `s` is the dimension of the source parameters (either one
                or two).
            train_Y: A `batch_shape x n x m` tensor of training observations.
            num_sources: The number of source levels (e.g., 2 for target and auxiliary source).
            source_feature: The index of the source feature in the input tensor.
                If `None`, defaults to the last column (i.e., `train_X.shape[-1] - 1`).
            train_Yvar: A `batch_shape x n x m` tensor of training observation
            likelihood: A likelihood. If omitted, use a standard GaussianLikelihood
                with inferred noise level.
            outcome_transform: An outcome transform that is applied to the
                training data during instantiation and to the posterior during
                inference (that is, the `Posterior` obtained by calling
                `.posterior` on the model will be on the original scale). We use a
                `Standardize` transform if no `outcome_transform` is specified.
                Pass down `None` to use no outcome transform.
            input_transform: An input transform that is applied in the model's
                    forward pass.
        """

        delta = extract_discrepancies(train_X, train_Y)
        outputscale_prior = LogNormalPrior(torch.mean(delta**2).log(), 1)

        with torch.no_grad():
            transformed_X = self.transform_inputs(
                X=train_X, input_transform=input_transform
            )

        self._set_dimensions(train_X=transformed_X, train_Y=train_Y)

        covar_module = _setup_multisource_covar_module(
            input_dim=train_X.shape[-1],
            num_sources=num_sources,
            source_feature=source_feature,
            outputscale_prior=outputscale_prior,
        )

        super().__init__(
            train_X=train_X,
            train_Y=train_Y,
            train_Yvar=train_Yvar,
            likelihood=likelihood,
            covar_module=covar_module,
            outcome_transform=outcome_transform,
            input_transform=input_transform,
        )

        self.num_sources = num_sources
    
    def forward(self, x: Tensor) -> MultivariateNormal:
        if self.training:
            x = self.transform_inputs(x)
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return MultivariateNormal(mean_x, covar_x)
    
    def compute_rho(self, X: torch.Tensor) -> torch.Tensor:
        """
        Compute rho^2 for each point in X between its current source and the target source
        at the *same* spatial location, using the model's posterior covariance.

        Args:
            X: (..., n, d) tensor; last dim includes the source feature.
        Returns:
            rho2: (..., n) tensor with values in [0, 1].
        """
        
        # rho2 = rho2.clamp(0.0, 1.0)
        K0 = self.covar_module.kernels[0](X).to_dense()
        Kd = self.covar_module.kernels[1](X).to_dense()
        rho2 = K0 / (K0 + Kd + 1e-12)

        # Reshape back to (..., n)
        return rho2.view(*X.shape[:-1])**2
    
    
def _setup_multisource_covar_module(
    input_dim: int,
    num_sources: int,
    source_feature: int,
    outputscale_prior: LogNormalPrior | None = None,
) -> ScaleKernel:
    """
    Constructs a MISO-style multi-source kernel using AdditiveKernel.

    Args:
        input_dim: Total input dimension (including source).
        num_sources: Number of sources.
        source_feature: Index of the source feature (default: -1, last column).

    Returns:
        covar_module: A ScaleKernel wrapping an AdditiveKernel for MISO.
    """
    if source_feature is None or source_feature == -1: 
        source_feature = input_dim-1
    
    # Base kernel (shared across all sources, excludes source dim)
    base_kernel = ScaleKernel(
            MaternKernel(
                lengthscale_prior=LogNormalPrior(0.0, 1.0),
                lengthscale_constraint=GreaterThan(1e-4),
                active_dims=[i for i in range(input_dim) if i != source_feature]
            ), 
            outputscale_constraint=GreaterThan(1e-4)
        )
        

    # Discrepancy kernels for each lower source (active only for that source)
    discrepancy_kernels = []
    for i in range(num_sources - 1):
        # Masked kernel: only active for points with source == i
        discrepancy_kernels.append(
            ScaleKernel(
                    MaskedDiscrepancyKernel(
                        input_dim=input_dim,
                        source_level=i,
                        source_feature=source_feature,
                        lengthscale_prior= LogNormalPrior(0.0, 1.0)
                    ), 
                    outputscale_prior=outputscale_prior,
                    outputscale_constraint=GreaterThan(1e-4)
                )
            )

    # Additive kernel: base + all discrepancies
    covar_module = AdditiveKernel(base_kernel, *discrepancy_kernels)

    return covar_module

def extract_discrepancies(train_X, train_Y):
    """
    Extracts the discrepancies between target and auxiliary source samples.
    Assumes every TS sample is immediately followed by its AS counterpart in train_X.
    Returns: 
        X_common: input locations (excluding source dim)
        y_ts: TS objective values
        y_as: AS objective values
        discrepancies: y_ts - y_as
    """
    ts_indices = (train_X[:, -1] == 1.0)
    ts_indices = ts_indices.nonzero(as_tuple=True)[0]
    y_ts = train_Y[ts_indices]
    y_as = train_Y[ts_indices + 1]
    return y_ts - y_as

class MaskedDiscrepancyKernel(Kernel):
    def __init__(self, input_dim, source_level, source_feature, lengthscale_prior=None, **kwargs):
        
        super().__init__(**kwargs)
        if source_feature is None or source_feature == -1:  
            # then use index -1, so the last entry
            source_feature = input_dim-1
        
        self.bias_kernel = MaternKernel(
            lengthscale_prior=lengthscale_prior,
            lengthscale_constraint=GreaterThan(1e-4),
            active_dims=[i for i in range(input_dim) if i != source_feature],
        )
        
        self.source_level = source_level
        self.source_feature = source_feature

    def forward(self, x1, x2, **params):
    
        # x1: (..., N, D), x2: (..., M, D)
        # Source is always the same for both x1 and x2 in a batch
        batch_shape = torch.broadcast_shapes(x1.shape[:-2], x2.shape[:-2])
        N, M = x1.shape[-2], x2.shape[-2]
        device, dtype = x1.device, x1.dtype

        # Broadcast x1 and x2 to the same batch shape
        x1_exp = x1.expand(*batch_shape, N, x1.shape[-1])
        x2_exp = x2.expand(*batch_shape, M, x2.shape[-1])

        # Mask for source
        mask1 = (x1_exp[..., self.source_feature] == self.source_level)
        mask2 = (x2_exp[..., self.source_feature] == self.source_level)

        # Prepare output
        K = torch.zeros(*batch_shape, N, M, device=device, dtype=dtype)

        # For each batch, compute the masked kernel
        for batch_idx in np.ndindex(batch_shape):
            m1 = mask1[batch_idx]
            m2 = mask2[batch_idx]
            if m1.any() and m2.any():
                x1_masked = x1_exp[batch_idx][m1]
                x2_masked = x2_exp[batch_idx][m2]
                K_bias = self.bias_kernel(x1_masked, x2_masked).to_dense()
                idx1 = m1.nonzero(as_tuple=True)[0]
                idx2 = m2.nonzero(as_tuple=True)[0]
                K[batch_idx][idx1[:, None], idx2] = K_bias

        return DenseLinearOperator(K)
# ---------------------------------------------------------------
# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
#
# This work is licensed under the NVIDIA Source Code License
# for I2SB. To view a copy of this license, see the LICENSE file.
# ---------------------------------------------------------------

import numpy as np
from tqdm import tqdm
from functools import partial
import torch

from .util import unsqueeze_xdim

from ipdb import set_trace as debug

def compute_gaussian_product_coef(sigma1, sigma2):
    """ Given p1 = N(x_t|x_0, sigma_1**2) and p2 = N(x_t|x_1, sigma_2**2)
        return p1 * p2 = N(x_t| coef1 * x0 + coef2 * x1, var) """

    denom = sigma1**2 + sigma2**2
    coef1 = sigma2**2 / denom
    coef2 = sigma1**2 / denom
    var = (sigma1**2 * sigma2**2) / denom
    return coef1, coef2, var

class Diffusion():
    def __init__(self, betas, device):

        self.device = device

        # compute analytic std: eq 11
        std_fwd = np.sqrt(np.cumsum(betas))
        std_bwd = np.sqrt(np.flip(np.cumsum(np.flip(betas))))
        mu_x0, mu_x1, var = compute_gaussian_product_coef(std_fwd, std_bwd)
        std_sb = np.sqrt(var)

        # tensorize everything
        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.betas = to_torch(betas).to(device)
        self.std_fwd = to_torch(std_fwd).to(device)
        self.std_bwd = to_torch(std_bwd).to(device)
        self.std_sb  = to_torch(std_sb).to(device)
        self.mu_x0 = to_torch(mu_x0).to(device)
        self.mu_x1 = to_torch(mu_x1).to(device)

    def get_std_fwd(self, step, xdim=None):
        std_fwd = self.std_fwd[step]
        return std_fwd if xdim is None else unsqueeze_xdim(std_fwd, xdim)

    def q_sample(self, step, x0, x1, ot_ode=False):
        """ Sample q(x_t | x_0, x_1), i.e. eq 11 """

        assert x0.shape == x1.shape
        batch, *xdim = x0.shape

        mu_x0  = unsqueeze_xdim(self.mu_x0[step],  xdim)
        mu_x1  = unsqueeze_xdim(self.mu_x1[step],  xdim)
        std_sb = unsqueeze_xdim(self.std_sb[step], xdim)

        xt = mu_x0 * x0 + mu_x1 * x1
        if not ot_ode:
            xt = xt + std_sb * torch.randn_like(xt)
        return xt.detach()

    def p_posterior(self, nprev, n, x_n, x0, ot_ode=False):
        """ Sample p(x_{nprev} | x_n, x_0), i.e. eq 4"""

        assert nprev < n
        std_n     = self.std_fwd[n]
        std_nprev = self.std_fwd[nprev]
        std_delta = (std_n**2 - std_nprev**2).sqrt()

        mu_x0, mu_xn, var = compute_gaussian_product_coef(std_nprev, std_delta)

        xt_prev = mu_x0 * x0 + mu_xn * x_n
        if not ot_ode and nprev > 0:
            xt_prev = xt_prev + var.sqrt() * torch.randn_like(xt_prev)

        return xt_prev

    def ddpm_sampling(self, steps, pred_x0_fn, x1, mask=None, ot_ode=False, log_steps=None, verbose=True, guidance_fn=None):
        xt = x1.detach().to(self.device)

        xs = []
        pred_x0s = []

        log_steps = log_steps or steps
        assert steps[0] == log_steps[0] == 0

        steps = steps[::-1]

        pair_steps = zip(steps[1:], steps[:-1])
        pair_steps = tqdm(pair_steps, desc='DDPM sampling', total=len(steps)-1) if verbose else pair_steps
        for sample_index, (prev_step, step) in enumerate(pair_steps):
            assert prev_step < step, f"{prev_step=}, {step=}"

            pred_x0 = pred_x0_fn(xt, step)
            xt = self.p_posterior(prev_step, step, xt, pred_x0, ot_ode=ot_ode)

            if mask is not None:
                xt_true = x1
                if not ot_ode:
                    _prev_step = torch.full((xt.shape[0],), prev_step, device=self.device, dtype=torch.long)
                    std_sb = unsqueeze_xdim(self.std_sb[_prev_step], xdim=x1.shape[1:])
                    xt_true = xt_true + std_sb * torch.randn_like(xt_true)
                xt = (1. - mask) * xt_true + mask * xt

            if guidance_fn is not None:
                xt = guidance_fn(
                    xt,
                    prev_step=prev_step,
                    step=step,
                    pred_x0=pred_x0,
                    index=sample_index,
                )

            if prev_step in log_steps:
                pred_x0s.append(pred_x0.detach().cpu())
                xs.append(xt.detach().cpu())

        stack_bwd_traj = lambda z: torch.flip(torch.stack(z, dim=1), dims=(1,))
        return stack_bwd_traj(xs), stack_bwd_traj(pred_x0s)

    def p_posterior_forward(self, nnext, n, x_n, x1, ot_ode=False):
        """ Sample p(x_{nnext} | x_n, x_1), i.e. forward sampling from x0 to x1
            This is the reverse of p_posterior, going from x_n towards x1
            
            Similar to p_posterior but using std_bwd instead of std_fwd
        """
        assert nnext > n
        std_n     = self.std_bwd[n]
        std_nnext = self.std_bwd[nnext]
        std_delta = (std_nnext**2 - std_n**2).sqrt()

        mu_x1, mu_xn, var = compute_gaussian_product_coef(std_n, std_delta)

        xt_next = mu_x1 * x1 + mu_xn * x_n
        if not ot_ode and nnext < len(self.betas) - 1:
            xt_next = xt_next + var.sqrt() * torch.randn_like(xt_next)

        return xt_next

    def ddpm_sampling_reverse(self, steps, pred_x0_fn, x0, mask=None, ot_ode=False, log_steps=None, verbose=True):
        """ Reverse DDPM sampling: from x0 (clean) to x1 (corrupted)
        
        Args:
            steps: time steps from 0 to interval-1
            pred_x0_fn: function that predicts x0 from xt and step
            x0: clean image [B, C, H, W]
            mask: optional mask for inpainting
            ot_ode: if True, use ODE (deterministic) sampling
            log_steps: steps to log
            verbose: if True, show progress bar
            
        Returns:
            xs: trajectory [B, T, C, H, W] from x0 to x1
            pred_x1s: predicted x1 at each step [B, T, C, H, W]
        """
        xt = x0.detach().to(self.device)

        xs = []
        pred_x1s = []

        log_steps = log_steps or steps
        assert steps[0] == log_steps[0] == 0
        assert steps[-1] == len(self.betas) - 1

        # Log initial state (x0)
        if 0 in log_steps:
            batch, *xdim = x0.shape
            # At step 0, we don't have x1 yet, so we use x0 as placeholder
            # or we can use q_sample to get an initial estimate
            # For now, we'll use a simple approach: use x0 + small noise as initial x1 estimate
            initial_x1_est = x0 + 0.1 * torch.randn_like(x0)
            pred_x1s.append(initial_x1_est.detach().cpu())
            xs.append(xt.detach().cpu())

        # Forward sampling: from step 0 to interval-1
        pair_steps = zip(steps[:-1], steps[1:])
        pair_steps = tqdm(pair_steps, desc='DDPM reverse sampling', total=len(steps)-1) if verbose else pair_steps
        
        for step, next_step in pair_steps:
            assert step < next_step, f"{step=}, {next_step=}"

            # Predict x0 from current xt
            pred_x0 = pred_x0_fn(xt, step)
            
            # Infer x1 from xt and pred_x0 using q_sample relationship
            # xt = mu_x0 * x0 + mu_x1 * x1 + noise
            # So: x1 = (xt - mu_x0 * x0) / mu_x1
            batch, *xdim = xt.shape
            mu_x0 = unsqueeze_xdim(self.mu_x0[step], xdim)
            mu_x1 = unsqueeze_xdim(self.mu_x1[step], xdim)
            
            # At step 0, mu_x1 is 0, so we initialize x1 estimate with some noise
            # For other steps, we can infer x1 from the relationship
            if step == 0:
                # Initialize x1 estimate with some noise added to x0
                pred_x1 = xt + 0.1 * torch.randn_like(xt)
            else:
                # Infer x1 from xt and pred_x0
                pred_x1 = (xt - mu_x0 * pred_x0) / (mu_x1 + 1e-8)
            
            # Sample next step using forward posterior
            xt = self.p_posterior_forward(next_step, step, xt, pred_x1, ot_ode=ot_ode)

            if mask is not None:
                # For inpainting, keep masked region from x0
                xt = (1. - mask) * x0 + mask * xt

            if next_step in log_steps:
                pred_x1s.append(pred_x1.detach().cpu())
                xs.append(xt.detach().cpu())

        return torch.stack(xs, dim=1), torch.stack(pred_x1s, dim=1)

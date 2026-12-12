"""Differentiable transfer-matrix model for rigidly backed multilayer MPPs."""

import math

import torch
from scipy import special


class _BesselJ(torch.autograd.Function):
    """Complex Bessel J with the analytical first derivative in backpropagation."""

    @staticmethod
    def forward(ctx, x, order):
        ctx.save_for_backward(x)
        ctx.order = order
        values = special.jv(order, x.detach().cpu().numpy())
        return torch.as_tensor(values, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        derivatives = special.jvp(ctx.order, x.detach().cpu().numpy())
        derivative = torch.as_tensor(derivatives, dtype=x.dtype, device=x.device)
        return grad_output * derivative.conj(), None


class MPPCalculatorTorch:
    """Forward model of Supplemental Sections S1 and S3.

    Layer rows use the existing API order (sigma, t, d, H), in SI units.
    An optional fifth column is the legacy impedance factor c_D_lin;
    use 1 for the published model. Frequencies are in Hz and angles in radians.
    """

    def __init__(self, device="cpu"):
        self.rho = 1.21
        self.c = 343.0
        self.mu = 1.84e-5
        self.device = torch.device(device)
        self.a_n = torch.tensor(
            [1.0, -1.41, 0.34, 0.07, -0.02, 0.03, -0.016],
            dtype=torch.float64,
            device=self.device,
        )
        self.b_n = torch.tensor([0, 1, 3, 5, 6, 7, 8], device=self.device)

    def bessel_j0(self, x):
        return _BesselJ.apply(x, 0)

    def bessel_j1(self, x):
        return _BesselJ.apply(x, 1)

    def calculate_viscothermal_function(self, omega, d_h):
        arg = torch.sqrt(-1j * omega * self.rho / self.mu) * d_h / 2
        # The Bessel ratio suffers cancellation for very small arguments.
        small = torch.abs(arg) < 0.01
        safe_arg = torch.where(small, torch.ones_like(arg), arg)
        full = 1 - 2 * self.bessel_j1(safe_arg) / (safe_arg * self.bessel_j0(safe_arg))
        x2 = arg * arg
        series = -x2 / 8 - x2**2 / 48 - 11 * x2**3 / 3072
        return torch.where(small, series, full)

    def calculate_interaction_function(self, sigma):
        return torch.sum(self.a_n * torch.sqrt(sigma) ** self.b_n)

    def calculate_mpp_impedance(self, sigma, t_p, d_h, freqs, c_D_lin=1.0):
        omega = 2 * torch.pi * freqs
        effective_thickness = t_p + 8 * d_h / (3 * torch.pi) * self.calculate_interaction_function(sigma)
        area_factor = sigma * c_D_lin
        zero = omega == 0
        safe_omega = torch.where(zero, torch.ones_like(omega), omega)
        Y_v = self.calculate_viscothermal_function(safe_omega, d_h)
        impedance = 1j * safe_omega * self.rho * effective_thickness / (area_factor * Y_v)
        # The zero-frequency limit follows from Y_v ~ -arg^2 / 8.
        static_impedance = 32 * self.mu * effective_thickness / (area_factor * d_h**2)
        return torch.where(zero, static_impedance.to(impedance.dtype), impedance)

    def _cosine(self, theta):
        return torch.cos(torch.as_tensor(theta, dtype=torch.float64, device=self.device)).clamp_min(1e-6)

    def _inputs(self, layer_params, freqs, layer_weights):
        layer_params = torch.as_tensor(layer_params, dtype=torch.float64, device=self.device)
        freqs = torch.as_tensor(freqs, dtype=torch.float64, device=self.device)
        if layer_params.ndim != 2 or layer_params.shape[1] not in (4, 5):
            raise ValueError("layer_params must have shape (layers, 4 or 5).")
        if freqs.ndim != 1 or freqs.numel() == 0 or not torch.isfinite(freqs).all() or (freqs < 0).any():
            raise ValueError("freqs must be a nonempty 1-D array of finite, nonnegative frequencies in Hz.")
        if not torch.isfinite(layer_params).all() or (layer_params[:, :4] <= 0).any() or (layer_params[:, 0] > 1).any():
            raise ValueError("Layer parameters must be positive, with 0 < sigma <= 1.")
        if layer_params.shape[1] == 5 and (layer_params[:, 4] <= 0).any():
            raise ValueError("The optional c_D_lin must be positive.")
        if layer_weights is not None:
            layer_weights = torch.as_tensor(layer_weights, dtype=torch.float64, device=self.device)
            if layer_weights.shape != (layer_params.shape[0],):
                raise ValueError("layer_weights must have one entry per layer.")
        return layer_params, freqs, layer_weights

    def calculate_transfer_matrix(self, layer_params, freqs, theta=0.0, layer_weights=None):
        layer_params, freqs, layer_weights = self._inputs(layer_params, freqs, layer_weights)
        omega = 2 * torch.pi * freqs
        Z0 = self.rho * self.c
        identity = torch.eye(2, dtype=torch.complex128, device=self.device).expand(freqs.numel(), -1, -1)
        T_total = identity
        if layer_weights is not None:
            w_hard = (layer_weights > 0.5).to(layer_weights.dtype)
            w_ste = w_hard + (layer_weights - layer_weights.detach())
        cos_theta = self._cosine(theta)
        for layer_idx, params in enumerate(layer_params):
            sigma, t_p, d_h, H = params[:4]
            c_D_lin = params[4] if params.shape[0] == 5 else 1.0
            Z_n = self.calculate_mpp_impedance(sigma, t_p, d_h, freqs, c_D_lin)
            phi = omega * H * cos_theta / self.c
            cos_phi, sin_phi = torch.cos(phi), torch.sin(phi)

            T_cav = torch.zeros_like(identity)
            T_cav[:, 0, 0] = cos_phi
            T_cav[:, 0, 1] = 1j * Z0 / cos_theta * sin_phi
            T_cav[:, 1, 0] = 1j * sin_phi * cos_theta / Z0
            T_cav[:, 1, 1] = cos_phi
            T_mpp = identity.clone()
            T_mpp[:, 0, 1] = Z_n
            T_layer = torch.bmm(T_mpp, T_cav)

            if layer_weights is not None:
                physical = torch.where(w_hard[layer_idx] > 0.5, T_layer, identity)
                w = w_ste[layer_idx]
                T_layer = physical + (w - w.detach()) * (T_layer - identity).detach()

            T_total = torch.bmm(T_total, T_layer)
        return T_total

    def reflection_coefficient(self, layer_params, freqs, theta_rad=0.0, layer_weights=None):
        T = self.calculate_transfer_matrix(layer_params, freqs, theta_rad, layer_weights)
        # Algebraically equivalent to Z_in = T11/T21; also valid at zero frequency.
        A = T[:, 0, 0] * self._cosine(theta_rad)
        B = self.rho * self.c * T[:, 1, 0]
        return 1 - 2 * B / (A + B)

    def absorption_at_angle(self, layer_params, freqs, theta_rad=0.0, layer_weights=None):
        R = self.reflection_coefficient(layer_params, freqs, theta_rad, layer_weights)
        return (1 - torch.abs(R).square()).clamp(0, 1)

    def random_incidence_absorption(self, layer_params, freqs, theta_max_deg=90, n_points=300, layer_weights=None):
        if n_points < 2 or not 0 < theta_max_deg <= 90:
            raise ValueError("Use at least two angles with 0 < theta_max_deg <= 90.")
        angles = torch.linspace(0, math.radians(theta_max_deg), n_points, dtype=torch.float64, device=self.device)
        absorptions = torch.stack([
            self.absorption_at_angle(layer_params, freqs, angle, layer_weights)
            for angle in angles
        ])
        weight = 2 * torch.sin(angles) * torch.cos(angles)
        return torch.trapezoid(absorptions * weight[:, None], angles, dim=0).clamp(0, 1)

    def calculate_eta(self, layer_params, freqs, theta_rad=0.0, method="trapezoidal", layer_weights=None):
        """Return I(f_H)/D. The published Rozanov metric uses normal incidence.

        A positive first frequency is an explicit lower integration cutoff.
        If the grid starts at zero, approximate the finite endpoint integrand
        by its value at the first positive frequency. Refine the grid to check
        convergence near zero.
        """
        layer_params, freqs, layer_weights = self._inputs(layer_params, freqs, layer_weights)
        if freqs.numel() < 2 or (torch.diff(freqs) <= 0).any():
            raise ValueError("Integration requires at least two strictly increasing frequencies.")
        R = self.reflection_coefficient(layer_params, freqs, theta_rad, layer_weights)
        if (torch.abs(R) > 1 + 1e-9).any():
            raise ValueError("The calculated reflection exceeds unity; check the model inputs.")
        power = torch.abs(R).square().clamp(min=torch.finfo(freqs.dtype).tiny, max=1.0)
        starts_at_zero = bool(freqs[0] == 0)
        f_positive = freqs[1:] if starts_at_zero else freqs
        power_positive = power[1:] if starts_at_zero else power
        integrand = -torch.log(power_positive) * self.c / f_positive.square()
        if starts_at_zero:
            integrand = torch.cat((integrand[:1], integrand))

        if method == "logarithmic":
            if starts_at_zero:
                raise ValueError("Logarithmic integration requires positive frequencies.")
            integral = torch.trapezoid(integrand * freqs, torch.log(freqs))
        elif method == "simpson":
            steps = torch.diff(freqs)
            if not torch.allclose(steps, steps[0]):
                raise ValueError("Simpson integration requires a uniformly spaced frequency grid.")
            n = freqs.numel() if freqs.numel() % 2 else freqs.numel() - 1
            if n == 1:
                integral = torch.zeros((), dtype=freqs.dtype, device=self.device)
            else:
                integral = steps[0] / 3 * (
                    integrand[0] + integrand[n - 1]
                    + 4 * integrand[1:n - 1:2].sum()
                    + 2 * integrand[2:n - 1:2].sum()
                )
            if n != freqs.numel():
                integral = integral + torch.trapezoid(integrand[-2:], freqs[-2:])
        elif method in ("trapezoidal", "trapezoid"):
            integral = torch.trapezoid(integrand, freqs)
        else:
            raise ValueError(f"Unknown integration method: {method}")

        H = layer_params[:, 3]
        if layer_weights is not None:
            hard = (layer_weights > 0.5).to(layer_weights.dtype)
            H = H * (hard + (layer_weights - layer_weights.detach()))
        D = H.sum()
        if D <= 0:
            raise ValueError("Causality efficiency requires a positive active cavity depth.")
        return integral / (4 * torch.pi**2 * D)


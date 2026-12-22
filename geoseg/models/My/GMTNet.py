import math
import os
from dataclasses import dataclass
from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Utilities: same pretrained ResNet-18 source as the locked baseline
# =============================================================================


def _adapt_first_conv_weight(w: torch.Tensor, in_chans: int) -> torch.Tensor:
    """Adapt an RGB pretrained first convolution to another input channel count."""
    out_ch, old_in, kh, kw = w.shape
    if old_in == in_chans:
        return w
    if old_in == 3 and in_chans == 4:
        extra = w.mean(dim=1, keepdim=True)
        return torch.cat([w, extra], dim=1)
    if old_in == 4 and in_chans == 3:
        return w[:, :3, :, :]
    if in_chans > old_in:
        extra = w.mean(dim=1, keepdim=True).repeat(1, in_chans - old_in, 1, 1)
        return torch.cat([w, extra], dim=1)
    return w[:, :in_chans, :, :]


def _load_local_resnet18_weights(model: nn.Module, ckpt_path: str, in_chans: int) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)

    def strip_prefix(k: str) -> str:
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model."):
                if k.startswith(prefix):
                    k = k[len(prefix):]
                    changed = True
        return k

    state = {strip_prefix(k): v for k, v in state.items() if isinstance(v, torch.Tensor)}

    conv1_keys = [k for k in state if k.endswith("conv1.weight")]
    if conv1_keys:
        key = conv1_keys[0]
        w = state[key]
        if w.ndim == 4:
            state[key] = _adapt_first_conv_weight(w, in_chans)

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(
        f"[GMTNet] Loaded local ResNet-18 weights. "
        f"Missing: {len(missing)}, Unexpected: {len(unexpected)}"
    )


# =============================================================================
# Ground-Measure Transport
# =============================================================================


@dataclass
class TransportPlan:
    """Sparse local fine->coarse transport geometry reused by pyramid/decoder."""

    weights: torch.Tensor  # learned physical coupling [B, K, Ht, Wt]
    reference_weights: torch.Tensor  # neutral physical coupling, same shape
    source_hw: Tuple[int, int]
    kernel_size: int
    stride: int
    padding: int


class SupportGeometryHead(nn.Module):
    """Predicts only support geometry, never semantic channel values.

    Output channels:
      0: dx residual
      1: dy residual
      2: log-aspect residual
      3: orientation residual

    The final projection is zero initialized, giving centered isotropic support at
    initialization.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.out = nn.Conv2d(channels, 4, 1, bias=True)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.body(x))


class GroundMeasureRestriction(nn.Module):
    """Learned physical-support restriction from one encoder lattice to the next.

    The operator assigns each source feature a 2-D Gaussian ground support. Local
    fine->coarse transport weights are obtained from Gaussian product overlap with
    a canonical target support. The weights are normalized to a partition of unity.

    This module returns a TransportPlan. The same plan is later reused to:
      1) transport earlier pyramid features toward the deepest lattice, and
      2) construct reciprocal coarse->fine decoder transport by normalized transpose.
    """

    def __init__(
        self,
        channels: int,
        source_stride: int,
        target_stride: int,
        init_sigma_m: float,
        kernel_size: int = 3,
        scale_range: float = 4.0,
        center_offset_ratio: float = 0.75,
        theta_max: float = math.pi / 2.0,
        eps: float = 1e-6,
        force_neutral: bool = False,
    ):
        super().__init__()
        if kernel_size % 2 != 1:
            raise ValueError("kernel_size must be odd.")
        if target_stride != 2 * source_stride:
            raise ValueError("GMTNet currently assumes adjacent x2 pyramid transitions.")

        self.source_stride = int(source_stride)
        self.target_stride = int(target_stride)
        self.kernel_size = int(kernel_size)
        self.stride = 2
        self.padding = kernel_size // 2
        # Maximum content-dependent anisotropy ratio.
        #
        # With scale_range=4:
        #
        #     max(sx, sy) / min(sx, sy) <= 4
        #
        # while local physical support area remains constant.
        self.scale_log_range = (
            0.5
            * math.log(float(scale_range))
        )
        self.center_offset_ratio = float(center_offset_ratio)
        self.theta_max = float(theta_max)
        self.eps = float(eps)
        self.force_neutral = bool(force_neutral)
        # Physical support scale:
        #
        #     sigma = init_sigma_m * exp(log_sigma_offset)
        #
        # The trainable offset begins at zero. Therefore AdamW weight decay toward
        # zero regularizes the scale toward its neutral physical initialization
        # rather than toward an absolute sigma of 1 metre.
        self.register_buffer(
            "init_base_sigma_m",
            torch.tensor(
                float(init_sigma_m),
                dtype=torch.float32,
            ),
        )
        self.log_sigma_offset = nn.Parameter(
            torch.zeros(
                (),
                dtype=torch.float32,
            )
        )

        self.geometry = SupportGeometryHead(channels)

        if self.force_neutral:
            self.log_sigma_offset.requires_grad_(False)

            for parameter in self.geometry.parameters():
                parameter.requires_grad_(False)

        offsets = torch.arange(-self.padding, self.padding + 1, dtype=torch.float32)
        yy, xx = torch.meshgrid(offsets, offsets, indexing="ij")
        self.register_buffer("kernel_dx", xx.reshape(1, -1, 1), persistent=False)
        self.register_buffer("kernel_dy", yy.reshape(1, -1, 1), persistent=False)

        self.last_stats: Dict[str, float] = {}

    def _support_parameters(self, x: torch.Tensor):
        raw = self.geometry(x)

        base_sigma = (
            self.init_base_sigma_m.to(
                device=x.device,
                dtype=x.dtype,
            )
            * self.log_sigma_offset.to(
                dtype=x.dtype,
            ).exp()
        ).clamp_min(1e-4)

        # ---------------------------------------------------------------
        # Physical support center displacement
        # ---------------------------------------------------------------

        max_shift = (
            self.center_offset_ratio
            * base_sigma
        )

        dx = (
            max_shift
            * torch.tanh(raw[:, 0:1])
        )

        dy = (
            max_shift
            * torch.tanh(raw[:, 1:2])
        )

        # ---------------------------------------------------------------
        # Area-conservative anisotropic deformation
        #
        #     sx = sigma * exp(+a)
        #     sy = sigma * exp(-a)
        #
        # Therefore:
        #
        #     sx * sy = sigma^2
        #
        # The global stage scale may change through log_sigma_offset.
        # Local content can only change aspect, orientation, and center.
        # ---------------------------------------------------------------

        log_aspect = (
            self.scale_log_range
            * torch.tanh(raw[:, 2:3])
        )

        sx = (
            base_sigma
            * torch.exp(log_aspect)
        )

        sy = (
            base_sigma
            * torch.exp(-log_aspect)
        )

        theta = (
            self.theta_max
            * torch.tanh(raw[:, 3:4])
        )

        return (
            dx,
            dy,
            sx,
            sy,
            theta,
            base_sigma,
        )


    @staticmethod
    def _prepare_gsd(
        gsd,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Normalize scalar or per-sample GSD to [B, 1, 1].

        Accepted forms:
            Python float
            scalar tensor
            tensor [1]
            tensor [B]
        """
        b = x.shape[0]

        gsd_tensor = torch.as_tensor(
            gsd,
            device=x.device,
            dtype=x.dtype,
        )

        if gsd_tensor.ndim == 0:
            gsd_tensor = gsd_tensor.reshape(1)

        gsd_tensor = gsd_tensor.reshape(-1)

        if gsd_tensor.numel() == 1:
            gsd_tensor = gsd_tensor.expand(b)

        elif gsd_tensor.numel() != b:
            raise ValueError(
                "Per-sample GSD must contain either "
                f"1 value or B={b} values; "
                f"received {gsd_tensor.numel()}."
            )

        if not torch.isfinite(gsd_tensor).all():
            raise ValueError(
                "GSD contains NaN or Inf."
            )

        if not (gsd_tensor > 0).all():
            raise ValueError(
                "All GSD values must be positive."
            )

        return gsd_tensor.reshape(b, 1, 1)

    def _log_overlap(
        self,
        x: torch.Tensor,
        gsd_batch: torch.Tensor,
        dx: torch.Tensor,
        dy: torch.Tensor,
        sx: torch.Tensor,
        sy: torch.Tensor,
        theta: torch.Tensor,
        target_sigma: torch.Tensor,
    ):
        """
        Build sparse local physical-support compatibility.

        Returns:
            log_overlap : [B, K, L]
            valid       : [B, K, L]
        """
        b, _, h, w = x.shape

        def unfold_scalar(z: torch.Tensor) -> torch.Tensor:
            return F.unfold(
                z,
                kernel_size=self.kernel_size,
                padding=self.padding,
                stride=self.stride,
            )

        dx_p = unfold_scalar(dx)
        dy_p = unfold_scalar(dy)
        sx_p = unfold_scalar(sx)
        sy_p = unfold_scalar(sy)
        th_p = unfold_scalar(theta)

        valid = unfold_scalar(
            torch.ones(
                (b, 1, h, w),
                device=x.device,
                dtype=x.dtype,
            )
        ) > 0.5

        source_step_m = (
            gsd_batch
            * float(self.source_stride)
        )

        rel_x = (
            self.kernel_dx.to(
                device=x.device,
                dtype=x.dtype,
            )
            * source_step_m
            + dx_p
        )

        rel_y = (
            self.kernel_dy.to(
                device=x.device,
                dtype=x.dtype,
            )
            * source_step_m
            + dy_p
        )

        cos_t = torch.cos(th_p)
        sin_t = torch.sin(th_p)

        sx2 = sx_p.square()
        sy2 = sy_p.square()

        sxx = (
            cos_t.square() * sx2
            + sin_t.square() * sy2
        )

        syy = (
            sin_t.square() * sx2
            + cos_t.square() * sy2
        )

        sxy = (
            cos_t
            * sin_t
            * (sx2 - sy2)
        )

        target_var = target_sigma.square()

        a = sxx + target_var
        c = syy + target_var
        bxy = sxy

        det = (
            a * c
            - bxy.square()
        ).clamp_min(self.eps)

        mahal = (
            c * rel_x.square()
            - 2.0 * bxy * rel_x * rel_y
            + a * rel_y.square()
        ) / det

        log_overlap = (
            -0.5 * mahal
            - 0.5 * torch.log(det)
        )

        log_overlap = log_overlap.masked_fill(
            ~valid,
            -1e4,
        )

        return log_overlap, valid


    @staticmethod
    def _target_normalize(
        log_overlap: torch.Tensor,
        valid: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        """
        Convert physical-support compatibility into a target-normalized
        partition-of-unity transport plan.

        No hard uniform source marginal is imposed. The spatial distribution
        therefore remains determined by the physical support geometry instead
        of collapsing toward a lattice-determined interpolation stencil.
        """
        shifted = (
            log_overlap
            - log_overlap.max(
                dim=1,
                keepdim=True,
            ).values
        )

        weights = (
            torch.exp(shifted)
            * valid.to(
                dtype=log_overlap.dtype,
            )
        )

        weights = weights / (
            weights.sum(
                dim=1,
                keepdim=True,
            ).clamp_min(eps)
        )

        return weights


    def _build_weights(
        self,
        x: torch.Tensor,
        gsd,
    ):
        b, _, h, w = x.shape

        gsd_batch = self._prepare_gsd(
            gsd,
            x,
        )

        (
            dx,
            dy,
            sx,
            sy,
            theta,
            base_sigma,
        ) = self._support_parameters(x)

        # ===============================================================
        # Learned physical support plan
        # ===============================================================

        (
            learned_log_overlap,
            valid,
        ) = self._log_overlap(
            x=x,
            gsd_batch=gsd_batch,
            dx=dx,
            dy=dy,
            sx=sx,
            sy=sy,
            theta=theta,
            target_sigma=(
                2.0
                * base_sigma
            ).to(dtype=x.dtype),
        )

        weights = self._target_normalize(
            learned_log_overlap,
            valid,
            self.eps,
        )

        # ===============================================================
        # Neutral physical reference
        #
        # Fixed to the original stage support and current image GSD.
        # It does not contain learned deformation.
        # ===============================================================

        with torch.no_grad():

            neutral_sigma = (
                self.init_base_sigma_m.to(
                    device=x.device,
                    dtype=x.dtype,
                )
            )

            zeros = torch.zeros(
                (b, 1, h, w),
                device=x.device,
                dtype=x.dtype,
            )

            neutral_s = (
                torch.ones_like(zeros)
                * neutral_sigma
            )

            (
                reference_log_overlap,
                reference_valid,
            ) = self._log_overlap(
                x=x,
                gsd_batch=gsd_batch,
                dx=zeros,
                dy=zeros,
                sx=neutral_s,
                sy=neutral_s,
                theta=zeros,
                target_sigma=(
                    2.0
                    * neutral_sigma
                ),
            )

            reference_weights = (
                self._target_normalize(
                    reference_log_overlap,
                    reference_valid,
                    self.eps,
                )
            )

        # ===============================================================
        # Restore explicit target lattice
        # ===============================================================

        target_h = (
            h
            + 2 * self.padding
            - self.kernel_size
        ) // self.stride + 1

        target_w = (
            w
            + 2 * self.padding
            - self.kernel_size
        ) // self.stride + 1

        expected_l = (
            target_h
            * target_w
        )

        if weights.shape[-1] != expected_l:
            raise RuntimeError(
                "GMT transport lattice mismatch."
            )

        weights = weights.reshape(
            b,
            self.kernel_size
            * self.kernel_size,
            target_h,
            target_w,
        )

        reference_weights = (
            reference_weights.reshape(
                b,
                self.kernel_size
                * self.kernel_size,
                target_h,
                target_w,
            )
        )

        # ===============================================================
        # Diagnostics
        # ===============================================================

        with torch.no_grad():

            anisotropy = (
                torch.maximum(sx, sy)
                / torch.minimum(
                    sx,
                    sy,
                ).clamp_min(self.eps)
            )

            shift = torch.sqrt(
                dx.square()
                + dy.square()
            )

            # Exactly one apart from floating-point error.
            support_area_ratio = (
                (sx * sy)
                / base_sigma.square()
            )

            target_error = (
                weights.sum(dim=1)
                - 1.0
            ).abs()

            learned_source_load = F.fold(
                weights.reshape(
                    b,
                    self.kernel_size
                    * self.kernel_size,
                    expected_l,
                ),
                output_size=(h, w),
                kernel_size=self.kernel_size,
                padding=self.padding,
                stride=self.stride,
            )

            reference_source_load = F.fold(
                reference_weights.reshape(
                    b,
                    self.kernel_size
                    * self.kernel_size,
                    expected_l,
                ),
                output_size=(h, w),
                kernel_size=self.kernel_size,
                padding=self.padding,
                stride=self.stride,
            )

            source_load_ratio = (
                learned_source_load
                / reference_source_load
                .clamp_min(self.eps)
            )

            log_transport_delta = (
                weights
                .clamp_min(self.eps)
                .log()
                - reference_weights
                .clamp_min(self.eps)
                .log()
            )

            self.last_stats = {
                "base_sigma_m":
                    float(
                        base_sigma
                        .detach()
                        .cpu()
                    ),

                "mean_gsd_m_per_px":
                    float(
                        gsd_batch
                        .mean()
                        .detach()
                        .cpu()
                    ),

                "min_gsd_m_per_px":
                    float(
                        gsd_batch
                        .min()
                        .detach()
                        .cpu()
                    ),

                "max_gsd_m_per_px":
                    float(
                        gsd_batch
                        .max()
                        .detach()
                        .cpu()
                    ),

                "mean_sigma_x_m":
                    float(
                        sx.mean()
                        .detach()
                        .cpu()
                    ),

                "mean_sigma_y_m":
                    float(
                        sy.mean()
                        .detach()
                        .cpu()
                    ),

                "mean_anisotropy":
                    float(
                        anisotropy
                        .mean()
                        .detach()
                        .cpu()
                    ),

                "mean_center_shift_m":
                    float(
                        shift.mean()
                        .detach()
                        .cpu()
                    ),

                "mean_support_area_ratio":
                    float(
                        support_area_ratio
                        .mean()
                        .detach()
                        .cpu()
                    ),

                "max_support_area_error":
                    float(
                        (
                            support_area_ratio
                            - 1.0
                        )
                        .abs()
                        .max()
                        .detach()
                        .cpu()
                    ),

                "mean_plan_entropy":
                    float(
                        (
                            -(
                                weights
                                * weights
                                .clamp_min(self.eps)
                                .log()
                            ).sum(dim=1)
                        )
                        .mean()
                        .detach()
                        .cpu()
                    ),

                "max_target_partition_error":
                    float(
                        target_error
                        .max()
                        .detach()
                        .cpu()
                    ),

                "mean_source_load_ratio":
                    float(
                        source_load_ratio
                        .mean()
                        .detach()
                        .cpu()
                    ),

                "max_source_load_ratio":
                    float(
                        source_load_ratio
                        .max()
                        .detach()
                        .cpu()
                    ),

                "mean_abs_log_transport_delta":
                    float(
                        log_transport_delta
                        .abs()
                        .mean()
                        .detach()
                        .cpu()
                    ),
            }

        return (
            weights,
            reference_weights,
        )


    def make_plan(self, x: torch.Tensor, gsd) -> TransportPlan:

        (
            weights,
            reference_weights,
        ) = self._build_weights(
            x,
            gsd=gsd,
        )

        if self.force_neutral:
            weights = reference_weights

        ht, wt = weights.shape[-2:]

        expected_h = (
            x.shape[-2]
            + 2 * self.padding
            - self.kernel_size
        ) // self.stride + 1

        expected_w = (
            x.shape[-1]
            + 2 * self.padding
            - self.kernel_size
        ) // self.stride + 1

        if (ht, wt) != (
            expected_h,
            expected_w,
        ):
            raise RuntimeError(
                "Unexpected GMT transport plan shape."
            )

        return TransportPlan(
            weights=weights,
            reference_weights=reference_weights,
            source_hw=(
                x.shape[-2],
                x.shape[-1],
            ),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
        )


    @staticmethod
    def reference_plan(
        plan: TransportPlan,
    ) -> TransportPlan:
        """
        Return the canonical physical reference corresponding to a learned
        transport plan.

        The source/target lattice geometry is unchanged. Only the learned
        transport weights are replaced by their neutral physical reference.
        """
        return TransportPlan(
            weights=plan.reference_weights,
            reference_weights=plan.reference_weights,
            source_hw=plan.source_hw,
            kernel_size=plan.kernel_size,
            stride=plan.stride,
            padding=plan.padding,
        )


    @staticmethod
    def transported_conv2d(
        x: torch.Tensor,
        conv: nn.Conv2d,
        plan: TransportPlan,
        eps: float = 1e-6,
    ) -> torch.Tensor:
        """
        Exact original pretrained convolution plus a bounded GMT spatial
        residual.

        Neutral physical geometry:
            learned plan == reference plan
            transport delta == 0
            output == conv(x)

        Learned geometry:
            GMT deforms how the original pretrained spatial kernel responds
            without replacing its semantic transformation.
        """
        if conv.groups != 1:
            raise ValueError(
                "GMT transported convolution "
                "currently requires groups=1."
            )

        if tuple(conv.kernel_size) != (
            plan.kernel_size,
            plan.kernel_size,
        ):
            raise ValueError(
                "Transport kernel and "
                "convolution kernel must match."
            )

        # ---------------------------------------------------------------
        # Exact pretrained anchor
        # ---------------------------------------------------------------

        base = conv(x)

        b, c, _, _ = x.shape

        patches = F.unfold(
            x,
            kernel_size=conv.kernel_size,
            dilation=conv.dilation,
            padding=conv.padding,
            stride=conv.stride,
        )

        k2 = (
            plan.kernel_size
            * plan.kernel_size
        )

        l = patches.shape[-1]

        if l != (
            plan.weights.shape[-2]
            * plan.weights.shape[-1]
        ):
            raise RuntimeError(
                "Transported convolution "
                "lattice mismatch."
            )

        patches = patches.view(
            b,
            c,
            k2,
            l,
        )

        learned = plan.weights.reshape(
            b,
            k2,
            l,
        )

        reference = (
            plan.reference_weights.reshape(
                b,
                k2,
                l,
            )
        )

        # ---------------------------------------------------------------
        # Relative physical deformation
        #
        # log-ratio expresses deformation relative to neutral support.
        # tanh guarantees bounded residual modulation in (-1, 1).
        # ---------------------------------------------------------------

        log_delta = (
            learned
            .clamp_min(eps)
            .log()
            - reference
            .clamp_min(eps)
            .log()
        )

        delta = torch.tanh(
            log_delta
        )

        residual_patches = (
            patches
            * delta.unsqueeze(1)
        )

        kernel = conv.weight.reshape(
            conv.out_channels,
            conv.in_channels,
            k2,
        )

        residual = torch.einsum(
            "bikl,oik->bol",
            residual_patches,
            kernel,
        )

        residual = residual.view(
            b,
            conv.out_channels,
            base.shape[-2],
            base.shape[-1],
        )

        return (
            base
            + residual
        )


    @staticmethod
    def restrict_with_plan(x: torch.Tensor, plan: TransportPlan) -> torch.Tensor:
        b, c, h, w = x.shape
        if (h, w) != plan.source_hw:
            raise ValueError(
                f"Transport source mismatch: feature {(h, w)} vs plan {plan.source_hw}."
            )

        k = plan.kernel_size
        patches = F.unfold(
            x,
            kernel_size=k,
            padding=plan.padding,
            stride=plan.stride,
        )
        l = patches.shape[-1]
        patches = patches.view(b, c, k * k, l)
        weights = plan.weights.reshape(b, k * k, l).unsqueeze(1)
        out = (patches * weights).sum(dim=2)
        return out.view(b, c, plan.weights.shape[-2], plan.weights.shape[-1])

    @staticmethod
    def prolong_with_plan(x: torch.Tensor, plan: TransportPlan, eps: float = 1e-6) -> torch.Tensor:
        """Normalized transpose transport (coarse -> fine)."""
        b, c, ht, wt = x.shape
        if (ht, wt) != tuple(plan.weights.shape[-2:]):
            raise ValueError(
                f"Transport target mismatch: feature {(ht, wt)} vs plan "
                f"{tuple(plan.weights.shape[-2:])}."
            )

        k = plan.kernel_size
        l = ht * wt
        weights = plan.weights.reshape(b, k * k, l)
        coarse = x.reshape(b, c, l)

        cols = (coarse.unsqueeze(2) * weights.unsqueeze(1)).reshape(b, c * k * k, l)
        numerator = F.fold(
            cols,
            output_size=plan.source_hw,
            kernel_size=k,
            padding=plan.padding,
            stride=plan.stride,
        )

        denominator = F.fold(
            weights,
            output_size=plan.source_hw,
            kernel_size=k,
            padding=plan.padding,
            stride=plan.stride,
        )
        return numerator / denominator.clamp_min(eps)

    def forward(self, x: torch.Tensor, gsd):
        plan = self.make_plan(x, gsd=gsd)
        out = self.restrict_with_plan(x, plan)
        return out, plan


# =============================================================================
# Lightweight standard semantic refinement (not the paper novelty)
# =============================================================================


class ResidualRefine(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.act(x + identity)


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 1):
        padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class GroundMeasurePyramid(nn.Module):
    """
    Hierarchical semantic accumulation using the same GMT couplings that form
    the encoder hierarchy.
    """

    def __init__(
        self,
        dims=(64, 128, 256, 512),
        width: int = 128,
    ):
        super().__init__()

        self.proj1 = ConvBNAct(
            dims[0],
            width,
            1,
        )

        self.proj2 = ConvBNAct(
            dims[1],
            width,
            1,
        )

        self.proj3 = ConvBNAct(
            dims[2],
            width,
            1,
        )

        self.proj4 = ConvBNAct(
            dims[3],
            width,
            1,
        )

        self.refine2 = ResidualRefine(width)
        self.refine3 = ResidualRefine(width)

        self.refine4 = nn.Sequential(
            ResidualRefine(width),
            ResidualRefine(width),
        )

    def forward(
        self,
        s1,
        s2,
        s3,
        s4,
        p12,
        p23,
        p34,
    ):
        restrict = (
            GroundMeasureRestriction
            .restrict_with_plan
        )

        h1 = self.proj1(s1)

        h2 = self.refine2(
            restrict(
                h1,
                p12,
            )
            + self.proj2(s2)
        )

        h3 = self.refine3(
            restrict(
                h2,
                p23,
            )
            + self.proj3(s3)
        )

        h4 = self.refine4(
            restrict(
                h3,
                p34,
            )
            + self.proj4(s4)
        )

        return h4


class ReciprocalGMTDecoder(nn.Module):
    """Decoder whose spatial geometry is the normalized transpose of encoder GMT."""

    def __init__(self, num_classes: int, dims=(64, 128, 256), width: int = 128):
        super().__init__()
        self.skip3 = ConvBNAct(dims[2], width, 1)
        self.skip2 = ConvBNAct(dims[1], width, 1)
        self.skip1 = ConvBNAct(dims[0], width, 1)

        self.refine3 = nn.Sequential(ResidualRefine(width), ResidualRefine(width))
        self.refine2 = nn.Sequential(ResidualRefine(width), ResidualRefine(width))
        self.refine1 = nn.Sequential(ResidualRefine(width), ResidualRefine(width))

        self.classifier = nn.Conv2d(width, num_classes, 1)

    def forward(self, deep, s1, s2, s3, p12, p23, p34, output_hw):
        prolong = GroundMeasureRestriction.prolong_with_plan

        x = prolong(deep, p34)
        x = self.refine3(x + self.skip3(s3))

        x = prolong(x, p23)
        x = self.refine2(x + self.skip2(s2))

        x = prolong(x, p12)
        x = self.refine1(x + self.skip1(s1))

        x = self.classifier(x)
        return F.interpolate(x, size=output_hw, mode="bilinear", align_corners=True)


# =============================================================================
# GMTNet
# =============================================================================


class GMTNet(nn.Module):
    """Ground-Measure Transport Network for remote-sensing semantic segmentation.

    Paper-facing identity:
        image + known GSD -> GMTNet -> semantic map

    The pretrained ResNet-18 semantic transformations are retained. GMT
    reparameterizes the physical support of the three stride-changing hierarchy
    transitions, reuses those transport plans for hierarchical aggregation, and
    uses their normalized transposes in decoding.
    """

    def __init__(
        self,
        num_classes: int,
        in_chans: int = 3,
        gsd: float = 0.30,
        backbone_ckpt: str = None,
        decoder_width: int = 128,
        transport_kernel: int = 3,
    ):
        super().__init__()
        if gsd <= 0:
            raise ValueError("gsd must be positive.")
        self.gsd = float(gsd)

        # Keep this attribute name so the locked config's backbone LR rule remains valid.
        self.backbone = timm.create_model(
            "resnet18",
            pretrained=False,
            in_chans=in_chans,
            num_classes=0,
            global_pool="",
        )

        if backbone_ckpt is None:
            backbone_ckpt = os.environ.get(
                "UMFORMER_BACKBONE_CKPT",
                os.path.abspath(os.path.join(
                    os.path.dirname(__file__),
                    "..", "..", "..",
                    "pretrain_weights",
                    "resnet18.fb_swsl_ig1b_ft_in1k.pth",
                )),
            )

        if not (
            backbone_ckpt
            and os.path.isfile(backbone_ckpt)
        ):
            raise FileNotFoundError(
                "GMTNet-R18 requires the pretrained "
                "ResNet-18 backbone checkpoint. "
                f"Not found at: {backbone_ckpt}"
            )

        _load_local_resnet18_weights(
            self.backbone,
            backbone_ckpt,
            in_chans=in_chans,
        )

        # Keep the original pretrained stride-2 ResNet transitions intact.
        # GMT learns a bounded physical-support deformation around their exact
        # pretrained spatial transformation.
        self._validate_backbone_transitions()

        # Initial support scales are physical metres, not pixels. They form a fixed
        # geometric progression and remain learnable thereafter.
        self.gmt12 = GroundMeasureRestriction(
            channels=64,
            source_stride=4,
            target_stride=8,
            init_sigma_m=0.25,
            kernel_size=transport_kernel,
        )
        self.gmt23 = GroundMeasureRestriction(
            channels=128,
            source_stride=8,
            target_stride=16,
            init_sigma_m=0.50,
            kernel_size=transport_kernel,
        )
        self.gmt34 = GroundMeasureRestriction(
            channels=256,
            source_stride=16,
            target_stride=32,
            init_sigma_m=1.00,
            kernel_size=transport_kernel,
        )

        self.pyramid = GroundMeasurePyramid(width=decoder_width)
        self.decoder = ReciprocalGMTDecoder(
            num_classes=num_classes,
            width=decoder_width,
        )

    def _validate_backbone_transitions(self) -> None:
        """
        GMTNet keeps the original pretrained ResNet transition convolutions
        exactly at stride 2.
        """
        for layer_name in (
            "layer2",
            "layer3",
            "layer4",
        ):
            block = getattr(
                self.backbone,
                layer_name,
            )[0]

            if tuple(block.conv1.kernel_size) != (3, 3):
                raise RuntimeError(
                    f"Unexpected transition kernel in {layer_name}."
                )

            if tuple(block.conv1.stride) != (2, 2):
                raise RuntimeError(
                    f"{layer_name}[0].conv1 must retain stride 2."
                )

            if block.downsample is None:
                raise RuntimeError(
                    f"{layer_name}[0] requires pretrained downsample."
                )


    def _forward_transition_block(
        self,
        block,
        x: torch.Tensor,
        plan: TransportPlan,
    ) -> torch.Tensor:
        """
        Execute a pretrained ResNet BasicBlock while GMT reparameterizes only
        its stride-changing 3x3 spatial support.
        """
        shortcut = x

        x = (
            GroundMeasureRestriction
            .transported_conv2d(
                x,
                block.conv1,
                plan,
            )
        )

        x = block.bn1(x)

        if hasattr(block, "drop_block"):
            x = block.drop_block(x)

        x = block.act1(x)

        if hasattr(block, "aa"):
            x = block.aa(x)

        x = block.conv2(x)
        x = block.bn2(x)

        if (
            hasattr(block, "se")
            and block.se is not None
        ):
            x = block.se(x)

        if (
            hasattr(block, "drop_path")
            and block.drop_path is not None
        ):
            x = block.drop_path(x)

        shortcut = block.downsample(
            shortcut
        )

        x = x + shortcut
        x = block.act2(x)

        return x


    def _forward_transition_stage(
        self,
        layer,
        x: torch.Tensor,
        plan: TransportPlan,
    ) -> torch.Tensor:

        x = self._forward_transition_block(
            layer[0],
            x,
            plan,
        )

        for block in list(layer.children())[1:]:
            x = block(x)

        return x


    def _stem_and_stage1(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.act1(x)
        x = self.backbone.maxpool(x)
        return self.backbone.layer1(x)

    def support_statistics(self) -> Dict[str, Dict[str, float]]:
        return {
            "S1_to_S2": dict(self.gmt12.last_stats),
            "S2_to_S3": dict(self.gmt23.last_stats),
            "S3_to_S4": dict(self.gmt34.last_stats),
        }

    def forward(
        self,
        x: torch.Tensor,
        gsd=None,
    ) -> torch.Tensor:
        output_hw = x.shape[-2:]

        effective_gsd = (
            self.gsd
            if gsd is None
            else gsd
        )

        s1 = self._stem_and_stage1(x)  # stride 4, 64 channels

        p12 = self.gmt12.make_plan(
            s1,
            effective_gsd,
        )

        # ---------------------------------------------------------------
        # Reference-anchored shallow semantic transition
        #
        # P12 geometry remains adaptive and trainable for later cross-scale
        # transport. However, the first pretrained semantic downsampling
        # transition is protected from shallow content-conditioned spatial
        # deformation.
        # ---------------------------------------------------------------

        p12_encoder = (
            GroundMeasureRestriction
            .reference_plan(p12)
        )

        s2 = self._forward_transition_stage(
            self.backbone.layer2,
            s1,
            p12_encoder,
        )

        p23 = self.gmt23.make_plan(
            s2,
            effective_gsd,
        )

        s3 = self._forward_transition_stage(
            self.backbone.layer3,
            s2,
            p23,
        )

        p34 = self.gmt34.make_plan(
            s3,
            effective_gsd,
        )

        s4 = self._forward_transition_stage(
            self.backbone.layer4,
            s3,
            p34,
        )

        deep = self.pyramid(
            s1,
            s2,
            s3,
            s4,
            p12,
            p23,
            p34,
        )

        return self.decoder(
            deep,
            s1,
            s2,
            s3,
            p12,
            p23,
            p34,
            output_hw,
        )

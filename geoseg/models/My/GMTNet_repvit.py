import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from geoseg.models.My.GMTNet import (
    TransportPlan,
    GroundMeasureRestriction,
    GroundMeasurePyramid,
    ReciprocalGMTDecoder,
)


# =============================================================================
# Local RepViT-M2.3 checkpoint loader
# =============================================================================

def _load_local_repvit_m2_3_weights(
    model: nn.Module,
    ckpt_path: str,
) -> None:
    """
    Load the frozen converted RepViT-M2.3 450e ImageNet checkpoint.

    The checkpoint must match the current timm==1.0.22 RepViT-M2.3 layout
    exactly. No partial loading is permitted.
    """

    state = torch.load(
        ckpt_path,
        map_location="cpu",
    )

    # Allow only simple state-dict containers if ever used later.
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    result = model.load_state_dict(
        state,
        strict=True,
    )

    if result.missing_keys:
        raise RuntimeError(
            "RepViT checkpoint has missing keys: "
            f"{result.missing_keys}"
        )

    if result.unexpected_keys:
        raise RuntimeError(
            "RepViT checkpoint has unexpected keys: "
            f"{result.unexpected_keys}"
        )

    print(
        "[GMTNet-RepViT] Loaded frozen RepViT-M2.3 "
        "450e checkpoint with strict=True."
    )


# =============================================================================
# Depthwise GMT transported convolution
# =============================================================================

def transported_depthwise_conv2d(
    x: torch.Tensor,
    conv: nn.Conv2d,
    plan: TransportPlan,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Depthwise analogue of GMTNet's original transported_conv2d().

    The physical transport mathematics is unchanged.

    Original dense GMT:
        same pretrained convolution
        +
        bounded residual induced by learned-vs-reference transport geometry

    RepViT adaptation:
        same operation applied independently to each depthwise channel.

    Neutral geometry:
        learned plan == reference plan
        => residual == 0
        => output == conv(x)

    This function is intentionally restricted to true depthwise convolution.
    It is NOT a generic grouped-convolution redesign.
    """

    if not (
        conv.groups == conv.in_channels
        and conv.groups == conv.out_channels
        and conv.in_channels == conv.out_channels
    ):
        raise ValueError(
            "GMTNet-RepViT transported convolution requires "
            "true depthwise Conv2d "
            "(groups=in_channels=out_channels)."
        )

    if tuple(conv.kernel_size) != (
        plan.kernel_size,
        plan.kernel_size,
    ):
        raise ValueError(
            "Transport kernel and depthwise convolution "
            "kernel must match."
        )

    # ---------------------------------------------------------------------
    # Exact pretrained anchor
    # ---------------------------------------------------------------------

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
            "GMTNet-RepViT transported convolution "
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

    # ---------------------------------------------------------------------
    # Same bounded physical deformation as frozen GMTNet
    # ---------------------------------------------------------------------

    log_delta = (
        learned
        .clamp_min(eps)
        .log()
        -
        reference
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

    # Depthwise Conv2d weight:
    #   [C, 1, K, K]
    #
    # Each channel owns exactly one spatial kernel.
    kernel = conv.weight.reshape(
        c,
        k2,
    )

    residual = torch.einsum(
        "bikl,ik->bil",
        residual_patches,
        kernel,
    )

    residual = residual.view(
        b,
        c,
        base.shape[-2],
        base.shape[-1],
    )

    return (
        base
        + residual
    )


# =============================================================================
# GMTNet — RepViT-M2.3 backbone
# =============================================================================

class GMTNet(nn.Module):
    """
    Ground-Measure Transport Network with RepViT-M2.3 backbone.

    Backbone-only robustness/generalization variant of frozen GMTNet.

    Preserved from GMTNet-R18:
      - GroundMeasureRestriction
      - Gaussian-product physical transport geometry
      - learned/reference transport formulation
      - reference-anchored P12 encoder transition
      - adaptive P23 and P34 encoder transitions
      - GroundMeasurePyramid
      - reciprocal GMT decoder
      - GSD handling
      - decoder width
      - output behavior

    Structurally required RepViT changes only:
      - encoder dimensions: 80 / 160 / 320 / 640
      - RepViT stage execution
      - GMT residual applied to RepViT's stride-changing
        depthwise spatial_downsample convolution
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
            raise ValueError(
                "gsd must be positive."
            )

        if in_chans != 3:
            raise ValueError(
                "Frozen RepViT-M2.3 450e initialization "
                "requires in_chans=3."
            )

        self.gsd = float(gsd)

        # Keep the attribute name `backbone` so the existing
        # optimizer grouping rule "backbone.*" remains valid.
        #
        # Use the normal classification-form RepViT because the converted
        # checkpoint was verified strict=True against this exact timm layout.
        # GMTNet bypasses the classification head and consumes only
        # stem + stages.
        self.backbone = timm.create_model(
            "repvit_m2_3",
            pretrained=False,
        )

        if backbone_ckpt is None:
            backbone_ckpt = os.environ.get(
                "UMFORMER_REPVIT_BACKBONE_CKPT",
                os.path.abspath(os.path.join(
                    os.path.dirname(__file__),
                    "..", "..", "..",
                    "pretrain_weights",
                    "repvit_m2_3_450e_timm_converted.pth",
                )),
            )

        if not (
            backbone_ckpt
            and os.path.isfile(backbone_ckpt)
        ):
            raise FileNotFoundError(
                "GMTNet-RepViT requires the frozen local "
                "RepViT-M2.3 checkpoint. Not found at: "
                f"{backbone_ckpt}"
            )

        _load_local_repvit_m2_3_weights(
            self.backbone,
            backbone_ckpt,
        )

        self._validate_backbone()

        # -----------------------------------------------------------------
        # Frozen GMT physical-support initialization.
        #
        # Only channel dimensions change because RepViT stage outputs are:
        # 80 / 160 / 320 / 640.
        #
        # Spatial hierarchy remains:
        # stride 4 / 8 / 16 / 32.
        # -----------------------------------------------------------------

        self.gmt12 = GroundMeasureRestriction(
            channels=80,
            source_stride=4,
            target_stride=8,
            init_sigma_m=0.25,
            kernel_size=transport_kernel,
        )

        self.gmt23 = GroundMeasureRestriction(
            channels=160,
            source_stride=8,
            target_stride=16,
            init_sigma_m=0.50,
            kernel_size=transport_kernel,
        )

        self.gmt34 = GroundMeasureRestriction(
            channels=320,
            source_stride=16,
            target_stride=32,
            init_sigma_m=1.00,
            kernel_size=transport_kernel,
        )

        # Same GMT pyramid and decoder.
        # Only backbone interface dimensions change.
        self.pyramid = GroundMeasurePyramid(
            dims=(80, 160, 320, 640),
            width=decoder_width,
        )

        self.decoder = ReciprocalGMTDecoder(
            num_classes=num_classes,
            dims=(80, 160, 320),
            width=decoder_width,
        )


    # =========================================================================
    # Backbone validation
    # =========================================================================

    def _validate_backbone(self) -> None:
        """
        Fail loudly if the installed timm RepViT implementation differs
        from the frozen architecture assumptions.
        """

        if len(self.backbone.stages) != 4:
            raise RuntimeError(
                "Expected exactly four RepViT stages."
            )

        expected_depths = (
            6,
            6,
            34,
            2,
        )

        for i, expected_depth in enumerate(
            expected_depths
        ):
            actual_depth = len(
                self.backbone.stages[i].blocks
            )

            if actual_depth != expected_depth:
                raise RuntimeError(
                    f"Unexpected RepViT stage {i} depth: "
                    f"{actual_depth}, expected {expected_depth}."
                )

        # Stage 0 must not spatially downsample.
        if not isinstance(
            self.backbone.stages[0].downsample,
            nn.Identity,
        ):
            raise RuntimeError(
                "RepViT stage 0 downsample must remain Identity."
            )

        expected_channels = (
            80,
            160,
            320,
        )

        for stage_idx, channels in zip(
            (1, 2, 3),
            expected_channels,
        ):
            down = (
                self.backbone
                .stages[stage_idx]
                .downsample
            )

            conv = (
                down
                .spatial_downsample
                .c
            )

            if tuple(conv.kernel_size) != (3, 3):
                raise RuntimeError(
                    f"RepViT stage {stage_idx} spatial "
                    "transition must remain 3x3."
                )

            if tuple(conv.stride) != (2, 2):
                raise RuntimeError(
                    f"RepViT stage {stage_idx} spatial "
                    "transition must remain stride 2."
                )

            if conv.in_channels != channels:
                raise RuntimeError(
                    f"Unexpected stage {stage_idx} "
                    f"input channels: {conv.in_channels}."
                )

            if conv.out_channels != channels:
                raise RuntimeError(
                    f"Unexpected stage {stage_idx} "
                    f"spatial output channels: "
                    f"{conv.out_channels}."
                )

            if conv.groups != channels:
                raise RuntimeError(
                    f"RepViT stage {stage_idx} spatial "
                    "transition must remain depthwise."
                )


    # =========================================================================
    # Exact RepViT transition execution with GMT spatial support
    # =========================================================================

    def _forward_transition_downsample(
        self,
        downsample,
        x: torch.Tensor,
        plan: TransportPlan,
    ) -> torch.Tensor:
        """
        Reproduce timm RepVitDownsample.forward() exactly, except that GMT
        reparameterizes only the stride-changing depthwise 3x3 convolution.

        Native timm order:
            pre_block
            -> spatial_downsample
            -> channel_downsample
            -> FFN
            -> residual add
        """

        # Original pretrained pre-transition semantic block.
        x = downsample.pre_block(x)

        # ---------------------------------------------------------------
        # Original ConvNorm:
        #
        # spatial_downsample(x)
        #   = spatial_downsample.bn(
        #         spatial_downsample.c(x)
        #     )
        #
        # Replace ONLY .c(x) by its GMT transported equivalent.
        # BN remains the exact pretrained RepViT BN.
        # ---------------------------------------------------------------

        spatial = downsample.spatial_downsample

        x = transported_depthwise_conv2d(
            x,
            spatial.c,
            plan,
        )

        x = spatial.bn(x)

        # Exact pretrained 1x1 channel projection + BN.
        x = downsample.channel_downsample(x)

        # Exact RepViT FFN residual.
        identity = x

        x = downsample.ffn(x)

        x = x + identity

        return x


    def _forward_transition_stage(
        self,
        stage,
        x: torch.Tensor,
        plan: TransportPlan,
    ) -> torch.Tensor:
        """
        Execute a RepViT hierarchy transition followed by the untouched
        pretrained stage blocks.
        """

        x = self._forward_transition_downsample(
            stage.downsample,
            x,
            plan,
        )

        x = stage.blocks(x)

        return x


    def _stem_and_stage1(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        RepViT stem + first 1/4-resolution stage.
        """

        x = self.backbone.stem(x)

        # Stage 0 has Identity downsample.
        x = self.backbone.stages[0](x)

        return x


    # =========================================================================
    # Diagnostics
    # =========================================================================

    def support_statistics(
        self,
    ) -> Dict[str, Dict[str, float]]:
        return {
            "S1_to_S2": dict(
                self.gmt12.last_stats
            ),
            "S2_to_S3": dict(
                self.gmt23.last_stats
            ),
            "S3_to_S4": dict(
                self.gmt34.last_stats
            ),
        }


    # =========================================================================
    # Forward
    # =========================================================================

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

        # ---------------------------------------------------------------
        # Stage 1
        # stride 4
        # 80 channels
        # ---------------------------------------------------------------

        s1 = self._stem_and_stage1(x)

        p12 = self.gmt12.make_plan(
            s1,
            effective_gsd,
        )

        # ---------------------------------------------------------------
        # Preserve frozen GMTNet P12 rule:
        #
        # Adaptive P12 remains available for pyramid/decoder transport,
        # but the shallow encoder transition itself receives the neutral
        # physical reference plan.
        # ---------------------------------------------------------------

        p12_encoder = (
            GroundMeasureRestriction
            .reference_plan(p12)
        )

        # ---------------------------------------------------------------
        # Stage 2
        # stride 8
        # 160 channels
        # ---------------------------------------------------------------

        s2 = self._forward_transition_stage(
            self.backbone.stages[1],
            s1,
            p12_encoder,
        )

        p23 = self.gmt23.make_plan(
            s2,
            effective_gsd,
        )

        # ---------------------------------------------------------------
        # Stage 3
        # stride 16
        # 320 channels
        # ---------------------------------------------------------------

        s3 = self._forward_transition_stage(
            self.backbone.stages[2],
            s2,
            p23,
        )

        p34 = self.gmt34.make_plan(
            s3,
            effective_gsd,
        )

        # ---------------------------------------------------------------
        # Stage 4
        # stride 32
        # 640 channels
        # ---------------------------------------------------------------

        s4 = self._forward_transition_stage(
            self.backbone.stages[3],
            s3,
            p34,
        )

        # ---------------------------------------------------------------
        # Same GMT hierarchical accumulation.
        # ---------------------------------------------------------------

        deep = self.pyramid(
            s1,
            s2,
            s3,
            s4,
            p12,
            p23,
            p34,
        )

        # ---------------------------------------------------------------
        # Same reciprocal GMT decoder.
        # ---------------------------------------------------------------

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

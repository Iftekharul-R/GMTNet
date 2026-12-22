import os
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from geoseg.models.My.GMTNet import (
    TransportPlan,
    GroundMeasureRestriction,
    GroundMeasurePyramid,
    ReciprocalGMTDecoder,
)

from geoseg.models.My.DCSwin_swin_reference import (
    SwinTransformer,
)


# =============================================================================
# Exact DC-Swin Swin-S backbone checkpoint loader
# =============================================================================

def _load_local_swin_small_weights(
    model: nn.Module,
    ckpt_path: str,
) -> None:
    """
    Load exactly the backbone.* states used by reproduced DC-Swin Small.

    Frozen checkpoint:
        stseg_small.pth

    No partial loading is permitted.
    """

    state = torch.load(
        ckpt_path,
        map_location="cpu",
    )

    if not (
        isinstance(state, dict)
        and "state_dict" in state
    ):
        raise RuntimeError(
            "Unexpected stseg_small.pth checkpoint structure."
        )

    full_state = state["state_dict"]

    backbone_state = {
        k[len("backbone."):]: v
        for k, v in full_state.items()
        if k.startswith("backbone.")
    }

    target_state = model.state_dict()

    missing = sorted(
        set(target_state) - set(backbone_state)
    )
    unexpected = sorted(
        set(backbone_state) - set(target_state)
    )

    shape_mismatch = []

    for key in sorted(
        set(backbone_state) & set(target_state)
    ):
        if (
            tuple(backbone_state[key].shape)
            != tuple(target_state[key].shape)
        ):
            shape_mismatch.append(
                (
                    key,
                    tuple(backbone_state[key].shape),
                    tuple(target_state[key].shape),
                )
            )

    if missing or unexpected or shape_mismatch:
        raise RuntimeError(
            "DC-Swin Small backbone checkpoint does not "
            "exactly match the frozen Swin-S architecture.\n"
            f"Missing: {missing}\n"
            f"Unexpected: {unexpected}\n"
            f"Shape mismatch: {shape_mismatch}"
        )

    result = model.load_state_dict(
        backbone_state,
        strict=True,
    )

    if result.missing_keys:
        raise RuntimeError(
            "Swin-S checkpoint has missing keys: "
            f"{result.missing_keys}"
        )

    if result.unexpected_keys:
        raise RuntimeError(
            "Swin-S checkpoint has unexpected keys: "
            f"{result.unexpected_keys}"
        )

    print(
        "[GMTNet-Swin] Loaded exact DC-Swin Swin-S "
        "backbone checkpoint with strict=True."
    )


# =============================================================================
# GMT-reparameterized native Swin PatchMerging
# =============================================================================

def transported_patch_merging(
    x: torch.Tensor,
    H: int,
    W: int,
    patch_merging: nn.Module,
    plan: TransportPlan,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Preserve native pretrained Swin PatchMerging while applying GMT's
    learned-vs-reference physical-support deformation to its four native
    spatial phase samples.

    Native Swin transition:

        x0 = x[0::2, 0::2]
        x1 = x[1::2, 0::2]
        x2 = x[0::2, 1::2]
        x3 = x[1::2, 1::2]

        concat(x0,x1,x2,x3)
            -> pretrained LayerNorm(4C)
            -> pretrained Linear(4C -> 2C)

    GMT uses a frozen 3x3 local transport lattice. Relative to the
    stride-2 target position, the four native Swin samples correspond to:

        x0 : ( 0,  0) -> kernel index 4
        x1 : (+1,  0) -> kernel index 7
        x2 : ( 0, +1) -> kernel index 5
        x3 : (+1, +1) -> kernel index 8

    Each native spatial phase is modulated by the same bounded
    learned-vs-reference deformation used by frozen GMTNet:

        delta = tanh(log(w_learned) - log(w_reference))

    Neutral geometry:

        learned == reference
        -> delta == 0
        -> phase samples unchanged
        -> exact original pretrained PatchMerging.
    """

    if x.ndim != 3:
        raise ValueError(
            "Swin PatchMerging input must have shape [B, H*W, C]."
        )

    B, L, C = x.shape

    if L != H * W:
        raise RuntimeError(
            f"Swin token lattice mismatch: {L} != {H}*{W}."
        )

    if C != patch_merging.dim:
        raise RuntimeError(
            f"PatchMerging channel mismatch: input={C}, "
            f"module={patch_merging.dim}."
        )

    if plan.kernel_size != 3:
        raise RuntimeError(
            "GMTNet-Swin currently requires the frozen "
            "3x3 GMT transport kernel."
        )

    if tuple(plan.source_hw) != (H, W):
        raise RuntimeError(
            "GMT plan/source mismatch: "
            f"plan={plan.source_hw}, tokens={(H, W)}."
        )

    # ---------------------------------------------------------------------
    # Exact native Swin spatial grouping
    # ---------------------------------------------------------------------

    x = x.view(
        B,
        H,
        W,
        C,
    )

    pad_input = (
        (H % 2 == 1)
        or (W % 2 == 1)
    )

    if pad_input:
        x = F.pad(
            x,
            (
                0,
                0,
                0,
                W % 2,
                0,
                H % 2,
            ),
        )

    x0 = x[:, 0::2, 0::2, :]
    x1 = x[:, 1::2, 0::2, :]
    x2 = x[:, 0::2, 1::2, :]
    x3 = x[:, 1::2, 1::2, :]

    Ht = x0.shape[1]
    Wt = x0.shape[2]

    if tuple(plan.weights.shape[-2:]) != (
        Ht,
        Wt,
    ):
        raise RuntimeError(
            "GMT/Swin target lattice mismatch: "
            f"plan={tuple(plan.weights.shape[-2:])}, "
            f"PatchMerging={(Ht, Wt)}."
        )

    # ---------------------------------------------------------------------
    # Same bounded physical deformation as frozen GMTNet
    # ---------------------------------------------------------------------

    learned = plan.weights
    reference = plan.reference_weights

    log_delta = (
        learned.clamp_min(eps).log()
        -
        reference.clamp_min(eps).log()
    )

    delta = torch.tanh(
        log_delta
    )

    # Flattened 3x3 row-major GMT indices:
    #
    #   0 1 2
    #   3 4 5
    #   6 7 8
    #
    # Native PatchMerging phases:
    # x0=(0,0), x1=(+1,0), x2=(0,+1), x3=(+1,+1)
    phase_indices = (
        4,
        7,
        5,
        8,
    )

    d0 = delta[:, phase_indices[0], :, :].unsqueeze(-1)
    d1 = delta[:, phase_indices[1], :, :].unsqueeze(-1)
    d2 = delta[:, phase_indices[2], :, :].unsqueeze(-1)
    d3 = delta[:, phase_indices[3], :, :].unsqueeze(-1)

    # Exact native samples + bounded GMT residual.
    x0 = x0 + x0 * d0
    x1 = x1 + x1 * d1
    x2 = x2 + x2 * d2
    x3 = x3 + x3 * d3

    # ---------------------------------------------------------------------
    # Exact pretrained Swin channel transition
    # ---------------------------------------------------------------------

    merged = torch.cat(
        [x0, x1, x2, x3],
        dim=-1,
    )

    merged = merged.view(
        B,
        -1,
        4 * C,
    )

    merged = patch_merging.norm(
        merged
    )

    merged = patch_merging.reduction(
        merged
    )

    return merged


# =============================================================================
# GMTNet — exact DC-Swin Swin-S backbone
# =============================================================================

class GMTNet(nn.Module):
    """
    Ground-Measure Transport Network with the exact Swin-S backbone used
    by the reproduced DC-Swin baseline.

    Frozen backbone specification:
        embed_dim       = 96
        depths          = (2, 2, 18, 2)
        num_heads       = (3, 6, 12, 24)
        patch_size      = 4
        window_size     = 7
        drop_path_rate  = 0.3
        frozen_stages   = 2

    Encoder dimensions:
        96 / 192 / 384 / 768

    Encoder strides:
        4 / 8 / 16 / 32

    Preserved from GMTNet:
        - GroundMeasureRestriction
        - Gaussian-product physical transport
        - learned/reference transport formulation
        - reference-anchored P12 encoder transition
        - adaptive P23/P34 encoder transitions
        - GroundMeasurePyramid
        - reciprocal GMT decoder
        - physical-GSD handling
        - decoder width

    Swin-specific compatibility adaptation:
        GMT reparameterizes the four native spatial samples entering
        pretrained PatchMerging. LayerNorm and Linear reduction remain
        the exact pretrained Swin parameters.

    At neutral geometry every transition is exactly native Swin.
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
                "Frozen DC-Swin Swin-S initialization "
                "requires in_chans=3."
            )

        if transport_kernel != 3:
            raise ValueError(
                "GMTNet-Swin requires transport_kernel=3 "
                "for the frozen GMT formulation."
            )

        self.gsd = float(gsd)

        # Keep the name `backbone` so the existing optimizer's
        # backbone.* grouping remains unchanged.
        self.backbone = SwinTransformer(
            in_chans=3,
            embed_dim=96,
            depths=(2, 2, 18, 2),
            num_heads=(3, 6, 12, 24),
            window_size=7,
            drop_path_rate=0.3,
            out_indices=(0, 1, 2, 3),
            frozen_stages=2,
        )

        if backbone_ckpt is None:
            backbone_ckpt = os.environ.get(
                "UMFORMER_SWIN_BACKBONE_CKPT",
                os.path.abspath(os.path.join(
                    os.path.dirname(__file__),
                    "..", "..", "..",
                    "pretrain_weights",
                    "stseg_small.pth",
                )),
            )

        if not (
            backbone_ckpt
            and os.path.isfile(backbone_ckpt)
        ):
            raise FileNotFoundError(
                "GMTNet-Swin requires the frozen "
                "DC-Swin stseg_small.pth checkpoint. "
                f"Not found at: {backbone_ckpt}"
            )

        _load_local_swin_small_weights(
            self.backbone,
            backbone_ckpt,
        )

        self._validate_backbone()

        # -----------------------------------------------------------------
        # Frozen GMT physical-support initialization
        # -----------------------------------------------------------------

        self.gmt12 = GroundMeasureRestriction(
            channels=96,
            source_stride=4,
            target_stride=8,
            init_sigma_m=0.25,
            kernel_size=transport_kernel,
        )

        self.gmt23 = GroundMeasureRestriction(
            channels=192,
            source_stride=8,
            target_stride=16,
            init_sigma_m=0.50,
            kernel_size=transport_kernel,
        )

        self.gmt34 = GroundMeasureRestriction(
            channels=384,
            source_stride=16,
            target_stride=32,
            init_sigma_m=1.00,
            kernel_size=transport_kernel,
        )

        self.pyramid = GroundMeasurePyramid(
            dims=(96, 192, 384, 768),
            width=decoder_width,
        )

        self.decoder = ReciprocalGMTDecoder(
            num_classes=num_classes,
            dims=(96, 192, 384),
            width=decoder_width,
        )


    # =========================================================================
    # Backbone validation
    # =========================================================================

    def _validate_backbone(
        self,
    ) -> None:

        if len(self.backbone.layers) != 4:
            raise RuntimeError(
                "Expected exactly four Swin stages."
            )

        expected_depths = (
            2,
            2,
            18,
            2,
        )

        expected_channels = (
            96,
            192,
            384,
            768,
        )

        expected_heads = (
            3,
            6,
            12,
            24,
        )

        if tuple(self.backbone.num_features) != expected_channels:
            raise RuntimeError(
                "Unexpected Swin-S stage dimensions: "
                f"{self.backbone.num_features}"
            )

        for i, (
            layer,
            depth,
            channels,
            heads,
        ) in enumerate(
            zip(
                self.backbone.layers,
                expected_depths,
                expected_channels,
                expected_heads,
            )
        ):

            if len(layer.blocks) != depth:
                raise RuntimeError(
                    f"Unexpected Swin stage {i} depth: "
                    f"{len(layer.blocks)} != {depth}."
                )

            for block in layer.blocks:
                if block.dim != channels:
                    raise RuntimeError(
                        f"Unexpected Swin stage {i} "
                        f"block dimension: {block.dim}."
                    )

                if block.num_heads != heads:
                    raise RuntimeError(
                        f"Unexpected Swin stage {i} "
                        f"attention heads: {block.num_heads}."
                    )

                if block.window_size != 7:
                    raise RuntimeError(
                        f"Unexpected Swin stage {i} "
                        f"window size: {block.window_size}."
                    )

            if i < 3:
                down = layer.downsample

                if down is None:
                    raise RuntimeError(
                        f"Swin stage {i} must have PatchMerging."
                    )

                if down.dim != channels:
                    raise RuntimeError(
                        f"Unexpected PatchMerging input channels "
                        f"at stage {i}: {down.dim}."
                    )

                expected_reduction = (
                    2 * channels,
                    4 * channels,
                )

                if tuple(
                    down.reduction.weight.shape
                ) != expected_reduction:
                    raise RuntimeError(
                        f"Unexpected PatchMerging reduction "
                        f"shape at stage {i}: "
                        f"{tuple(down.reduction.weight.shape)}."
                    )

            else:
                if layer.downsample is not None:
                    raise RuntimeError(
                        "Final Swin stage must not downsample."
                    )

        if self.backbone.frozen_stages != 2:
            raise RuntimeError(
                "GMTNet-Swin must preserve "
                "DC-Swin frozen_stages=2."
            )


    # =========================================================================
    # Stage formatting
    # =========================================================================

    def _stage_to_nchw(
        self,
        x: torch.Tensor,
        H: int,
        W: int,
        stage_index: int,
    ) -> torch.Tensor:

        norm = getattr(
            self.backbone,
            f"norm{stage_index}",
        )

        x = norm(x)

        C = self.backbone.num_features[
            stage_index
        ]

        x = (
            x.view(
                -1,
                H,
                W,
                C,
            )
            .permute(
                0,
                3,
                1,
                2,
            )
            .contiguous()
        )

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
        # Exact Swin patch embedding
        # ---------------------------------------------------------------

        x = self.backbone.patch_embed(
            x
        )

        H = x.size(2)
        W = x.size(3)

        if self.backbone.ape:
            absolute_pos_embed = F.interpolate(
                self.backbone.absolute_pos_embed,
                size=(H, W),
                mode="bicubic",
            )

            x = (
                x
                + absolute_pos_embed
            ).flatten(2).transpose(1, 2)

        else:
            x = (
                x
                .flatten(2)
                .transpose(1, 2)
            )

        x = self.backbone.pos_drop(
            x
        )

        # ---------------------------------------------------------------
        # Stage 1: stride 4, 96 channels
        # ---------------------------------------------------------------

        layer0 = self.backbone.layers[0]

        (
            x1_tokens,
            H1,
            W1,
            _native_x2,
            H2,
            W2,
        ) = layer0(
            x,
            H,
            W,
        )

        s1 = self._stage_to_nchw(
            x1_tokens,
            H1,
            W1,
            0,
        )

        p12 = self.gmt12.make_plan(
            s1,
            effective_gsd,
        )

        # Preserve the frozen GMTNet rule:
        # adaptive P12 is retained for pyramid/decoder,
        # while the encoder transition receives its neutral reference.
        p12_encoder = (
            GroundMeasureRestriction
            .reference_plan(p12)
        )

        x2_input = transported_patch_merging(
            x1_tokens,
            H1,
            W1,
            layer0.downsample,
            p12_encoder,
        )

        # ---------------------------------------------------------------
        # Stage 2: stride 8, 192 channels
        # ---------------------------------------------------------------

        layer1 = self.backbone.layers[1]

        (
            x2_tokens,
            H2_check,
            W2_check,
            _native_x3,
            H3,
            W3,
        ) = layer1(
            x2_input,
            H2,
            W2,
        )

        if (
            H2_check != H2
            or W2_check != W2
        ):
            raise RuntimeError(
                "Unexpected Swin stage-2 lattice."
            )

        s2 = self._stage_to_nchw(
            x2_tokens,
            H2,
            W2,
            1,
        )

        p23 = self.gmt23.make_plan(
            s2,
            effective_gsd,
        )

        x3_input = transported_patch_merging(
            x2_tokens,
            H2,
            W2,
            layer1.downsample,
            p23,
        )

        # ---------------------------------------------------------------
        # Stage 3: stride 16, 384 channels
        # ---------------------------------------------------------------

        layer2 = self.backbone.layers[2]

        (
            x3_tokens,
            H3_check,
            W3_check,
            _native_x4,
            H4,
            W4,
        ) = layer2(
            x3_input,
            H3,
            W3,
        )

        if (
            H3_check != H3
            or W3_check != W3
        ):
            raise RuntimeError(
                "Unexpected Swin stage-3 lattice."
            )

        s3 = self._stage_to_nchw(
            x3_tokens,
            H3,
            W3,
            2,
        )

        p34 = self.gmt34.make_plan(
            s3,
            effective_gsd,
        )

        x4_input = transported_patch_merging(
            x3_tokens,
            H3,
            W3,
            layer2.downsample,
            p34,
        )

        # ---------------------------------------------------------------
        # Stage 4: stride 32, 768 channels
        # ---------------------------------------------------------------

        layer3 = self.backbone.layers[3]

        (
            x4_tokens,
            H4_check,
            W4_check,
            _,
            _,
            _,
        ) = layer3(
            x4_input,
            H4,
            W4,
        )

        if (
            H4_check != H4
            or W4_check != W4
        ):
            raise RuntimeError(
                "Unexpected Swin stage-4 lattice."
            )

        s4 = self._stage_to_nchw(
            x4_tokens,
            H4,
            W4,
            3,
        )

        # ---------------------------------------------------------------
        # Same GMT hierarchical accumulation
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
        # Same reciprocal GMT decoder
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

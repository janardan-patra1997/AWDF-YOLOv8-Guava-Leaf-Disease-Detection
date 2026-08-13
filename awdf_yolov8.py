"""
===============================================================
AWDF-YOLOv8
Adaptive Disease-aware Feature Fusion YOLOv8
for Guava Leaf Disease Detection
===============================================================

Main Components
---------------
1. YOLOv8-inspired Backbone
2. Disease Region Guided Attention (DRGA)
3. Adaptive Disease-aware Feature Fusion (ADFF)
4. YOLO-style Detection Head

Note:
----
A-WOA is a hyperparameter optimization procedure and is
therefore implemented separately from the forward-pass network.
It can optimize:
    - Learning rate
    - Batch size
    - Confidence threshold
    - IoU threshold

Recommended file:
    awdf_yolov8.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 1. BASIC CONVOLUTION BLOCK
# ============================================================

class ConvBlock(nn.Module):
    """
    Convolution + Batch Normalization + SiLU activation.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        stride=1,
        padding=None
    ):
        super().__init__()

        if padding is None:
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            padding,
            bias=False
        )

        self.bn = nn.BatchNorm2d(
            out_channels
        )

        self.act = nn.SiLU(
            inplace=True
        )

    def forward(self, x):

        return self.act(
            self.bn(
                self.conv(x)
            )
        )


# ============================================================
# 2. C2F-STYLE FEATURE EXTRACTION BLOCK
# ============================================================

class C2FBlock(nn.Module):
    """
    C2f-inspired feature extraction block.

    The block separates the input into feature paths,
    performs bottleneck processing, and then combines
    the learned representations.
    """

    def __init__(
        self,
        in_channels,
        out_channels
    ):
        super().__init__()

        hidden_channels = out_channels // 2

        self.branch1 = ConvBlock(
            in_channels,
            hidden_channels,
            kernel_size=1
        )

        self.branch2 = ConvBlock(
            in_channels,
            hidden_channels,
            kernel_size=1
        )

        self.bottleneck = nn.Sequential(

            ConvBlock(
                hidden_channels,
                hidden_channels,
                kernel_size=3
            ),

            ConvBlock(
                hidden_channels,
                hidden_channels,
                kernel_size=3
            )
        )

        self.fusion = ConvBlock(
            hidden_channels * 2,
            out_channels,
            kernel_size=1
        )

    def forward(self, x):

        x1 = self.branch1(x)

        x2 = self.branch2(x)

        x2 = self.bottleneck(x2)

        combined = torch.cat(
            [x1, x2],
            dim=1
        )

        return self.fusion(
            combined
        )


# ============================================================
# 3. DISEASE REGION GUIDED ATTENTION (DRGA)
# ============================================================

class DRGA(nn.Module):
    """
    Disease Region Guided Attention (DRGA).

    Purpose:
        Enhance disease-relevant regions while suppressing
        irrelevant background information.

    The module combines:
        1. Channel attention
        2. Spatial attention
        3. Residual feature refinement

    Input:
        [Batch, Channels, Height, Width]

    Output:
        Refined feature map with the same dimensions.
    """

    def __init__(
        self,
        channels,
        reduction=16
    ):
        super().__init__()

        reduced_channels = max(
            channels // reduction,
            8
        )

        # ----------------------------------------------------
        # Channel Attention
        # ----------------------------------------------------

        self.channel_reduce = nn.Conv2d(
            channels,
            reduced_channels,
            kernel_size=1,
            bias=False
        )

        self.channel_expand = nn.Conv2d(
            reduced_channels,
            channels,
            kernel_size=1,
            bias=False
        )

        # ----------------------------------------------------
        # Spatial Attention
        # ----------------------------------------------------

        self.spatial_attention = nn.Sequential(

            nn.Conv2d(
                2,
                1,
                kernel_size=7,
                padding=3,
                bias=False
            ),

            nn.Sigmoid()
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        # ====================================================
        # CHANNEL-WISE DISEASE REPRESENTATION
        # ====================================================

        channel_feature = F.adaptive_avg_pool2d(
            x,
            output_size=1
        )

        channel_feature = self.channel_reduce(
            channel_feature
        )

        channel_feature = F.relu(
            channel_feature,
            inplace=True
        )

        channel_feature = self.channel_expand(
            channel_feature
        )

        channel_weight = self.sigmoid(
            channel_feature
        )

        # ====================================================
        # SPATIAL DISEASE REGION REPRESENTATION
        # ====================================================

        avg_feature = torch.mean(
            x,
            dim=1,
            keepdim=True
        )

        max_feature, _ = torch.max(
            x,
            dim=1,
            keepdim=True
        )

        spatial_feature = torch.cat(
            [
                avg_feature,
                max_feature
            ],
            dim=1
        )

        spatial_weight = self.spatial_attention(
            spatial_feature
        )

        # ====================================================
        # DISEASE REGION GUIDED FEATURE REFINEMENT
        # ====================================================

        refined_feature = (
            x
            * channel_weight
            * spatial_weight
        )

        # Residual connection
        refined_feature = (
            refined_feature + x
        )

        return refined_feature


# ============================================================
# 4. SPPF MODULE
# ============================================================

class SPPF(nn.Module):
    """
    Spatial Pyramid Pooling Fast module.

    Provides multi-scale contextual information by
    sequential max pooling.
    """

    def __init__(
        self,
        channels
    ):
        super().__init__()

        hidden_channels = channels // 2

        self.conv1 = ConvBlock(
            channels,
            hidden_channels,
            kernel_size=1
        )

        self.pool = nn.MaxPool2d(
            kernel_size=5,
            stride=1,
            padding=2
        )

        self.conv2 = ConvBlock(
            hidden_channels * 4,
            channels,
            kernel_size=1
        )

    def forward(self, x):

        x = self.conv1(x)

        y1 = self.pool(x)

        y2 = self.pool(y1)

        y3 = self.pool(y2)

        combined = torch.cat(
            [
                x,
                y1,
                y2,
                y3
            ],
            dim=1
        )

        return self.conv2(
            combined
        )


# ============================================================
# 5. ADAPTIVE DISEASE-AWARE FEATURE FUSION (ADFF)
# ============================================================

class ADFF(nn.Module):
    """
    Adaptive Disease-aware Feature Fusion (ADFF).

    Purpose:
        Fuse multi-scale disease features adaptively.

    Processing:
        Multi-scale features
              ↓
        Channel alignment
              ↓
        Spatial alignment
              ↓
        Adaptive weight generation
              ↓
        Disease-aware weighted fusion
              ↓
        Feature refinement
    """

    def __init__(
        self,
        input_channels,
        output_channels
    ):
        super().__init__()

        self.num_scales = len(
            input_channels
        )

        # ----------------------------------------------------
        # Channel Projection
        # ----------------------------------------------------

        self.projections = nn.ModuleList()

        for channels in input_channels:

            self.projections.append(

                ConvBlock(
                    channels,
                    output_channels,
                    kernel_size=1
                )
            )

        # ----------------------------------------------------
        # Adaptive Weight Generator
        # ----------------------------------------------------

        self.weight_generator = nn.Sequential(

            nn.Conv2d(
                output_channels * self.num_scales,
                output_channels,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(
                output_channels
            ),

            nn.SiLU(
                inplace=True
            ),

            nn.Conv2d(
                output_channels,
                self.num_scales,
                kernel_size=1
            )
        )

        # ----------------------------------------------------
        # Feature Refinement
        # ----------------------------------------------------

        self.refinement = ConvBlock(
            output_channels,
            output_channels,
            kernel_size=3
        )

    def forward(
        self,
        features
    ):

        if len(features) != self.num_scales:

            raise ValueError(
                "The number of input feature maps "
                "does not match the ADFF configuration."
            )

        # Highest-resolution feature
        target_height = features[0].shape[-2]
        target_width = features[0].shape[-1]

        target_size = (
            target_height,
            target_width
        )

        projected_features = []

        # ====================================================
        # FEATURE ALIGNMENT
        # ====================================================

        for feature, projection in zip(
            features,
            self.projections
        ):

            feature = projection(
                feature
            )

            if feature.shape[-2:] != target_size:

                feature = F.interpolate(
                    feature,
                    size=target_size,
                    mode="bilinear",
                    align_corners=False
                )

            projected_features.append(
                feature
            )

        # ====================================================
        # MULTI-SCALE CONCATENATION
        # ====================================================

        combined = torch.cat(
            projected_features,
            dim=1
        )

        # ====================================================
        # ADAPTIVE DISEASE-AWARE WEIGHTS
        # ====================================================

        weights = self.weight_generator(
            combined
        )

        weights = F.softmax(
            weights,
            dim=1
        )

        # ====================================================
        # WEIGHTED FEATURE FUSION
        # ====================================================

        fused = torch.zeros_like(
            projected_features[0]
        )

        for index, feature in enumerate(
            projected_features
        ):

            weight = weights[
                :,
                index:index + 1,
                :, :
            ]

            fused = fused + (
                feature * weight
            )

        # ====================================================
        # FEATURE REFINEMENT
        # ====================================================

        fused = self.refinement(
            fused
        )

        return fused


# ============================================================
# 6. AWDF-YOLOv8 BACKBONE
# ============================================================

class AWDFBackbone(nn.Module):
    """
    YOLOv8-inspired backbone with integrated DRGA.

    Multi-level outputs:
        P2
        P3
        P4
        P5
    """

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Stage 1
        # ----------------------------------------------------

        self.stage1 = nn.Sequential(

            ConvBlock(
                3,
                64,
                kernel_size=3,
                stride=2
            ),

            ConvBlock(
                64,
                64,
                kernel_size=3
            )
        )

        # ----------------------------------------------------
        # Stage 2
        # ----------------------------------------------------

        self.stage2 = nn.Sequential(

            ConvBlock(
                64,
                128,
                kernel_size=3,
                stride=2
            ),

            C2FBlock(
                128,
                128
            )
        )

        self.drga2 = DRGA(
            128
        )

        # ----------------------------------------------------
        # Stage 3
        # ----------------------------------------------------

        self.stage3 = nn.Sequential(

            ConvBlock(
                128,
                256,
                kernel_size=3,
                stride=2
            ),

            C2FBlock(
                256,
                256
            )
        )

        self.drga3 = DRGA(
            256
        )

        # ----------------------------------------------------
        # Stage 4
        # ----------------------------------------------------

        self.stage4 = nn.Sequential(

            ConvBlock(
                256,
                512,
                kernel_size=3,
                stride=2
            ),

            C2FBlock(
                512,
                512
            )
        )

        self.drga4 = DRGA(
            512
        )

        # ----------------------------------------------------
        # Stage 5
        # ----------------------------------------------------

        self.stage5 = nn.Sequential(

            ConvBlock(
                512,
                1024,
                kernel_size=3,
                stride=2
            ),

            C2FBlock(
                1024,
                1024
            ),

            SPPF(
                1024
            )
        )

        self.drga5 = DRGA(
            1024
        )

    def forward(
        self,
        x
    ):

        # Stage 1
        x = self.stage1(x)

        # Stage 2
        p2 = self.stage2(x)

        p2 = self.drga2(
            p2
        )

        # Stage 3
        p3 = self.stage3(p2)

        p3 = self.drga3(
            p3
        )

        # Stage 4
        p4 = self.stage4(p3)

        p4 = self.drga4(
            p4
        )

        # Stage 5
        p5 = self.stage5(p4)

        p5 = self.drga5(
            p5
        )

        return (
            p2,
            p3,
            p4,
            p5
        )


# ============================================================
# 7. DETECTION HEAD
# ============================================================

class DetectionHead(nn.Module):
    """
    YOLO-style detection head.

    Output for each prediction:
        x
        y
        w
        h
        objectness
        class probabilities
    """

    def __init__(
        self,
        channels,
        num_classes
    ):
        super().__init__()

        self.num_classes = num_classes

        self.prediction = nn.Conv2d(
            channels,
            5 + num_classes,
            kernel_size=1
        )

    def forward(
        self,
        x
    ):

        prediction = self.prediction(
            x
        )

        batch_size = prediction.shape[0]

        prediction = prediction.permute(
            0,
            2,
            3,
            1
        )

        prediction = prediction.reshape(
            batch_size,
            -1,
            5 + self.num_classes
        )

        return prediction


# ============================================================
# 8. COMPLETE AWDF-YOLOv8 FRAMEWORK
# ============================================================

class AWDFYOLOv8(nn.Module):
    """
    Complete AWDF-YOLOv8 framework.

    Architecture:

             INPUT
               |
               v
        YOLOv8 Backbone
               |
               v
             DRGA
               |
               v
       Multi-scale Features
               |
               v
             ADFF
               |
               v
       Detection Head
               |
               v
        Disease Detection

    A-WOA:
        Optimizes training hyperparameters externally.
    """

    def __init__(
        self,
        num_classes=6
    ):
        super().__init__()

        self.num_classes = num_classes

        # YOLOv8 backbone
        self.backbone = AWDFBackbone()

        # Adaptive Disease-aware Feature Fusion
        self.adff = ADFF(
            input_channels=[
                128,
                256,
                512,
                1024
            ],
            output_channels=256
        )

        # Detection head
        self.detect = DetectionHead(
            channels=256,
            num_classes=num_classes
        )

    def forward(
        self,
        x
    ):

        # ====================================================
        # BACKBONE + DRGA
        # ====================================================

        p2, p3, p4, p5 = self.backbone(
            x
        )

        # ====================================================
        # ADFF
        # ====================================================

        fused_features = self.adff(
            [
                p2,
                p3,
                p4,
                p5
            ]
        )

        # ====================================================
        # DETECTION
        # ====================================================

        predictions = self.detect(
            fused_features
        )

        return predictions


# ============================================================
# 9. MODEL PARAMETER CALCULATION
# ============================================================

def count_parameters(
    model
):

    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


# ============================================================
# 10. MODEL SIZE
# ============================================================

def model_size_mb(
    model
):

    parameters = count_parameters(
        model
    )

    size_mb = (
        parameters * 4
    ) / (
        1024 ** 2
    )

    return size_mb


# ============================================================
# 11. MODEL TEST
# ============================================================

def test_model():

    print("=" * 70)
    print(
        "AWDF-YOLOv8 Framework"
    )
    print(
        "Adaptive Disease-aware Feature Fusion YOLOv8"
    )
    print("=" * 70)

    # Six guava disease classes
    num_classes = 6

    model = AWDFYOLOv8(
        num_classes=num_classes
    )

    model.eval()

    # --------------------------------------------------------
    # Parameter information
    # --------------------------------------------------------

    parameters = count_parameters(
        model
    )

    size_mb = model_size_mb(
        model
    )

    print(
        "\nTrainable Parameters:",
        f"{parameters:,}"
    )

    print(
        "Approximate Model Size:",
        f"{size_mb:.2f} MB"
    )

    # --------------------------------------------------------
    # Dummy input
    # --------------------------------------------------------

    dummy_input = torch.randn(
        1,
        3,
        640,
        640
    )

    print(
        "\nInput Shape:",
        tuple(
            dummy_input.shape
        )
    )

    # --------------------------------------------------------
    # Forward pass
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            dummy_input
        )

    print(
        "Output Shape:",
        tuple(
            output.shape
        )
    )

    # --------------------------------------------------------
    # Expected output information
    # --------------------------------------------------------

    print(
        "\nNumber of Classes:",
        num_classes
    )

    print(
        "Input Resolution:",
        "640 × 640"
    )

    print(
        "Attention Module:",
        "DRGA"
    )

    print(
        "Feature Fusion:",
        "ADFF"
    )

    print(
        "Hyperparameter Optimization:",
        "A-WOA (external)"
    )

    print(
        "\nModel forward pass completed successfully."
    )

    print("=" * 70)


# ============================================================
# 12. MAIN
# ============================================================

if __name__ == "__main__":

    test_model()

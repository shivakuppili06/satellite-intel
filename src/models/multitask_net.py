"""
Shared-encoder multi-task network: one backbone feeding three task heads
(classification, segmentation, cloud/restoration), matching the project's
"single encoder pretrained once, reused across all three heads" design.

Each head can be trained/used independently (e.g. for the fallback plan
of classification + cloud segmentation only) by simply not calling the
unused head's forward path.
"""
from typing import Optional

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SimpleUNetDecoder(nn.Module):
    """Lightweight decoder that upsamples encoder features to full resolution
    for pixelwise prediction (used by both segmentation and cloud heads)."""

    def __init__(self, in_channels: int, num_classes: int, up_stages: int = 5):
        super().__init__()
        chans = [in_channels // (2**i) for i in range(up_stages + 1)]
        chans = [max(c, 16) for c in chans]
        self.stages = nn.ModuleList(
            [ConvBlock(chans[i], chans[i + 1]) for i in range(up_stages)]
        )
        self.final = nn.Conv2d(chans[-1], num_classes, kernel_size=1)

    def forward(self, x, out_size):
        for stage in self.stages:
            x = stage(x)
            x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.final(x)


class MultiTaskSatelliteNet(nn.Module):
    def __init__(
        self,
        encoder_name: str = "resnet50",
        pretrained: bool = True,
        in_channels: int = 4,
        num_classification_classes: int = 19,
        num_segmentation_classes: int = 10,
        num_cloud_classes: int = 4,
        enable_classification: bool = True,
        enable_segmentation: bool = True,
        enable_cloud: bool = True,
    ):
        super().__init__()
        self.enable_classification = enable_classification
        self.enable_segmentation = enable_segmentation
        self.enable_cloud = enable_cloud

        # shared backbone, feature extraction only (no classifier head)
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=pretrained,
            in_chans=in_channels,
            num_classes=0,
            global_pool="",
        )
        feat_dim = self.encoder.num_features

        if enable_classification:
            self.classification_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(feat_dim, 512),
                nn.ReLU(inplace=True),
                nn.Dropout(0.3),
                nn.Linear(512, num_classification_classes),
            )

        if enable_segmentation:
            self.segmentation_head = SimpleUNetDecoder(feat_dim, num_segmentation_classes)

        if enable_cloud:
            self.cloud_head = SimpleUNetDecoder(feat_dim, num_cloud_classes)

    def forward(
        self,
        x: torch.Tensor,
        task: str = "classification",
    ) -> torch.Tensor:
        out_size = x.shape[-2:]
        feats = self.encoder.forward_features(x)

        if task == "classification":
            if not self.enable_classification:
                raise ValueError("Classification head is disabled")
            return self.classification_head(feats)
        elif task == "segmentation":
            if not self.enable_segmentation:
                raise ValueError("Segmentation head is disabled")
            return self.segmentation_head(feats, out_size)
        elif task == "cloud":
            if not self.enable_cloud:
                raise ValueError("Cloud head is disabled")
            return self.cloud_head(feats, out_size)
        else:
            raise ValueError(f"Unknown task: {task}")

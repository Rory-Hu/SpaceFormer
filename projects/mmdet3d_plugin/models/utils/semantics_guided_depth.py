"""Named exports for SpaceFormer's semantics-guided depth estimator."""

from .depthnet import (CameraAwareDepthNet, MultiTaskDistillationModule,
                       SABlock, TaskHead)

SemanticsGuidedDepthEstimator = CameraAwareDepthNet
SemanticToDepthAttention = MultiTaskDistillationModule

__all__ = [
    'CameraAwareDepthNet', 'MultiTaskDistillationModule', 'SABlock',
    'SemanticToDepthAttention', 'SemanticsGuidedDepthEstimator', 'TaskHead'
]

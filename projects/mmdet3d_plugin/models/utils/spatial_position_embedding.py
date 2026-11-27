"""Spatial position embedding used by SpaceFormer.

The executable implementation is integrated into ``OpenHead.position_embeding``
for compatibility with historical checkpoints. This module documents and
exposes the polar-coordinate feature construction as a reusable function.
"""

import torch

from .positional_encoding import pos2posemb1d


def build_polar_embedding(coords3d, depth_prob, num_pos_feats=64, scale=10.0):
    """Build depth-weighted radial, vertical, and angular embeddings."""
    x = coords3d[..., 0] - 0.5
    y = coords3d[..., 1] - 0.5
    z = coords3d[..., 2]
    radius = torch.sqrt(x.square() + y.square())
    cos_theta = x[..., -1] / (radius[..., -1] + 1e-5)
    sin_theta = y[..., -1] / (radius[..., -1] + 1e-5)

    radial = pos2posemb1d(
        radius[..., None] * scale, num_pos_feats=num_pos_feats)
    vertical = pos2posemb1d(
        z[..., None] * scale, num_pos_feats=num_pos_feats)
    angular_cos = pos2posemb1d(
        cos_theta[..., None] * scale, num_pos_feats=num_pos_feats)
    angular_sin = pos2posemb1d(
        sin_theta[..., None] * scale, num_pos_feats=num_pos_feats)

    radial = (radial * depth_prob[..., None]).sum(dim=-2)
    vertical = (vertical * depth_prob[..., None]).sum(dim=-2)
    return torch.cat((radial, angular_cos, angular_sin, vertical), dim=-1)

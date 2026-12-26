"""Integration adapters. Named by the shape of the input, not the upstream tool."""

from xains.integrations.feature_importance import from_feature_importance
from xains.integrations.saliency_map import from_saliency_map

__all__ = ["from_feature_importance", "from_saliency_map"]

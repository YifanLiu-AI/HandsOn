"""Bridge the NNX state filter used by GI to HandsOn's pinned Flax API."""
from flax import nnx


LEGACY_NNX = not hasattr(nnx, "filter_state")


def support_gi():
    if LEGACY_NNX:
        nnx.filter_state = nnx.State.filter

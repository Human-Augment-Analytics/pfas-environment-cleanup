"""Shared exterior placement without QE, Open Babel or pymatgen imports."""

import numpy as np
from numpy.typing import NDArray

MOLECULAR_STARTING_GAP = 2.5


def place_molecular_pair(
    host: NDArray[np.float64],
    guest: NDArray[np.float64],
    gap: float = MOLECULAR_STARTING_GAP,
) -> NDArray[np.float64]:
    """Return host then guest in the original QE starting-pose convention."""
    guest_center = guest.mean(axis=0)
    host_center = host.mean(axis=0)
    z_shift = host[:, 2].max() - guest[:, 2].min() + gap

    shifted_guest = guest - guest_center
    shifted_guest[:, :2] += host_center[:2]
    shifted_guest[:, 2] += guest_center[2] + z_shift
    return np.vstack([host, shifted_guest])

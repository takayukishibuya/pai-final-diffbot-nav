"""The interface every controller implements."""
from __future__ import annotations

from typing import Protocol

import numpy as np


class Controller(Protocol):
    """Maps an observation to a normalised (v, w) action.

    ``name`` is used as the label in tables and figures. ``reset`` is called at the
    start of every episode. ``env`` is passed for controllers that need privileged
    access to the simulation; the two bundled controllers ignore it.
    """

    name: str

    def reset(self) -> None: ...

    def __call__(self, obs: np.ndarray, env=None) -> np.ndarray: ...

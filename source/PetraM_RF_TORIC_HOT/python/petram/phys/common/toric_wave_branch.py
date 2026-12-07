"""Branch conventions for complex TORIC wave numbers.

The Petra-M phasor convention in this port is ``exp(i k x - i omega t)``.
For a wave travelling into ``+x`` the physically outgoing square-root branch
therefore has ``Im(k) >= 0`` (decay for an evanescent wave) and, when the root
is real, ``Re(k) >= 0``.  The opposite-going solution is the negative of that
root.  Keeping this convention in one small module prevents independent
``sqrt`` calls from silently choosing different incident/reflected waves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WaveNumberPair:
    """The two roots of ``k**2 = k2`` with their branch metadata."""

    k_forward: complex
    k_backward: complex
    k_squared: complex
    convention: str


def outgoing_sqrt(value: complex, *, imag_tol: float = 1.0e-13) -> complex:
    """Return the outgoing/decaying square root of a complex number.

    The principal square root is changed by a minus sign only when it would
    have negative imaginary part, or when it is real and negative.  The
    second rule fixes the sign of propagating roots; the first rule fixes the
    decay direction for ``exp(i k x)``.  ``imag_tol`` is relative to the root
    magnitude so tiny round-off imaginary parts do not flip a real root.
    """

    root = complex(np.sqrt(complex(value)))
    tol = float(imag_tol) * max(1.0, abs(root))
    if root.imag < -tol or (abs(root.imag) <= tol and root.real < 0.0):
        root = -root
    if abs(root.imag) <= tol:
        root = complex(root.real, 0.0)
    return root


def paired_wave_numbers(k_squared: complex, *, convention: str = "exp(+ikx)") -> WaveNumberPair:
    """Return the forward and reflected roots for a fixed ``k**2``.

    ``k_forward`` is the outgoing/decaying root in the positive coordinate
    direction.  ``k_backward=-k_forward`` is the corresponding reflected
    root.  For a slab whose positive physical direction is reversed, the
    caller should swap the labels rather than call a second unrestricted
    square root.
    """

    if convention != "exp(+ikx)":
        raise ValueError("only the exp(+ikx - i omega t) convention is supported")
    forward = outgoing_sqrt(k_squared)
    return WaveNumberPair(
        k_forward=forward,
        k_backward=-forward,
        k_squared=complex(k_squared),
        convention=convention,
    )


def normalized_root_pair(n_squared: complex, omega: float, c: float) -> WaveNumberPair:
    """Return the two physical ``k`` roots from a normalized ``N**2`` root."""

    if omega <= 0.0 or c <= 0.0:
        raise ValueError("omega and c must be positive")
    k2 = (omega / c) ** 2 * complex(n_squared)
    return paired_wave_numbers(k2)


__all__ = ["WaveNumberPair", "outgoing_sqrt", "paired_wave_numbers", "normalized_root_pair"]

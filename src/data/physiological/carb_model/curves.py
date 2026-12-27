# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Carbohydrate-on-board curves of Loop and GlucoDyn: linear, piecewise linear, parabolic.

Unlike the Hovorka model these are not compartment models. Each one is a
formula for the fraction of a meal absorbed after a fraction ``p`` of the meal's
absorption time. The functions here return the fraction still on board and take
``t`` strictly inside the absorption time (``0 < t < absorption_min``);
``kinetics.curve_kernel`` supplies the 1 before it and the 0 after it.

Every formula and number below was copied from the source named next to it,
read on 2026-12-27 at the linked commit:

* LoopAlgorithm (Loop), ``CarbMath.swift``: ``LinearAbsorption``,
  ``PiecewiseLinearAbsorption`` and ``CarbEntry.carbsOnBoard``:
  https://github.com/LoopKit/LoopAlgorithm/blob/14bb5e1c93ee0c749a0688bf7e5e49b9a63e07be/Sources/LoopAlgorithm/Carbs/CarbMath.swift
* GlucoDyn, ``gd5.html``, ``cob``:
  https://github.com/kenstack/GlucoDyn/blob/02840cffd4a8375c75ed113b348ed809d97a6a82/gd5.html
* LoopKit 3.0, ``CarbMath.swift``, ``ParabolicAbsorption``, the same curve as
  GlucoDyn's, which it credits. Loop no longer offers it:
  https://github.com/LoopKit/LoopKit/blob/62fa53e14eec7eaf9e28da07db19a54f36cc64e8/LoopKit/CarbKit/CarbMath.swift

Neither source fixes the absorption time: it belongs to the meal. Loop uses 3
hours when an entry has none (``CarbMath.defaultAbsorptionTime``) and delays the
effect by 10 minutes (``CarbMath.defaultEffectDelay``). GlucoDyn uses 90, 180
and 240 minutes for high-, medium- and low-GI carbohydrate.

Loop also adjusts absorption to the glucose it observes (its dynamic carbs on
board). That depends on the glucose trace, not only on the meal, so it is not a
unit-meal curve and is not reproduced here. OpenAPS works that way only: it
infers absorption from glucose deviations and has no fixed curve to copy:
https://github.com/openaps/oref0/blob/88cf032aa74ff25f69464a7d9cd601ee3940c0b3/lib/determine-basal/cob.js
"""

import numpy as np

#: LoopAlgorithm ``PiecewiseLinearAbsorption``: the absorption rate rises in a
#: line until this fraction of the absorption time ...
PIECEWISE_LINEAR_END_OF_RISE = 0.15
#: ... stays constant until this fraction, then falls in a line to zero.
PIECEWISE_LINEAR_START_OF_FALL = 0.5


def linear_cob(t: np.ndarray, absorption_min: float) -> np.ndarray:
    """Fraction on board when carbohydrate is absorbed at a constant rate.

    LoopAlgorithm ``LinearAbsorption.percentAbsorptionAtPercentTime``: the
    fraction absorbed after a fraction ``p`` of the absorption time is ``p``.
    """
    return 1.0 - np.asarray(t, dtype=float) / float(absorption_min)


def piecewise_linear_cob(t: np.ndarray, absorption_min: float) -> np.ndarray:
    """Fraction on board for Loop's piecewise linear absorption.

    LoopAlgorithm ``PiecewiseLinearAbsorption.percentAbsorptionAtPercentTime``,
    with ``r = percentEndOfRise = 0.15``, ``f = percentStartOfFall = 0.5`` and
    ``scale = 2 / (1 + f - r)``. The fraction absorbed after a fraction ``p`` of
    the absorption time is::

        p < r:   0.5 * scale * p**2 / r
        p < f:   scale * (p - 0.5 * r)
        p < 1:   scale * (f - 0.5 * r + (p - f) * (1 - 0.5 * (p - f) / (1 - f)))
    """
    rise, fall = PIECEWISE_LINEAR_END_OF_RISE, PIECEWISE_LINEAR_START_OF_FALL
    scale = 2.0 / (1.0 + fall - rise)
    p = np.asarray(t, dtype=float) / float(absorption_min)
    absorbed = np.where(
        p < rise,
        0.5 * scale * p**2 / rise,
        np.where(
            p < fall,
            scale * (p - 0.5 * rise),
            scale
            * (
                fall - 0.5 * rise + (p - fall) * (1.0 - 0.5 * (p - fall) / (1.0 - fall))
            ),
        ),
    )
    return 1.0 - absorbed


def parabolic_cob(t: np.ndarray, absorption_min: float) -> np.ndarray:
    """Fraction on board for the parabolic absorption of GlucoDyn and LoopKit 3.0.

    GlucoDyn ``cob(g, ct)``, described there as "scheiner gi curves fig 7-8
    from Think Like a Pancreas, fit with a triangle shaped absorbtion rate
    curve". With ``T`` the absorption time, the fraction absorbed after ``g``
    minutes is::

        g <= T / 2:  2 / T**2 * g**2
        g <  T:      -1 + 4 / T * (g - g**2 / (2 * T))

    The absorption rate rises in a line to its peak at ``T / 2`` and falls in a
    line to zero at ``T``.
    """
    g = np.asarray(t, dtype=float)
    total = float(absorption_min)
    absorbed = np.where(
        g <= total / 2.0,
        2.0 / total**2 * g**2,
        -1.0 + 4.0 / total * (g - g**2 / (2.0 * total)),
    )
    return 1.0 - absorbed

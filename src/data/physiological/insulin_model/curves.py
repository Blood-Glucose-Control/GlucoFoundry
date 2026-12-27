# Copyright (c) 2025 Blood-Glucose-Control
# SPDX-License-Identifier: Apache-2.0

"""Insulin-on-board curves used by AID systems: exponential, bilinear and Walsh.

Unlike the Hovorka model these are not compartment models. Each one is a
formula for the fraction of a dose still on board ``t`` minutes after the dose
starts to act. The functions here take ``t`` strictly inside the action window
(``0 < t < dia_min``); ``kinetics.curve_kernel`` supplies the 1 before it, the
0 after it, and the clip to [0, 1].

Every formula and number below was copied from the source named next to it,
read on 2026-12-27 at the linked commit:

* oref0 (OpenAPS), ``lib/iob/calculate.js`` and ``lib/iob/total.js``:
  https://github.com/openaps/oref0/blob/88cf032aa74ff25f69464a7d9cd601ee3940c0b3/lib/iob/calculate.js
  https://github.com/openaps/oref0/blob/88cf032aa74ff25f69464a7d9cd601ee3940c0b3/lib/iob/total.js
* OpenAPS documentation, "Understanding Insulin on Board (IOB) Calculations":
  https://github.com/openaps/docs/blob/30b2443bf932a475b21647ab7b8d3f5f37139fa7/docs/docs/While%20You%20Wait%20For%20Gear/understanding-insulin-on-board-calculations.md
* LoopKit (Loop), ``ExponentialInsulinModel.swift``,
  ``ExponentialInsulinModelPreset.swift`` and ``WalshInsulinModel.swift``:
  https://github.com/LoopKit/LoopKit/tree/117238668f909a8fc430b61524c1444fb943abdd/LoopKit/InsulinKit
* The exponential curve as its author, Dragan Maksimovic (dm61), posted it:
  https://github.com/LoopKit/Loop/issues/388#issuecomment-317938473
* GlucoDyn, ``gd5.html``, where the Walsh polynomial fits first appeared:
  https://github.com/kenstack/GlucoDyn/blob/02840cffd4a8375c75ed113b348ed809d97a6a82/gd5.html
"""

from typing import NamedTuple

import numpy as np

# --- Exponential ---------------------------------------------------------------


def exponential_iob(t: np.ndarray, peak_min: float, dia_min: float) -> np.ndarray:
    """Fraction on board for the exponential curve of Loop and OpenAPS.

    The formula is dm61's, as posted in LoopKit/Loop issue 388 and as coded in
    oref0 ``iobCalcExponential`` and LoopKit
    ``ExponentialInsulinModel.percentEffectRemaining``. With ``tp = peak_min``
    and ``td = dia_min``::

        tau = tp * (1 - tp / td) / (1 - 2 * tp / td)
        a   = 2 * tau / td
        S   = 1 / (1 - a + (1 + a) * exp(-td / tau))
        IOB(t) = 1 - S * (1 - a) * ((t**2 / (tau * td * (1 - a)) - t / tau - 1) * exp(-t / tau) + 1)

    Insulin activity peaks at ``tp`` and both activity and IOB are 0 at ``td``.
    The formula needs ``td > 2 * tp``.
    """
    tp, td = float(peak_min), float(dia_min)
    tau = tp * (1 - tp / td) / (1 - 2 * tp / td)
    a = 2 * tau / td
    s = 1 / (1 - a + (1 + a) * np.exp(-td / tau))
    return 1 - s * (1 - a) * (
        (t**2 / (tau * td * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1
    )


class ExponentialPreset(NamedTuple):
    """Parameters of one named exponential curve, in minutes."""

    peak_min: float
    dia_min: float
    delay_min: float


#: Named exponential curves. OpenAPS applies the curve from the dose time.
#: Loop holds IOB at the full dose for ``delay`` minutes and applies the curve
#: after that, so its peak falls ``delay_min + peak_min`` after the dose.
EXPONENTIAL_PRESETS: dict[str, ExponentialPreset] = {
    # oref0 lib/iob/total.js, curveDefaults: 'rapid-acting' {peak: 75, tdMin: 300}
    # and 'ultra-rapid' {peak: 55, tdMin: 300}. tdMin is the shortest DIA oref0
    # accepts for these curves ("Force minimum of 5 hour DIA"). The OpenAPS
    # documentation gives the same pairs: rapid-acting (Novolog, Novorapid,
    # Humalog, Apidra) 75 and 300 minutes; ultra-rapid (Fiasp) 55 and 300.
    "openaps_rapid_acting": ExponentialPreset(75, 300, 0),
    "openaps_ultra_rapid": ExponentialPreset(55, 300, 0),
    # LoopKit ExponentialInsulinModelPreset.swift: actionDuration, peakActivity
    # and delay of rapidActingAdult, rapidActingChild, fiasp, lyumjev, afrezza.
    "loop_rapid_acting_adult": ExponentialPreset(75, 360, 10),
    "loop_rapid_acting_child": ExponentialPreset(65, 360, 10),
    "loop_fiasp": ExponentialPreset(55, 360, 10),
    "loop_lyumjev": ExponentialPreset(55, 360, 10),
    "loop_afrezza": ExponentialPreset(29, 300, 10),
}

# --- Bilinear --------------------------------------------------------------------

#: oref0 ``iobCalcBilinear``: ``default_dia = 3.0`` hours, ``peak = 75`` and
#: ``end = 180`` minutes. The curve is defined at this DIA; for another DIA the
#: time since the dose is scaled by ``BILINEAR_DIA_MIN / dia_min``.
BILINEAR_DIA_MIN = 180.0
BILINEAR_PEAK_MIN = 75.0
#: oref0 ``lib/iob/total.js`` raises a shorter DIA to 3 hours ("force minimum
#: DIA of 3h"). Here a shorter DIA is rejected.
BILINEAR_MIN_DIA_MIN = 180.0


def bilinear_iob(t: np.ndarray, dia_min: float) -> np.ndarray:
    """Fraction on board for the OpenAPS bilinear curve (oref0 ``iobCalcBilinear``).

    Insulin activity rises in a straight line to its peak and falls in a
    straight line to the end, 75 and 180 minutes at a 3-hour DIA. oref0 does not
    integrate that triangle for IOB. It uses two quadratics in 5-minute steps of
    the scaled time ``s = t * 180 / dia_min``, copied here as they are::

        s < 75:   x1 = s / 5 + 1;    IOB = -0.001852 * x1**2 + 0.001852 * x1 + 1.000000
        s < 180:  x2 = (s - 75) / 5; IOB =  0.001323 * x2**2 - 0.054233 * x2 + 0.555560

    They differ from the triangle's exact integral by up to 0.028 of the dose
    (at the peak), and they are what an OpenAPS rig reports as IOB. The second
    quadratic dips to -0.0002 just before the end; ``curve_kernel`` clips it.
    """
    s = np.asarray(t, dtype=float) * (BILINEAR_DIA_MIN / float(dia_min))
    x1 = s / 5 + 1
    x2 = (s - BILINEAR_PEAK_MIN) / 5
    before_peak = -0.001852 * x1 * x1 + 0.001852 * x1 + 1.000000
    after_peak = 0.001323 * x2 * x2 - 0.054233 * x2 + 0.555560
    return np.where(s < BILINEAR_PEAK_MIN, before_peak, after_peak)


# --- Walsh -----------------------------------------------------------------------

#: Fourth-order polynomial fits of John Walsh's IOB curves, one per DIA in
#: minutes: coefficients of ``t**4, t**3, t**2, t, 1`` with ``t`` in minutes,
#: giving the fraction on board. From LoopKit ``WalshInsulinModel.swift``, which
#: says they "are 4th-order polynomial fits of John Walsh's IOB curve plots, and
#: they first appeared in GlucoDyn". GlucoDyn ``gd5.html`` (``iob``, "walsh iob
#: curves") has the same numbers as percentages.
WALSH_POLYNOMIALS: dict[int, tuple[float, float, float, float, float]] = {
    180: (-3.2030e-9, 1.354e-6, -1.759e-4, 9.255e-4, 0.99951),
    240: (-3.310e-10, 2.530e-7, -5.510e-5, -9.086e-4, 0.99950),
    300: (-2.950e-10, 2.320e-7, -5.550e-5, 4.490e-4, 0.99300),
    360: (-1.493e-10, 1.413e-7, -4.095e-5, 6.365e-4, 0.99700),
}


def walsh_iob(t: np.ndarray, dia_min: float) -> np.ndarray:
    """Fraction on board for the Walsh curve with a DIA of 180, 240, 300 or 360 minutes.

    The fits are not exact at the ends: they start between 0.993 and 0.9995
    rather than 1, rise by up to 0.0025 in the first 10 minutes, and are still
    0.001 to 0.007 when they are cut to 0 at the DIA. LoopKit and GlucoDyn use
    them as they are, and so does this function.

    Raises:
        ValueError: If there is no fit for ``dia_min``.
    """
    coefficients = WALSH_POLYNOMIALS.get(int(dia_min)) if dia_min % 1 == 0 else None
    if coefficients is None:
        raise ValueError(
            f"The Walsh curve is fitted for a DIA of {sorted(WALSH_POLYNOMIALS)} "
            f"minutes, got {dia_min}"
        )
    return np.polyval(coefficients, np.asarray(t, dtype=float))

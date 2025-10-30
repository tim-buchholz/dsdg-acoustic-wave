import numpy as np
import ufl 

###
#  C^2 window
###
r"""_summary_ (TeX)

    \[
    \sigma(t) \;=\;
    \begin{cases}
    0, & t \le 0, \\[6pt]
    6t^{5} - 15t^{4} + 10t^{3}, & 0 < t < 1, \\[6pt]
    1, & t \ge 1 ,
    \end{cases}
    \]

    \[
    f(y) \;=\; 
    \sigma\!\left(\tfrac{y-(y_{1}-s)}{s}\right)\,
    \sigma\!\left(\tfrac{(y_{2}+s)-y}{s}\right).
    \]
"""

def smoothstep(t):
    """C² smoothstep implemented with ufl"""
    return ufl.conditional(
        ufl.lt(t, 0), 0, ufl.conditional(ufl.gt(t, 1), 1, 6 * t**5 - 15 * t**4 + 10 * t**3)
    )

def cutoff_C2(y, y1, y2, s):
    """C² cutoff: 0 outside [y1-s,y2+s], 1 inside [y1,y2], smooth transition in between."""
    ramp_up = smoothstep((y - (y1 - s)) / s)
    ramp_down = smoothstep(((y2 + s) - y) / s)
    return ramp_up * ramp_down


def smoothstep_np(t):
    """C² smoothstep implemented with numpy (vectorized)."""
    t = np.asarray(t)
    return np.where(
        t <= 0, 0.0,
        np.where(t >= 1, 1.0,
                6*t**5 - 15*t**4 + 10*t**3)
    )

def cutoff_C2_np(y, y1, y2, s):
    """C² cutoff: 0 outside [y1-s,y2+s], 1 inside [y1,y2], smooth transition in between."""
    y = np.asarray(y)
    ramp_up   = smoothstep_np((y - (y1 - s)) / s)
    ramp_down = smoothstep_np(((y2 + s) - y) / s)
    return ramp_up * ramp_down

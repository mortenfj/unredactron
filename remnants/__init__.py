"""Letter remnants at redaction-bar edges (roadmap 0.3).

Finds ink outside a bar that touches the bar edge and is not explained by the bar's own
anti-aliasing, by other bars, or by neighbouring visible words. Geometry only: this
package never reads or reconstructs covered characters, and per-bar remnant shapes are
stored only for bars cleared by the purpose gate (Phase 2.5).
"""

DETECTOR_VERSION = 1

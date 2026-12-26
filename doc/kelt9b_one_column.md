# Is a separate terminator needed for KELT-9 b emission?

The [locked protocol](kelt9b_one_column_protocol.md) at f004794 defines the
models, five nights, tests and decisions. This comparison concerns emission.
Both models include the same angles and off-disk paths. A second gas state
can change the radii, optical depths, emission and projected velocities at
the limb. A long emitting chord by itself requires no second state.

## 1. Transfer control

At archived draw 00 and phase 0.375, tie the entire gas to the day (T) or
retain the original M2. Keep illuminated and dark lower boundaries distinct.
With T, deleting only the internal interface reproduces both spectra exactly.
The largest relative errors were 1.59e-14 for disk plus annulus, 3.59e-8
for spin or phase reflection (0.375 and 0.625) and 2.36e-13 for the three
archived M2 Hα landmarks. Refining disk quadrature from (28,2,80) to
(42,3,120) moved any peak or center by at most 0.250 and 0.068 ppm for T
(Hα and Hβ), 0.638 and 0.167 ppm for M2. These pass the transfer checks.
T still inherits M2 illumination feedback, so the next test solves the
shared equilibrium before any predictive comparison.

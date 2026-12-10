# Reversible Chaos Reservoir Computer (RCRC)

A reservoir computer whose total dynamics is **exactly reversible**, built to
make the price of forgetting explicit and countable.


## The tension

Reservoir computing needs fading memory: old inputs must stop influencing the
state, or the readout cannot tell recent history from ancient history. Fading
memory is dissipation. Exact reversibility forbids destroying information.

So the information has to go somewhere. In RCRC it is exported to an
**entropy tape** that is part of the total state:

```
total state = (a, b, tape)
a' = C(a) + F(b, u)
b' = C(b) + G(a', u)
```

- `a`, `b`: two coupled blocks of nodes on an integer lattice (fixed point).
- `F`, `G`: bounded nonlinear couplings, `tanh` of an orthogonal mixing matrix
  plus the input, quantized to integer increments. They are shear-like: given
  the other block and the input they can be recomputed exactly, so they cost
  no information.
- `C`: per-node contraction, `C(x) = x - trunc(x / 2^k)`, leak
  `alpha = 1 - 2^-k`, with heterogeneous `k in {1, 2, 3}` for heterogeneous
  timescales. `C` is many-to-one, but each output has at most two preimages,
  and most have exactly one: the ambiguous outputs are exactly the nonzero
  multiples of `2^k - 1`, which both sides can recompute, so a flag bit is
  recorded **only where the preimage is actually ambiguous** (probability
  `2^(1-k)` per node). Those bits are appended to the tape as one packed
  bitstream, with no per-step lengths, masks, or padding.
- Sparse contraction: by default nodes alternate between updating
  (contracting and receiving their coupling increment) every step and every
  second step, staggered by node index, and are frozen otherwise
  (`contract_periods=(1, 2)`). Frozen nodes export no ambiguity bits, and
  the deterministic schedule is known to both directions, so it costs no
  tape.

Given the input sequence, run the system backwards and the initial `(a, b)`
is recovered **bit for bit**, consuming the tape. The visible reservoir
forgets; the tape remembers. Tape growth is the price of forgetting: a
concrete version of entropy production, in bits per step.

## Measured results

`python3 examples/benchmark.py` (held-out readout; reservoir itself untrained):

```
== exact reversibility ==
forward 5000 steps, entropy tape = 281859 bits (56.4 bits/step logical, 7.0 bytes/step stored; unconditional recording would be 128 bits/step)
reverse 5000 steps, state recovered bit-for-bit: True, tape remaining: 0 bits

== regimes (held-out) ==
regime                 memory cap.  NARMA10 NRMSE  perturb. x500
ordered  g=0.5 r=1.2          2.60          0.668          0.001
edge     g=0.8 r=1.5          3.75          0.602          0.004
chaotic  g=1.5 r=2.0          0.35          1.502          1.995
deep     g=2.5 r=2.5          0.00          1.130          3.840
ESN baseline                  3.46          0.579              -

== sparse contraction: tape rate vs performance ==
periods                tape bits/step  memory cap.   NARMA10
(1,)                             75.4         3.41     0.588
(1, 2) (default)                 56.4         3.75     0.602
(2,)                             37.7         3.25     0.645
(4,)                             18.9         2.53     0.725

== event-driven contraction (drive threshold) ==
config                 tape bits/step  memory cap.   NARMA10
event theta=0.3                  55.3         1.89     0.725
event+hb4 theta=0.5              51.4         1.59     0.676
schedule (1,2) default           56.4         3.75     0.602
```

Notes, honestly:

- The dense (period 1) configuration is comparable to a plain echo-state
  network with the same feature count on both tasks. It is not better; the
  point is that exact reversibility did not have to cost performance, it
  cost tape. The mixed-period (1, 2) default improves memory capacity over
  dense (3.75 vs 3.41) at 56.4 bits/step, trading a little NARMA-10
  performance (0.602 vs 0.588).
- Memory is best near the edge of chaos and collapses in the chaotic regime,
  where a perturbation grows to O(1) and the state scrambles faster than a
  linear readout can follow. Chaos is a knob (`gain`, `rho`), not a free win.
- Tape compression, measured: recording flags unconditionally cost
  128 bits/step. Recording only ambiguous preimages costs **75.4 bits/step**
  (stored 9.4 bytes/step as one bitstream), a 41% reduction with identical
  dynamics and performance. Further coding does not help: conditional on
  k, sign, magnitude, node, block, or input sign, the ambiguous flag is a
  fair coin (held-out cross-entropy 1.000 bits/event in every context
  tested), so arithmetic coding has nothing to exploit. The remaining bits
  *are* the entropy. The remaining lever is architectural, and sparse
  contraction pulls it: mixed periods (1, 2) cut the tape to
  **56.4 bits/step** while improving memory capacity (3.75 vs 3.41 dense),
  period 2 halves it to 37.7 bits/step (memory capacity 3.25), and period 4
  reaches 18.9 bits/step at memory capacity 2.53. Larger leak exponents are a worse trade at the same tape
  rate (leaks (2, 3, 4) dense: 37.6 bits/step, memory capacity 2.25), so
  sparsity in time beats sparsity in leak strength.
- Event-driven contraction does not help. Updating a node only when its
  coupling drive magnitude exceeds a threshold (`event_threshold`, decision
  recomputable in reverse from the partner block and input, so still no
  tape cost for the decision) is worse than the plain schedule at every
  tape rate tested, and pure event mode can deadlock: from the zero state
  with threshold above the input scale, no node ever activates. Partner-
  magnitude, novelty, input-magnitude, and accumulator (integrate-and-fire)
  criteria were also tried in float prototypes and all lost to the
  schedule. Regular staggered updates apparently act as multi-rate
  sampling; event selection biases updates toward saturated drives and
  synchronizes staleness. The schedule stays the default.
- Reversal recomputes `F`/`G` in floating point and relies on the coarse
  quantization of their increments (steps of 16 lattice units) so last-ulp
  `tanh` differences cannot flip a recorded increment. Exactness is verified
  in-process over thousands of steps; cross-platform bit-exactness of `tanh`
  is not claimed.

## Usage

```python
import numpy as np
from rcrc import ReversibleChaosReservoir, RidgeReadout

u = np.random.default_rng(0).uniform(-1, 1, 5000)
m = ReversibleChaosReservoir()
X = m.run(u)                 # features, shape (5000, 128)
print(m.tape_bits)           # bits exported to the entropy tape
m.reverse_run(u)             # back to the initial state, bit for bit

readout = RidgeReadout(alpha=10.0).fit(X[1000:3500], u[999:3499])
pred = readout.predict(X[3500:])   # predict u[t-1] from state at t
```

## Tests

```
python3 -m unittest discover -s tests -v
```

9 tests: contraction inverse exactness, ambiguity-mask correctness,
sparse/event-driven contraction reversal and tape reduction,
bit-for-bit reversal (including
nonzero initial state and multi-dimensional input), determinism, memory
capacity above chance, and perturbation amplification in the chaotic regime.

## Layout

- `rcrc/reservoir.py` — the reservoir, contraction/flag/inverse, ridge readout
- `examples/benchmark.py` — reversibility, memory capacity, NARMA-10, ESN
  baseline, chaos-regime sweep
- `tests/test_rcrc.py` — tests

## License

GPL-3.0. See [LICENSE](LICENSE).

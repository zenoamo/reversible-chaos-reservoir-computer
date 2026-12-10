"""Reversible Chaos Reservoir Computer (RCRC).

Design
------
A reservoir computer normally needs *fading memory*: the influence of old
inputs must decay so that the state is (mostly) a function of recent inputs.
That decay is dissipation.  Exact reversibility forbids destroying the
information that fading memory appears to destroy.

RCRC resolves the tension the way reversible computing always does: the
information is not destroyed, it is *exported*.  The visible reservoir is a
pair of coupled blocks (a, b) on an integer lattice,

    a' = C(a) + F(b, u)
    b' = C(b) + G(a', u)

where C is a contraction (per-node leak alpha = 1 - 2**-k), and F, G are
bounded nonlinear couplings (tanh of an orthogonal mixing matrix plus the
input).  F and G are shear-like: given the other block and the input they can
be recomputed exactly, so they cost no information.  The contraction C is
many-to-one, but only barely: each output has at most two preimages, and
most outputs have exactly one.  A flag bit is recorded only where the
preimage is actually ambiguous (probability 2**(1-k) per node), and those
bits are appended to an *entropy tape* that is part of the total state.
Recording flags unconditionally would cost 2*n bits/step; recording only
ambiguous ones costs about 0.58 bits/node/block/step for k in {1, 2, 3}.
Contraction is also sparse in time by default: nodes alternate between
updating every step and every second step (staggered, frozen otherwise),
cutting the tape rate further while improving memory capacity.
Frozen nodes export nothing, and the schedule is known to both directions.

Total state = (a, b, tape).  Given the input sequence, the total dynamics is
exactly invertible on the integer lattice: run it backwards and you recover
the initial (a, b) bit for bit, consuming the tape.  The visible reservoir
forgets; the tape remembers; the tape growth rate is the price of forgetting,
i.e. a concrete, countable version of entropy production.

Chaos is tuned with the coupling gain ``s`` and the mixing spectral radius
``rho``.  Near the edge of chaos (largest conditional Lyapunov exponent
around zero) memory capacity is best; deep in the chaotic regime the state
scrambles faster than a linear readout can follow and memory collapses.
That trade-off is measured, not assumed, in ``examples/benchmark.py``.
"""

from __future__ import annotations

import numpy as np


def _trunc_div_pow2(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """trunc(a / 2**k) elementwise, exact for integers."""
    return np.sign(a) * (np.abs(a) >> k)


def contract(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """C(a) = a - trunc(a / 2**k); leak alpha = 1 - 2**-k per node."""
    return a - _trunc_div_pow2(a, k)


def contraction_flag(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """One bit per node identifying the preimage of contract(a, k).

    The ambiguous preimage pairs are ((m+1)*2**k - 1, (m+1)*2**k) and their
    negatives; the flag marks the multiple of 2**k.
    """
    return ((a % (1 << k)) == 0) & (a != 0)


def contraction_ambiguous(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """True where y = contract(a, k) has two preimages (flag must be kept).

    The ambiguous outputs are exactly the nonzero multiples of 2**k - 1.
    Both sides can compute this mask: forward from C(a), reverse from the
    recovered y, so the mask itself never needs to be stored.
    """
    return (y != 0) & (y % ((1 << k) - 1) == 0)


def invert_contract(y: np.ndarray, k: np.ndarray, flag: np.ndarray) -> np.ndarray:
    """Recover a from y = contract(a, k) and the recorded flag bit."""
    y = np.asarray(y, dtype=np.int64)
    k = np.asarray(k, dtype=np.int64)
    # Candidates a = y + m where m = trunc(a / 2**k) is near y / (2**k - 1).
    # Search a small window of m values vectorially and keep exact matches.
    denom = (1 << k) - 1
    m0 = np.sign(y) * (np.abs(y) // denom)
    best = np.zeros_like(y)
    found = np.zeros(y.shape, dtype=bool)
    for dm in range(-3, 4):
        cand = y + m0 + dm
        ok = contract(cand, k) == y
        is_multiple = ((cand % (1 << k)) == 0) & (cand != 0)
        # Prefer the candidate matching the flag; fall back to any match.
        take = ok & (is_multiple == flag)
        best = np.where(take, cand, best)
        found |= take
    if not np.all(found):
        # Unique-preimage case where the flag does not select (should not
        # happen for flags produced by contraction_flag, but stay total).
        for dm in range(-3, 4):
            cand = y + m0 + dm
            ok = (contract(cand, k) == y) & ~found
            best = np.where(ok, cand, best)
            found |= ok
    if not np.all(found):
        raise ValueError("no preimage found; state/tape inconsistent")
    return best

def _append_bits(buf: bytearray, n_bits: int, bits: np.ndarray) -> int:
    """Append bits (MSB-first) to a bitstream; return the new bit count."""
    if len(bits) == 0:
        return n_bits
    partial = n_bits % 8
    # Combine the existing partial byte (if any) with the new bits into one
    # integer, then emit whole bytes.
    value = 0
    if partial:
        value = buf[-1] >> (8 - partial)
        del buf[-1]
    for bit in bits:
        value = (value << 1) | int(bit)
    total = partial + len(bits)
    n_bytes = (total + 7) // 8
    buf.extend((value << (n_bytes * 8 - total)).to_bytes(n_bytes, "big"))
    return n_bits + len(bits)


def _pop_bits(buf: bytearray, n_bits: int, n: int) -> tuple[np.ndarray, int]:
    """Remove and return the last n bits of a bitstream, in original order."""
    if n == 0:
        return np.zeros(0, dtype=bool), n_bits
    if n > n_bits:
        raise ValueError("entropy tape underflow")
    remaining = n_bits - n
    # Bytes covering the last n bits, plus any partial byte before them.
    start_byte = remaining // 8
    chunk = bytes(buf[start_byte:])
    value = int.from_bytes(chunk, "big")
    # Drop padding bits at the end, then the bits before the popped range.
    value >>= len(chunk) * 8 - (n_bits - start_byte * 8)
    value &= (1 << n) - 1
    bits = np.array([(value >> (n - 1 - i)) & 1 for i in range(n)], dtype=bool)
    # Truncate the stream to `remaining` bits, zeroing the partial byte.
    del buf[(remaining + 7) // 8:]
    if remaining % 8:
        buf[-1] &= 0xFF << (8 - remaining % 8)
    return bits, remaining


def _orthogonal(rng: np.random.Generator, n: int, rho: float) -> np.ndarray:
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    return q * rho


class ReversibleChaosReservoir:
    """Integer-lattice reversible reservoir with an entropy tape.

    Parameters
    ----------
    n_per_block: nodes in each of the two coupled blocks (features = 2*n).
    input_dim: dimension of the input vector u_t.
    leak_exponents: per-node k values (alpha = 1 - 2**-k), cycled to fill
        each block.  Heterogeneous k gives heterogeneous timescales.
    contract_periods: per-node update periods, cycled to fill each block.
        A node with period T contracts (and receives its coupling increment)
        only every T-th step, staggered by node index; on other steps it is
        frozen.  Sparse contraction cuts the tape rate roughly by the mean
        period, because frozen nodes export no ambiguity bits.  The schedule
        is deterministic and known to both directions, so it costs no tape.
        A period of 0 means never scheduled.
    event_threshold: if set, a node also updates when its coupling drive
        magnitude exceeds this threshold (event-driven contraction), on top
        of the schedule.  The drive is recomputable in reverse (from the
        partner block and the input), so the decision costs no tape.
        Measured result: event-driven activation is worse than the plain
        schedule at the same tape rate; see README.
    gain: coupling gain s; F, G are scaled by s * (1 - alpha) so slow nodes
        integrate small increments over their longer timescale.
    rho: spectral radius of the orthogonal mixing matrices.
    input_scale: magnitude of the +- input weights.
    scale: fixed-point scale S; state integers represent a / S.
    seed: RNG seed for mixing/input weights.
    """

    def __init__(
        self,
        n_per_block: int = 64,
        input_dim: int = 1,
        leak_exponents: tuple[int, ...] = (1, 2, 3),
        contract_periods: tuple[int, ...] = (1, 2),
        event_threshold: float | None = None,
        gain: float = 0.8,
        rho: float = 1.5,
        input_scale: float = 1.0,
        scale: int = 4096,
        seed: int = 0,
    ) -> None:
        self.n = int(n_per_block)
        self.input_dim = int(input_dim)
        self.gain = float(gain)
        self.rho = float(rho)
        self.input_scale = float(input_scale)
        self.scale = int(scale)
        rng = np.random.default_rng(seed)
        self.k = np.resize(np.asarray(leak_exponents, dtype=np.int64), self.n)
        self.alpha = 1.0 - 2.0 ** (-self.k.astype(float))
        self.period = np.resize(np.asarray(contract_periods, dtype=np.int64), self.n)
        if np.any(self.period < 0):
            raise ValueError("contract_periods must be >= 0")
        self.event_threshold = event_threshold
        idx = np.arange(self.n)
        safe_period = np.maximum(self.period, 1)
        self._phase_a = idx % safe_period
        self._phase_b = (idx + safe_period // 2) % safe_period
        self.W1 = _orthogonal(rng, self.n, rho)
        self.W2 = _orthogonal(rng, self.n, rho)
        signs = rng.choice([-1.0, 1.0], size=(2, self.n, self.input_dim))
        self.V1 = signs[0] * input_scale / np.sqrt(self.input_dim)
        self.V2 = signs[1] * input_scale / np.sqrt(self.input_dim)
        self.reset()

    # -- state ---------------------------------------------------------
    def reset(self) -> None:
        self.a = np.zeros(self.n, dtype=np.int64)
        self.b = np.zeros(self.n, dtype=np.int64)
        self._tape_buf = bytearray()  # entropy tape as one packed bitstream
        self._tape_n_bits = 0
        self._step_count = 0

    def get_state(self):
        tape = (bytes(self._tape_buf), self._tape_n_bits, self._step_count)
        return self.a.copy(), self.b.copy(), tape

    def set_state(self, state) -> None:
        a, b, tape = state
        self.a = np.array(a, dtype=np.int64)
        self.b = np.array(b, dtype=np.int64)
        self._tape_buf = bytearray(tape[0])
        self._tape_n_bits = int(tape[1])
        self._step_count = int(tape[2]) if len(tape) > 2 else 0

    @property
    def tape_bits(self) -> int:
        """Logical bits exported to the entropy tape so far.

        Only ambiguous contractions record a flag, so this is well below
        the 2*n bits/step of unconditional recording.
        """
        return self._tape_n_bits

    @property
    def tape_bytes(self) -> int:
        """Stored tape size in bytes (one packed bitstream, no per-step padding)."""
        return len(self._tape_buf)

    # -- couplings -----------------------------------------------------
    def _drive(self, W: np.ndarray, V: np.ndarray,
               other: np.ndarray, u: np.ndarray) -> np.ndarray:
        return W @ (other / self.scale) + V @ u

    def _coupling(self, W: np.ndarray, V: np.ndarray,
                  other: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Quantized F/G: integer increment, deterministic in (other, u)."""
        drive = self._drive(W, V, other, u)
        inc = self.gain * (1.0 - self.alpha) * np.tanh(drive) * self.scale
        # Quantize coarsely (steps of 16 lattice units) so that last-ulp
        # differences in tanh evaluation cannot flip the recorded increment
        # when it is recomputed during reversal.
        return (np.round(inc / 16.0) * 16).astype(np.int64)

    def _as_input(self, u) -> np.ndarray:
        u = np.atleast_1d(np.asarray(u, dtype=float))
        if u.shape != (self.input_dim,):
            raise ValueError(f"expected input shape ({self.input_dim},), got {u.shape}")
        return u

    def _active_masks(self, t: int, a: np.ndarray, b: np.ndarray,
                      u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Which nodes update at step t, given a' (=a here) and b.

        Forward: a is the pre-update a for the a-mask drive (which depends
        on b) and the post-update a' for the b-mask drive.  Reverse: a is
        a' and b is the recovered pre-update b.  Either way both drives are
        recomputable, so event decisions cost no tape.
        """
        safe_period = np.maximum(self.period, 1)
        active_a = (self.period > 0) & ((t + self._phase_a) % safe_period == 0)
        active_b = (self.period > 0) & ((t + self._phase_b) % safe_period == 0)
        if self.event_threshold is not None:
            active_a = active_a | (np.abs(self._drive(self.W1, self.V1, b, u))
                                   > self.event_threshold)
            active_b = active_b | (np.abs(self._drive(self.W2, self.V2, a, u))
                                   > self.event_threshold)
        return active_a, active_b

    # -- dynamics ------------------------------------------------------
    def step(self, u) -> np.ndarray:
        """Advance one step under input u; return readout features."""
        u = self._as_input(u)
        t = self._step_count
        # a-mask drive depends on b (known now); b-mask drive depends on
        # a', so compute a first, then the b mask.  _active_masks with the
        # pre-update a gives the correct a mask; recompute for b after.
        active_a, _ = self._active_masks(t, self.a, self.b, u)
        ca = np.where(active_a, contract(self.a, self.k), self.a)
        bits_a = contraction_flag(self.a, self.k)[
            active_a & contraction_ambiguous(ca, self.k)]
        a_new = ca + np.where(active_a, self._coupling(self.W1, self.V1, self.b, u), 0)
        _, active_b = self._active_masks(t, a_new, self.b, u)
        cb = np.where(active_b, contract(self.b, self.k), self.b)
        bits_b = contraction_flag(self.b, self.k)[
            active_b & contraction_ambiguous(cb, self.k)]
        self.a = a_new
        self.b = cb + np.where(active_b, self._coupling(self.W2, self.V2, self.a, u), 0)
        self._step_count += 1
        # Append a's bits then b's: reversal pops from the end of the
        # bitstream, recovering b first, and each block's ambiguity mask
        # is recomputed from its y, so no lengths or masks are stored.
        bits = np.concatenate([bits_a, bits_b])
        self._tape_n_bits = _append_bits(self._tape_buf, self._tape_n_bits, bits)
        return self.features()

    def reverse_step(self, u) -> np.ndarray:
        """Undo one step that was taken under input u, consuming the tape."""
        u = self._as_input(u)
        # Note: a step may legitimately record zero bits (e.g. from the
        # zero state, where no contraction is ambiguous), so an empty tape
        # is not by itself an error; _pop_bits raises on underflow.
        t = self._step_count - 1
        if t < 0:
            raise ValueError("no step to reverse")
        # Masks are recomputed once b is recovered (below) for a, and from
        # a' directly for b; start with the b mask via a placeholder b.
        _, active_b = self._active_masks(t, self.a, self.b, u)
        # b' = C(b) + G(a', u) on active nodes, b' = b on frozen ones.
        # a' is current a, so recover b first; its flag bits are last.
        y_b = self.b - np.where(active_b, self._coupling(self.W2, self.V2, self.a, u), 0)
        mask_b = active_b & contraction_ambiguous(y_b, self.k)
        bits_b, self._tape_n_bits = _pop_bits(
            self._tape_buf, self._tape_n_bits, int(mask_b.sum()))
        b = y_b.copy()
        if np.any(active_b):
            flag_b = np.zeros(int(active_b.sum()), dtype=bool)
            flag_b[contraction_ambiguous(y_b[active_b], self.k[active_b])] = bits_b
            b[active_b] = invert_contract(y_b[active_b], self.k[active_b], flag_b)
        # a' = C(a) + F(b, u) on active nodes: now b is known, recover a.
        active_a, _ = self._active_masks(t, self.a, b, u)
        y_a = self.a - np.where(active_a, self._coupling(self.W1, self.V1, b, u), 0)
        mask_a = active_a & contraction_ambiguous(y_a, self.k)
        bits_a, self._tape_n_bits = _pop_bits(
            self._tape_buf, self._tape_n_bits, int(mask_a.sum()))
        a = y_a.copy()
        if np.any(active_a):
            flag_a = np.zeros(int(active_a.sum()), dtype=bool)
            flag_a[contraction_ambiguous(y_a[active_a], self.k[active_a])] = bits_a
            a[active_a] = invert_contract(y_a[active_a], self.k[active_a], flag_a)
        self.a, self.b = a, b
        self._step_count -= 1
        return self.features()

    def run(self, U: np.ndarray) -> np.ndarray:
        """Run over inputs U (shape (T,) or (T, input_dim)); return features."""
        U = np.asarray(U, dtype=float)
        if U.ndim == 1:
            U = U[:, None]
        return np.array([self.step(u) for u in U])

    def reverse_run(self, U: np.ndarray) -> np.ndarray:
        """Undo a run: U is the forward input sequence, in forward order."""
        U = np.asarray(U, dtype=float)
        if U.ndim == 1:
            U = U[:, None]
        return np.array([self.reverse_step(u) for u in U[::-1]])

    def features(self) -> np.ndarray:
        return np.concatenate([np.tanh(self.a / self.scale),
                               np.tanh(self.b / self.scale)])


class RidgeReadout:
    """The only trained part: a ridge-regression readout on the features."""

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = float(alpha)
        self.w: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeReadout":
        Xb = np.hstack([X, np.ones((len(X), 1))])
        A = Xb.T @ Xb + self.alpha * np.eye(Xb.shape[1])
        A[-1, -1] -= self.alpha  # do not regularize the bias
        self.w = np.linalg.solve(A, Xb.T @ y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.w is None:
            raise ValueError("readout is not fitted")
        return np.hstack([X, np.ones((len(X), 1))]) @ self.w


def r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    return float(1.0 - ss_res / ss_tot)

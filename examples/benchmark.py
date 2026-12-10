"""Measure RCRC: exact reversibility, memory, NARMA-10, chaos trade-off.

Run from the repository root:  python3 examples/benchmark.py
All numbers are held-out (readout trained on an earlier segment only).
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rcrc import ReversibleChaosReservoir, RidgeReadout, r2_score


def memory_capacity(X, u):
    caps = []
    for d in range(1, 21):
        readout = RidgeReadout(10.0).fit(X[1000:3500], u[1000 - d : 3500 - d])
        caps.append(max(r2_score(u[3500 - d : 5000 - d], readout.predict(X[3500:])), 0.0))
    return sum(caps), caps


def narma10_series(T=6000, seed=3):
    rng = np.random.default_rng(seed)
    u = rng.uniform(0, 0.5, T)
    y = np.zeros(T)
    for t in range(10, T - 1):
        y[t + 1] = (0.3 * y[t] + 0.05 * y[t] * np.sum(y[t - 9 : t + 1])
                    + 1.5 * u[t - 9] * u[t] + 0.1)
    return u, y


def narma10_nrmse(X, y):
    readout = RidgeReadout(10.0).fit(X[1000:4000], y[1001:4001])
    pred = readout.predict(X[4000:5999])
    return float(np.sqrt(np.mean((y[4001:6000] - pred) ** 2)) / np.std(y[4001:6000]))


def esn_features(u, n=128, rho=0.9, leak=0.3, input_scale=0.5, seed=0):
    """Plain echo-state network baseline with the same feature count."""
    rng = np.random.default_rng(seed)
    W = np.linalg.qr(rng.normal(size=(n, n)))[0] * rho
    v = rng.choice([-1.0, 1.0], n) * input_scale
    x = np.zeros(n)
    X = []
    for t in range(len(u)):
        x = (1 - leak) * x + leak * np.tanh(W @ x + v * u[t])
        X.append(x.copy())
    return np.array(X)


def sensitivity(kw, u):
    """RMS state difference 500 steps after a 1/16-full-scale perturbation."""
    m1 = ReversibleChaosReservoir(**kw)
    m2 = ReversibleChaosReservoir(**kw)
    m1.run(u[:1000])
    m2.run(u[:1000])
    m2.a[0] += 256
    for t in range(1000, 1500):
        m1.step(u[t])
        m2.step(u[t])
    return float(np.sqrt(np.mean(((m1.a - m2.a) / m1.scale) ** 2
                                 + ((m1.b - m2.b) / m1.scale) ** 2)))


def main():
    rng = np.random.default_rng(1)
    u = rng.uniform(-1, 1, 5000)
    un, y = narma10_series()

    print("== exact reversibility ==")
    m = ReversibleChaosReservoir()
    a0, b0, _ = m.get_state()
    m.run(u)
    print(f"forward 5000 steps, entropy tape = {m.tape_bits} bits "
          f"({m.tape_bits / 5000:.1f} bits/step logical, "
          f"{m.tape_bytes / 5000:.1f} bytes/step stored; "
          f"unconditional recording would be {2 * m.n} bits/step)")
    m.reverse_run(u)
    print(f"reverse 5000 steps, state recovered bit-for-bit: "
          f"{np.array_equal(m.a, a0) and np.array_equal(m.b, b0)}, "
          f"tape remaining: {m.tape_bits} bits")

    print("\n== regimes (held-out) ==")
    print(f"{'regime':<22}{'memory cap.':>12}{'NARMA10 NRMSE':>15}{'perturb. x500':>15}")
    regimes = [
        ("ordered  g=0.5 r=1.2", {"gain": 0.5, "rho": 1.2}),
        ("edge     g=0.8 r=1.5", {}),  # default configuration
        ("chaotic  g=1.5 r=2.0", {"gain": 1.5, "rho": 2.0}),
        ("deep     g=2.5 r=2.5", {"gain": 2.5, "rho": 2.5}),
    ]
    for name, kw in regimes:
        mc, _ = memory_capacity(ReversibleChaosReservoir(**kw).run(u), u)
        nrmse = narma10_nrmse(ReversibleChaosReservoir(**kw).run(un), y)
        sens = sensitivity(kw, u)
        print(f"{name:<22}{mc:>12.2f}{nrmse:>15.3f}{sens:>15.3f}")

    mc, _ = memory_capacity(esn_features(u), u)
    nrmse = narma10_nrmse(esn_features(un), y)
    print(f"{'ESN baseline':<22}{mc:>12.2f}{nrmse:>15.3f}{'-':>15}")

    print("\n== sparse contraction: tape rate vs performance ==")
    print(f"{'periods':<22}{'tape bits/step':>15}{'memory cap.':>13}{'NARMA10':>10}")
    for periods in [(1,), (1, 2), (2,), (4,)]:
        m = ReversibleChaosReservoir(contract_periods=periods)
        mc, _ = memory_capacity(m.run(u), u)
        nrmse = narma10_nrmse(
            ReversibleChaosReservoir(contract_periods=periods).run(un), y)
        label = str(periods) + (" (default)" if periods == (1, 2) else "")
        print(f"{label:<22}{m.tape_bits / 5000:>15.1f}{mc:>13.2f}{nrmse:>10.3f}")

    print("\n== event-driven contraction (drive threshold) ==")
    print(f"{'config':<22}{'tape bits/step':>15}{'memory cap.':>13}{'NARMA10':>10}")
    for label, kw in [
        ("event theta=0.3", dict(contract_periods=(0,), event_threshold=0.3)),
        ("event+hb4 theta=0.5", dict(contract_periods=(4,), event_threshold=0.5)),
        ("schedule (1,2) default", dict()),
    ]:
        m = ReversibleChaosReservoir(**kw)
        mc, _ = memory_capacity(m.run(u), u)
        nrmse = narma10_nrmse(ReversibleChaosReservoir(**kw).run(un), y)
        print(f"{label:<22}{m.tape_bits / 5000:>15.1f}{mc:>13.2f}{nrmse:>10.3f}")

if __name__ == "__main__":
    main()

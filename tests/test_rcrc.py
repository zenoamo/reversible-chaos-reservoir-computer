import unittest

import numpy as np

from rcrc import (
    ReversibleChaosReservoir,
    RidgeReadout,
    contract,
    contraction_ambiguous,
    contraction_flag,
    invert_contract,
    r2_score,
)


class TestRCRC(unittest.TestCase):
    def test_contraction_inverse_is_exact(self):
        for k in [1, 2, 3, 4, 5]:
            a = np.arange(-20000, 20001)
            kk = np.full_like(a, k)
            rec = invert_contract(contract(a, kk), kk, contraction_flag(a, kk))
            self.assertTrue(np.array_equal(a, rec), f"k={k}")

    def test_ambiguity_mask_matches_preimage_count(self):
        for k in [1, 2, 3, 4]:
            a = np.arange(-20000, 20001)
            kk = np.full_like(a, k)
            y = contract(a, kk)
            vals, counts = np.unique(y, return_counts=True)
            ambiguous = set(vals[counts > 1].tolist())
            mask = contraction_ambiguous(y, kk)
            self.assertTrue(all((yy in ambiguous) == bool(mm)
                                for yy, mm in zip(y, mask)), f"k={k}")

    def test_forward_then_reverse_recovers_state_bit_for_bit(self):
        rng = np.random.default_rng(0)
        u = rng.uniform(-1, 1, 2000)
        m = ReversibleChaosReservoir()
        a0, b0, _ = m.get_state()
        m.run(u)
        # Ambiguous-only recording: well below 2*n bits/step unconditional.
        self.assertLess(m.tape_bits, 2000 * 2 * m.n * 0.7)
        self.assertGreater(m.tape_bits, 0)
        m.reverse_run(u)
        self.assertTrue(np.array_equal(m.a, a0))
        self.assertTrue(np.array_equal(m.b, b0))
        self.assertEqual(m.tape_bits, 0)

    def test_reverse_from_nonzero_state_and_multidim_input(self):
        rng = np.random.default_rng(1)
        U = rng.uniform(-1, 1, (500, 3))
        m = ReversibleChaosReservoir(input_dim=3, n_per_block=32)
        m.a = rng.integers(-5000, 5000, m.n)
        m.b = rng.integers(-5000, 5000, m.n)
        a0, b0, _ = m.get_state()
        X = m.run(U)
        self.assertEqual(X.shape, (500, 64))
        m.reverse_run(U)
        self.assertTrue(np.array_equal(m.a, a0))
        self.assertTrue(np.array_equal(m.b, b0))

    def test_sparse_contraction_reverses_and_cuts_tape(self):
        rng = np.random.default_rng(3)
        u = rng.uniform(-1, 1, 1000)
        dense = ReversibleChaosReservoir(contract_periods=(1,))
        sparse = ReversibleChaosReservoir(contract_periods=(4,))
        dense.run(u)
        a0, b0, _ = sparse.get_state()
        sparse.run(u)
        self.assertLess(sparse.tape_bits, dense.tape_bits / 3)
        # Save/restore mid-run must preserve the contraction schedule.
        state = sparse.get_state()
        restored = ReversibleChaosReservoir(contract_periods=(4,))
        restored.set_state(state)
        restored.reverse_run(u)
        self.assertTrue(np.array_equal(restored.a, a0))
        self.assertTrue(np.array_equal(restored.b, b0))
        self.assertEqual(restored.tape_bits, 0)

    def test_event_driven_contraction_reverses(self):
        rng = np.random.default_rng(4)
        u = rng.uniform(-1, 1, 1000)
        for kw in [dict(contract_periods=(0,), event_threshold=0.3),
                   dict(contract_periods=(4,), event_threshold=0.5)]:
            m = ReversibleChaosReservoir(**kw)
            a0, b0, _ = m.get_state()
            m.run(u)
            self.assertGreater(m.tape_bits, 0)
            m.reverse_run(u)
            self.assertTrue(np.array_equal(m.a, a0))
            self.assertTrue(np.array_equal(m.b, b0))
            self.assertEqual(m.tape_bits, 0)

    def test_determinism(self):
        rng = np.random.default_rng(2)
        u = rng.uniform(-1, 1, 300)
        x1 = ReversibleChaosReservoir(seed=7).run(u)
        x2 = ReversibleChaosReservoir(seed=7).run(u)
        self.assertTrue(np.array_equal(x1, x2))

    def test_memory_capacity_beats_chance(self):
        rng = np.random.default_rng(1)
        u = rng.uniform(-1, 1, 5000)
        X = ReversibleChaosReservoir().run(u)
        caps = []
        for d in range(1, 21):
            readout = RidgeReadout(10.0).fit(X[1000:3500], u[1000 - d : 3500 - d])
            caps.append(max(r2_score(u[3500 - d : 5000 - d],
                                     readout.predict(X[3500:])), 0.0))
        # Measured ~3.4 for the default configuration; require a safe margin.
        self.assertGreater(sum(caps), 2.0)
        self.assertGreater(caps[0], 0.3)

    def test_chaotic_regime_amplifies_perturbation(self):
        rng = np.random.default_rng(2)
        u = rng.uniform(-1, 1, 1500)
        diffs = {}
        for name, kw in [("edge", {}), ("chaotic", {"gain": 1.5, "rho": 2.0})]:
            m1 = ReversibleChaosReservoir(**kw)
            m2 = ReversibleChaosReservoir(**kw)
            m1.run(u[:1000])
            m2.run(u[:1000])
            m2.a[0] += 256  # 1/16 of full scale in one node
            for t in range(1000, 1500):
                m1.step(u[t])
                m2.step(u[t])
            diffs[name] = float(
                np.sqrt(np.mean(((m1.a - m2.a) / m1.scale) ** 2
                                + ((m1.b - m2.b) / m1.scale) ** 2))
            )
        self.assertGreater(diffs["chaotic"], 10 * max(diffs["edge"], 1e-3))


if __name__ == "__main__":
    unittest.main()

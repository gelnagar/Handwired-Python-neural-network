"""Hand-wired neural networks in Python, after https://chenglou.me/handwired/

The idea: ordinary branching code is rewritten as a fixed network of ReLU
units whose weights are *computed from the code*, not trained. The result is
exact on grid-aligned inputs, and differentiable.

Two primitives only (same as the original):
    affine(terms, bias)                    -> sum(coef * wire) + bias
    reglu(left, left_bias, gate, gate_bias) -> (left + lb) * max(0, gate + gb)
Everything else (compare, and/or/not, select) is built from those.

Run:  python3 handwired.py
"""
import random

import numpy as np

F = np.float32


class Wire(int):
    """Index of a value in the network (distinct from a plain int constant)."""


class Circuit:
    def __init__(self, inputs, grid=1.0):
        """inputs: list of names. grid: spacing every compared value sits on."""
        self.names = list(inputs)
        self.grid = grid
        self.ops = []                      # one per non-input wire
        self.depth = [0] * len(inputs)     # layer index of each wire
        self.n_weights = 0
        for i, name in enumerate(inputs):
            setattr(self, name, Wire(i))

    # ---- the two primitives -------------------------------------------
    def _add(self, op, deps, n_weights):
        self.ops.append(op)
        self.depth.append(1 + max((self.depth[w] for w in deps), default=0))
        self.n_weights += n_weights
        return Wire(len(self.depth) - 1)

    def affine(self, terms, bias=0.0):
        return self._add(("affine", terms, bias), [w for w, _ in terms], len(terms) + 1)

    def reglu(self, left, left_bias, gate, gate_bias):
        deps = [w for w, _ in left] + [w for w, _ in gate]
        return self._add(("reglu", left, left_bias, gate, gate_bias), deps, len(deps) + 2)

    # ---- built from the primitives ------------------------------------
    def _lin(self, x):
        """A Wire or a numeric constant as (terms, bias)."""
        return ([(x, 1.0)], 0.0) if isinstance(x, Wire) else ([], float(x))

    def _diff(self, a, b, shift=0.0):
        """(a - b) / grid + shift, as (terms, bias)."""
        (ta, ba), (tb, bb) = self._lin(a), self._lin(b)
        g = self.grid
        terms = [(w, c / g) for w, c in ta] + [(w, -c / g) for w, c in tb]
        return terms, (ba - bb) / g + shift

    def relu(self, terms, bias=0.0):
        return self.reglu([], 1.0, terms, bias)

    def gt(self, a, b):
        """1 if a > b else 0. Exact when a and b are multiples of grid."""
        t, k = self._diff(a, b)
        return self.affine([(self.relu(t, k), 1.0), (self.relu(t, k - 1), -1.0)])

    def ge(self, a, b):
        t, k = self._diff(a, b, shift=1.0)
        return self.affine([(self.relu(t, k), 1.0), (self.relu(t, k - 1), -1.0)])

    def lt(self, a, b):
        return self.gt(b, a)

    def le(self, a, b):
        return self.ge(b, a)

    def eq(self, a, b):
        """Triangle bump: relu(d+1) - 2 relu(d) + relu(d-1) is 1 only at d = 0."""
        t, k = self._diff(a, b)
        return self.affine([(self.relu(t, k + 1), 1.0), (self.relu(t, k), -2.0),
                            (self.relu(t, k - 1), 1.0)])

    def not_(self, bit):
        return self.affine([(bit, -1.0)], 1.0)

    def all(self, *bits):
        return self.relu([(b, 1.0) for b in bits], -(len(bits) - 1))

    def any(self, *bits):
        return self.not_(self.all(*[self.not_(b) for b in bits]))

    def select(self, cond, off, on):
        """cond ? on : off  ==  off + (on - off) * relu(cond). Branchless if."""
        (t_on, b_on), (t_off, b_off) = self._lin(on), self._lin(off)
        left = t_on + [(w, -c) for w, c in t_off]
        gated = self.reglu(left, b_on - b_off, [(cond, 1.0)], 0.0)
        return self.affine([(gated, 1.0)] + t_off, b_off)

    # ---- running it ---------------------------------------------------
    def _forward(self, inputs):
        vals = [np.asarray(inputs[n], dtype=F) for n in self.names]
        pre = []                                    # (left, gate) kept for backward
        dot = lambda terms, bias: sum((F(c) * vals[w] for w, c in terms), F(bias))
        for op in self.ops:
            if op[0] == "affine":
                vals.append(F(dot(op[1], op[2])))
                pre.append(None)
            else:
                left, gate = F(dot(op[1], op[2])), F(dot(op[3], op[4]))
                vals.append(F(left * np.maximum(F(0), gate)))
                pre.append((left, gate))
        return vals, pre

    def run(self, out, **inputs):
        """Evaluate wire(s) `out`. Inputs may be scalars or numpy arrays."""
        vals, _ = self._forward(inputs)
        return vals[out] if isinstance(out, Wire) else [vals[w] for w in out]

    def grad(self, out, **inputs):
        """d out / d each input, by reverse-mode through the same network."""
        vals, pre = self._forward(inputs)
        g = [np.zeros_like(vals[out]) for _ in vals]
        g[out] = np.ones_like(vals[out])
        n_in = len(self.names)
        for i in reversed(range(len(self.ops))):
            op, go = self.ops[i], g[n_in + i]
            if op[0] == "affine":
                for w, c in op[1]:
                    g[w] = g[w] + F(c) * go
            else:
                left, gate = pre[i]
                for w, c in op[1]:
                    g[w] = g[w] + F(c) * np.maximum(F(0), gate) * go
                for w, c in op[3]:
                    g[w] = g[w] + F(c) * left * (gate > 0) * go
        return {n: g[i] for i, n in enumerate(self.names)}

    def stats(self):
        return f"{len(self.ops)} units, {max(self.depth)} layers, {self.n_weights} weights, 0 training"


# ======================================================================
# Demo 1: the example from the page:  a > 4 ? 10 : 12
# ======================================================================
def demo_ternary():
    c = Circuit(["a"])
    out = c.select(c.gt(c.a, 4), off=12, on=10)
    a = np.arange(-20, 21)
    got = c.run(out, a=a)
    want = np.where(a > 4, 10, 12)
    assert np.array_equal(got, want)
    print("1. a > 4 ? 10 : 12       ", c.stats())
    print("   a = 3, 4, 5, 6  ->", c.run(out, a=np.array([3, 4, 5, 6])).astype(int).tolist())


# ======================================================================
# Demo 2: a letter-grade function with several branches
# ======================================================================
def grade_reference(score):
    if score >= 90: return 4
    if score >= 80: return 3
    if score >= 70: return 2
    if score >= 60: return 1
    return 0


def demo_grades():
    c = Circuit(["score"])
    out = 0.0
    for cutoff, points in [(60, 1), (70, 2), (80, 3), (90, 4)]:   # later wins
        out = c.select(c.ge(c.score, cutoff), off=out, on=points)
    s = np.arange(0, 101)
    assert np.array_equal(c.run(out, score=s), [grade_reference(x) for x in s])
    print("2. if/elif grade ladder  ", c.stats())


# ======================================================================
# Demo 3: a stateful toggle switch (the tutorial's example, minus the spring).
# Press on the track arms it; release on the track while armed flips it.
# The network is pure; the host loop feeds its outputs back in as state.
# ======================================================================
W, H = 52, 32   # track size in pixels


def toggle_reference(x, y, down, prev_down, armed, on):
    inside = 0 <= x < W and 0 <= y < H
    pressed, released = down and not prev_down, prev_down and not down
    if released and armed and inside:
        on = not on
    if pressed:
        armed = inside
    elif released:
        armed = False
    return int(armed), int(on)


def build_toggle():
    c = Circuit(["x", "y", "down", "prev_down", "armed", "on"])
    inside = c.all(c.ge(c.x, 0), c.lt(c.x, W), c.ge(c.y, 0), c.lt(c.y, H))
    pressed = c.all(c.down, c.not_(c.prev_down))
    released = c.all(c.prev_down, c.not_(c.down))
    flip = c.all(released, c.armed, inside)
    new_on = c.select(flip, off=c.on, on=c.not_(c.on))
    new_armed = c.select(pressed, off=c.select(released, off=c.armed, on=0.0), on=inside)
    return c, new_armed, new_on


def demo_toggle():
    c, new_armed, new_on = build_toggle()
    rng = random.Random(0)
    net = ref = (0, 0)           # (armed, on)
    prev_down, flips = 0, 0
    for _ in range(20000):
        x, y = rng.randint(-20, 80), rng.randint(-20, 60)
        down = rng.random() < 0.5
        a, o = c.run([new_armed, new_on], x=x, y=y, down=down,
                     prev_down=prev_down, armed=net[0], on=net[1])
        net_next = (int(a), int(o))
        ref_next = toggle_reference(x, y, down, prev_down, *ref)
        assert net_next == ref_next, (x, y, down, prev_down, net, ref)
        flips += net_next[1] != net[1]
        net, ref, prev_down = net_next, ref_next, down
    print("3. toggle switch         ", c.stats())
    print(f"   20000 random pointer events, {flips} flips, matches plain Python every step")


# ======================================================================
# Demo 4: it is differentiable
# ======================================================================
def demo_grad():
    c = Circuit(["a", "hi"])
    out = c.select(c.gt(c.a, 4), off=12, on=c.hi)      # a > 4 ? hi : 12
    g_on = c.grad(out, a=7.0, hi=10.0)
    g_off = c.grad(out, a=2.0, hi=10.0)
    assert g_on["hi"] == 1 and g_off["hi"] == 0
    print("4. gradients of (a > 4 ? hi : 12) w.r.t. hi:",
          f"taken branch {float(g_on['hi'])}, untaken branch {float(g_off['hi'])}")


if __name__ == "__main__":
    demo_ternary()
    demo_grades()
    demo_toggle()
    demo_grad()
    print("all checks passed")

# Handwired-Python-neural-network

A small Python take on the idea from [Handwired](https://chenglou.me/handwired/):
turn ordinary branching code into a neural network whose weights are computed
from the code instead of trained.

`a > 4 ? 10 : 12` becomes a fixed network of ReLU units that gives the same
answer, and that you can take gradients through.

## Run

```bash
pip install -r requirements.txt
python3 handwired.py
```

Expected output:

```
1. a > 4 ? 10 : 12        5 units, 4 layers, 14 weights, 0 training
   a = 3, 4, 5, 6  -> [12, 12, 10, 10]
2. if/elif grade ladder   20 units, 10 layers, 62 weights, 0 training
3. toggle switch          25 units, 6 layers, 84 weights, 0 training
   20000 random pointer events, 191 flips, matches plain Python every step
4. gradients of (a > 4 ? hi : 12) w.r.t. hi: taken branch 1.0, untaken branch 0.0
all checks passed
```

## How it works

There are two primitives, the same two the original uses:

| Primitive | Computes |
|---|---|
| `affine(terms, bias)` | `sum(coef * wire) + bias` |
| `reglu(left, left_bias, gate, gate_bias)` | `(left + left_bias) * max(0, gate + gate_bias)` |

Everything else is built from them:

| Helper | Construction |
|---|---|
| `relu(x)` | `reglu` with a constant left side of 1 |
| `gt(a, b)` | `relu(d) - relu(d - 1)` where `d = (a - b) / grid` |
| `eq(a, b)` | `relu(d + 1) - 2 relu(d) + relu(d - 1)` |
| `all(bits...)` | `relu(sum(bits) - (n - 1))` |
| `not_(bit)` | `1 - bit` |
| `select(cond, off, on)` | `off + (on - off) * relu(cond)` |

## Use

```python
from handwired import Circuit
import numpy as np

c = Circuit(["a"])
out = c.select(c.gt(c.a, 4), off=12, on=10)   # a > 4 ? 10 : 12

c.run(out, a=np.array([3, 4, 5, 6]))          # [12, 12, 10, 10]
c.grad(out, a=7.0)                            # gradient w.r.t. each input
print(c.stats())                              # units, layers, weights
```

## Limits

- Comparisons are exact only when the compared values sit on a fixed grid
  (whole numbers by default; pass `grid=` to `Circuit` to change it). Between
  grid points the output ramps instead of stepping.
- You wire the network by hand with `Circuit` methods. It does not translate
  Python source automatically.
- The toggle demo leaves out the spring animation from the original tutorial.
- Values are computed in 32-bit floats.

## Credit

The idea and the two primitives come from Handwired by Cheng Lou
(<https://github.com/chenglou/handwired>). This repository is an independent
Python reimplementation and shares no code with it.

## License

MIT. See [LICENSE](LICENSE).

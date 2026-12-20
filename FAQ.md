# FAQ and Troubleshooting

## Install problems

**`pip install tensednet` starts compiling and fails.**
There's no prebuilt wheel for your platform, so pip is building from source. You need a C++17 compiler, see [Installation](Installation). Check the [wheel table](Installation) to see what's covered.

**`ModuleNotFoundError: No module named 'tensednet._core'`**
The C++ part isn't built, or Python is importing the source folder instead of the installed package. Two usual causes:
- You're running Python from inside a clone of the repo without installing it. Run `pip install -e .` first.
- You used `python -m pytest` from the repo root after a plain `pip install .`. Use `pip install -e ".[test]"` or just `pytest`.

**Does it work on free-threaded Python (3.13t, 3.14t)?**
No wheels are published for those and it isn't supported. The core isn't thread safe.

## Errors you might see

**`RuntimeError: backward() only works on a scalar loss, got (2)`**
`backward()` needs a one element tensor. Reduce first: `loss = out.sum()` or `out.mean()`.

**`RuntimeError: backward() on a tensor that doesn't require grad, nothing to do here`**
Nothing in the computation was created with `requires_grad=True`, so there's nothing to differentiate.

**`RuntimeError: Shapes can't be broadcasted, they just don't get along`**
Same rules as NumPy: shapes are compared from the last dim backwards, and each pair must be equal or 1. `(2, 3) + (3, 2)` fails, `(2, 3) + (3,)` works.

**`RuntimeError: Shape mismatch for matmul: (2, 3) vs (2, 3)`**
For `A @ B` the last dim of `A` must equal the second to last dim of `B`.

**`RuntimeError: matmul needs atleast 2d tensors, got (3) n (3)`**
`@` needs 2 or more dims. For a vector, reshape it to `(1, 3)` when you build it, like `tn.Tensor([[1, 2, 3]])`.

**`ValueError: pred (2, 1) and target (2,) don't match`**
`mse_loss` refuses to broadcast, because a silently wrong loss is worse than an error. Make the shapes match.

## Training problems

**`w.grad` is `None`.**
Either `w` wasn't created with `requires_grad=True`, or you haven't called `backward()` yet. `zero_grad()` also sets it back to `None`.

**My loss isn't going down.**
Check these in order: did you call `opt.zero_grad()` every iteration, is `lr` sensible (too big makes the loss explode, try `0.1`, `0.01`, `0.001`), and did you pass `model.parameters()` to the optimizer.

**My gradients keep growing.**
Gradients accumulate on purpose. Call `opt.zero_grad()` (or `model.zero_grad()`) before each `backward()`.

## Design questions

**Why is `t.data` a copy?**
So you can't accidentally change a tensor through a NumPy array, behind the autograd's back. To change values in place, use `t.add_(delta, alpha)`.

**Why float32 only?**
One dtype keeps the first version simple. NumPy float64 arrays and Python ints are converted on the way in.

**Why do I get different random numbers than someone on another OS?**
`rand` uses C's `rand()`, which differs between platforms. Same seed, same machine gives repeatable results.

**Is there GPU support?**
Not yet, it's CPU only. See the [Roadmap](Roadmap).

## Still stuck?

Open an [issue](https://github.com/tensednet/tensednet/issues) with your OS, Python version, `tensednet.__version__` and the full error.

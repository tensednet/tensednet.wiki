# API Reference

Everything in v0.1.0. All numbers are float32 and everything runs on the CPU.

```python
import tensednet as tn
from tensednet import nn, optim
```

## `tn.Tensor`

### Creating

| | |
|---|---|
| `tn.Tensor(data, requires_grad=False)` | Build from a list or NumPy array. Anything you pass gets converted to float32. |
| `tn.Tensor.zeros(shape, requires_grad=False)` | All zeros. `shape` is a list like `[2, 3]`. |
| `tn.Tensor.ones(shape, requires_grad=False)` | All ones. |
| `tn.Tensor.rand(shape, requires_grad=False)` | Uniform random in `[0, 1)`. |
| `tn.manual_seed(seed)` | Seeds the random generator behind `rand`, for repeatable runs. |

The generator is C's `rand()`, so the same seed gives different numbers on different operating systems.

### Attributes

| | |
|---|---|
| `t.shape` | Tuple of ints, like `(2, 3)`. |
| `t.ndim` | Number of dimensions. |
| `t.requires_grad` | `bool`, can be read and set. |
| `t.data` | The values as a NumPy array. It's a **copy**, so editing it doesn't change the tensor. |
| `t.grad` | The gradient as a NumPy array (also a copy), or `None` if there isn't one yet. |

### Methods

| | |
|---|---|
| `t.numel()` | Total number of elements. |
| `t.item()` | The value of a one element tensor as a Python float. |
| `t.relu()` | `max(0, x)`, element wise. |
| `t.sum()` | Sum of all elements, as a scalar (0 dim) tensor. |
| `t.mean()` | Mean of all elements, as a scalar (0 dim) tensor. |
| `t.matmul(other)` | Matrix multiplication, same as `t @ other`. |
| `t.add_(delta, alpha=1.0)` | In place: `t += alpha * delta`. `delta` is an array with the same number of elements. This is what SGD uses. |
| `t.backward()` | Compute gradients of this scalar with respect to every tensor that has `requires_grad=True`. |
| `t.zero_grad()` | Throw away this tensor's gradient (`grad` becomes `None`). |

### Operators

| | |
|---|---|
| `a + b`, `a - b`, `a * b` | Element wise, with NumPy style broadcasting. `*` is **not** matrix multiplication. |
| `a @ b` | Matrix multiplication. Needs 2 or more dims. Dims before the last two are batch dims and get broadcasted. |

All of these are tracked by autograd when either input has `requires_grad=True`.

## `tn.nn`

### `nn.Module`

The base class for models and layers.

| | |
|---|---|
| `forward(*args)` | Override this. |
| `module(x)` | Calls `forward(x)`. |
| `parameters()` | A list of every tensor with `requires_grad=True` found on the module, including inside child modules and lists/tuples. |
| `zero_grad()` | Calls `zero_grad()` on every parameter. |

### Layers

| | |
|---|---|
| `nn.Linear(in_features, out_features, bias=True)` | `x @ weight + bias`. Input shape `(N, in_features)`. `weight` has shape `(in_features, out_features)` and starts uniform in `[-1/sqrt(in), 1/sqrt(in)]`. `bias` has shape `(out_features,)`, starts at zero, and is `None` if `bias=False`. |
| `nn.ReLU()` | `max(0, x)`. No parameters. |
| `nn.Sequential(*layers)` | Runs the layers in order. They're stored in `.layers`. |

### Loss

| | |
|---|---|
| `nn.mse_loss(pred, target)` | Mean of `(pred - target)²`, as a scalar tensor. Raises `ValueError` if the shapes differ. |

## `tn.optim`

| | |
|---|---|
| `optim.SGD(params, lr=0.01)` | Plain stochastic gradient descent: `w -= lr * grad`. No momentum or weight decay yet. |
| `opt.step()` | Update every parameter that has a gradient. |
| `opt.zero_grad()` | Clear every parameter's gradient. |

## Errors

| Error | When |
|---|---|
| `RuntimeError` | Shapes can't be broadcasted, `matmul` shapes don't line up or a tensor has fewer than 2 dims, `backward()` on a non scalar or on a tensor without `requires_grad`, `item()` on more than one element. |
| `ValueError` | `mse_loss` shape mismatch, `add_` given the wrong number of values. |

The exact messages are in the [FAQ](FAQ).

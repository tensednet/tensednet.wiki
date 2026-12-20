# TensedNet

A deep learning framework written from scratch in C++, usable from Python through pybind11. Currently at **v0.1.0**: small, honest, and it trains.

```bash
pip install tensednet
```

```python
import tensednet as tn

w = tn.Tensor([2.0], requires_grad=True)
loss = (w * w).sum()      # w^2
loss.backward()
print(w.grad)             # [4.]  because d(w^2)/dw = 2w
```

## Where to go

| Page | What's in it |
|---|---|
| [Installation](Installation) | pip, source builds, conda, platform support |
| [Getting Started](Getting-Started) | from your first tensor to a trained network, step by step |
| [API Reference](API-Reference) | every class, function and argument |
| [How It Works](How-It-Works) | what happens inside the C++ when you call `backward()` |
| [Contributing](Contributing) | dev setup, adding an op, tests, releasing |
| [FAQ](FAQ) | errors you will probably meet, and what they mean |
| [Roadmap](Roadmap) | what's next |

## Links

- Code: [github.com/tensednet/tensednet](https://github.com/tensednet/tensednet)
- Package: [pypi.org/project/tensednet](https://pypi.org/project/tensednet/)
- Blog: [Chain Rule Goes Brrr](https://vintellx.com/blog/autograd-math) and [My Tensors Never Died](https://vintellx.com/blog/shared-ptr-leak)
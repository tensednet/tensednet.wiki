# Roadmap

Where TensedNet might go next. This is a to-do list, not a promise, and the order will change. One thing at a time.

## Next up (v0.2.0 ideas)

- **More ops:** `reshape`, `transpose`, `exp`, `log`, `sqrt`, division and `**`
- **Softmax and cross-entropy**, so classification works properly
- **Adam** (and momentum for SGD)
- **`no_grad`**, so inference doesn't build a graph
- **Sigmoid and tanh** activations

## Later

- Views and slicing (the strides and offset fields are already there)
- A faster `matmul` (blocking, SIMD, threads)
- More dtypes
- Convolutions
- Saving and loading models
- GPU support

## Housekeeping

- Add `__all__` to the `nn` modules, so `from tensednet.nn import *` stops leaking helper names like `math`
- Python version classifiers on PyPI
- A test that checks the autograd graph really gets freed (the `weak_ptr` trick from the blog)
- Prebuilt wheels for Linux ARM

## Done

- **v0.1.0:** tensor, broadcasting, matmul, autograd, `Linear`, `ReLU`, `Sequential`, `mse_loss`, `SGD`, wheels for Linux, macOS and Windows

Got an idea or want to pick something up? Open an [issue](https://github.com/tensednet/tensednet/issues).

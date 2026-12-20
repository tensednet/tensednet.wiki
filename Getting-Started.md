# Getting Started

We'll go from "what's a tensor" to a trained network, one small step at a time. Every snippet runs as written. Do `pip install tensednet` first, and run them in order, since later snippets reuse the imports below.

```python
import tensednet as tn
from tensednet import nn, optim
```

## 1. Tensors

A `Tensor` is an n-dimensional array of float32 numbers. Make one from a list or a NumPy array:

```python
a = tn.Tensor([[1, 2, 3], [4, 5, 6]])

print(a.shape)    # (2, 3)
print(a.data)     # a numpy copy of the numbers
```

Or use the helpers: `tn.Tensor.zeros([2, 3])`, `tn.Tensor.ones([2, 3])` and `tn.Tensor.rand([2, 3])`.

## 2. Math

```python
x = tn.Tensor([[1.0, 2.0], [3.0, 4.0]])
y = tn.Tensor([[10.0, 20.0], [30.0, 40.0]])

print((x + y).data)   # element wise
print((x * y).data)   # element wise, NOT matrix multiplication
print((x @ y).data)   # matrix multiplication
```

Shapes get broadcasted like NumPy, which is how a bias gets added to a whole batch in one go.

## 3. Your first gradient

Say `L = w²`. Calculus tells us `dL/dw = 2w`, so at `w = 3` the gradient should be 6. Let's make tensednet do it:

```python
w = tn.Tensor([3.0], requires_grad=True)

loss = (w * w).sum()
loss.backward()

print(w.grad)   # [6.]
```

`requires_grad=True` tells the tensor to remember how it's used. `backward()` then walks the recorded operations in reverse and fills in `w.grad`. No derivative written by hand. (Curious how? [How It Works](How-It-Works).)

## 4. A neuron, trained by hand

One neuron: `pred = relu(x @ W + b)`, with a squared error loss against a target `y`.

```python
x = tn.Tensor([[1, 2]])
W = tn.Tensor([[0.5], [1.0]], requires_grad=True)
b = tn.Tensor([0.5], requires_grad=True)
y = tn.Tensor([[1]])

pred = (x @ W + b).relu()
diff = pred - y
loss = (diff * diff).mean()
loss.backward()

print(loss.item())    # 4.0
print(W.grad)         # [[4.] [8.]]
print(b.grad)         # [4.]
```

Now take one step against the gradient. `add_(delta, alpha)` does `tensor += alpha * delta` in place:

```python
W.add_(W.grad, -0.1)
b.add_(b.grad, -0.1)

diff = (x @ W + b).relu() - y
print((diff * diff).mean().item())   # 0.16, down from 4.0
```

That's gradient descent. The rest of this page is just doing it at scale.

## 5. Layers

Writing `x @ W + b` every time gets old, so `nn.Linear` does it for you and keeps track of its own weights:

```python
model = nn.Sequential(
    nn.Linear(2, 16),
    nn.ReLU(),
    nn.Linear(16, 1),
)

out = model(tn.Tensor.rand([5, 2]))
print(out.shape)                 # (5, 1)
print(len(model.parameters()))   # 4: a weight and a bias for each Linear
```

## 6. Training a network

XOR is the classic test: a single neuron can't learn it, but one hidden layer can.

```python
tn.manual_seed(42)

x = tn.Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
y = tn.Tensor([[0], [1], [1], [0]])

model = nn.Sequential(nn.Linear(2, 16), nn.ReLU(), nn.Linear(16, 1))
opt = optim.SGD(model.parameters(), lr=0.1)

for epoch in range(2000):
    loss = nn.mse_loss(model(x), y)   # 1. forward
    opt.zero_grad()                   # 2. clear old gradients
    loss.backward()                   # 3. backward
    opt.step()                        # 4. update the weights

    if epoch % 400 == 0:
        print(f"epoch {epoch:4d}  loss {loss.item():.6f}")

print(model(x).data.round(2).ravel())   # [0. 1. 1. 0.]
```

Those four lines inside the loop are the heart of nearly every training loop you'll ever write. Step 2 matters: gradients accumulate, so without `zero_grad()` they pile up from every earlier iteration.

## 7. Your own model

Subclass `nn.Module`, store layers on `self`, write `forward`:

```python
class TwoLayer(nn.Module):
    def __init__(self):
        self.fc1 = nn.Linear(2, 8)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        return self.fc2(self.fc1(x).relu())

model = TwoLayer()
print(len(model.parameters()))   # 4
```

`parameters()` finds every layer you stored, even inside lists.

## What next

- Look up any function in the [API Reference](API-Reference).
- Run the two scripts in [`examples/`](https://github.com/tensednet/tensednet/tree/master/examples).
- Hit an error? The [FAQ](FAQ) has the common ones.

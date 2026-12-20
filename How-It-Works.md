# How It Works

What actually happens inside when you write `loss.backward()`. This page is the map. The long version, with the math derived from scratch, is in the blog: [Chain Rule Goes Brrr: How Autograd Works in TensedNet](https://vintellx.com/blog/autograd-math).

## The big picture

```text
Python                  you write:   model(x), loss.backward(), opt.step()
  tensednet/nn, optim                Module, Linear, SGD ...  (plain python)
        |
pybind11 bindings                    core/bindings/bindings.cpp
        |
C++ core                             core/src/tensor.cpp
  Tensor  ->  TensorImpl  ->  Storage
```

The C++ core does all the number crunching and autograd. The Python side is thin on purpose: layers are just classes that hold tensors and call tensor operations.

## The three layers of a tensor

**`Storage`** is a block of floats, owned through a `shared_ptr`. Values and gradients both live in one.

**`TensorImpl`** is the real tensor. It holds:

| Field | What it is |
|---|---|
| `storage` | the values |
| `shape`, `strides`, `offset` | how to read them (everything is contiguous for now, strides and offset are groundwork for views) |
| `requires_grad` | do we track this one |
| `grad_storage` | the gradient, created the first time something sends one |
| `parents` | the tensors this one was computed from |
| `backward_fn` | a lambda that pushes this tensor's gradient to its parents |

**`Tensor`** is a thin handle holding a `shared_ptr<TensorImpl>`. Copying a `Tensor` is cheap and shares the same data.

## The graph builds itself

There's no separate graph object. Every operation does three things:

1. Computes the output values (the forward pass).
2. If any input has `requires_grad`, marks the output as requiring grad too.
3. Stores `parents` and a `backward_fn` on the output.

So `loss = ((x @ w) + b).relu().mean()` leaves behind a chain of `TensorImpl`s, each pointing at its parents. The tensors **are** the graph.

`+`, `-` and `*` share one helper (`binary_op`) that takes the operation and its two local derivatives, and handles broadcasting. `matmul` has its own backward rule (`dA = G Bᵀ`, `dB = Aᵀ G`).

## backward()

1. Check that the tensor is a scalar and requires grad.
2. Walk the graph with a depth first search and put the nodes in **topological order**: every node comes after all of its parents. This guarantees a node has received gradients from *all* its children before it passes anything on.
3. Wipe the gradients of in-between nodes (so calling `backward()` twice doesn't double count). Leaf tensors like weights keep theirs, that's what `zero_grad()` is for.
4. Set the loss gradient to 1.
5. Go through the list in reverse and call each `backward_fn`.

Each `backward_fn` multiplies the incoming gradient by its local derivative and **adds** the result into its parents' `grad_storage` (`+=`, never `=`). Adding is what makes a tensor used in two places get both contributions, and what sums gradients over broadcasted dimensions.

## Memory: who owns whom

A node owns its parents through `shared_ptr`, so the whole graph stays alive as long as the loss tensor does, and is freed when it goes out of scope.

The `backward_fn` lambda lives *inside* its node, so it must not hold a `shared_ptr` to that node, or the node would keep itself alive forever. It captures a raw pointer to its own output instead, which is safe because the lambda can't outlive the node that stores it. This was a real bug in development, the story is in the blog: [My Tensors Never Died](https://vintellx.com/blog/shared-ptr-leak).

## The Python side

- **Bindings** (`core/bindings/bindings.cpp`) expose `Tensor` to Python, convert NumPy arrays in and out (copying, so there's no shared mutable state), and turn C++ exceptions into Python ones.
- **`nn.Module`** finds parameters by looking through `vars(self)`, recursing into child modules and lists.
- **`nn.Linear`** is `x @ weight + bias`, and `Sequential` just loops over its layers.
- **`optim.SGD`** reads each parameter's `.grad` and calls `p.add_(grad, -lr)`. That update isn't recorded in the graph.

## Current limits

Gradients are plain float buffers, not tensors, so there are no second derivatives. The depth first search is recursive, so an absurdly deep graph could overflow the stack. The core isn't thread safe. See the [Roadmap](Roadmap).

# Contributing

Bug reports, ideas and pull requests are all welcome. This page is how to get set up and how the project is put together.

## Dev setup

```bash
git clone https://github.com/tensednet/tensednet.git
cd tensednet
pip install -e ".[test]"
pytest
```

You need a C++17 compiler, see [Installation](Installation). After changing any C++ file, run the `pip install -e` line again to recompile.

## Where things live

```text
core/include/tensednet/   tensor.h, tensor_impl.h
core/src/tensor.cpp       tensor, ops, autograd
core/bindings/            pybind11 glue (what python sees)
tensednet/nn, optim       the python layers
tests/test_tensor.py      pytest
examples/                 runnable scripts
docs/usage.md             the usage guide
```

New to the code? Read [How It Works](How-It-Works) first.

## Adding an op

Say you want `exp`. Every op follows the same recipe:

1. **Declare it** in `tensor.h`.
2. **Implement it** in `tensor.cpp`:
   - compute the output values (forward),
   - if an input requires grad, set `parents` and `backward_fn` on the output,
   - inside `backward_fn`, multiply the incoming gradient by the local derivative and add it into the parents with `accumulate_grad`.
3. **Bind it** in `bindings.cpp`.
4. **Test it** by adding a case to `test_binary_ops` (or a new test) in `tests/test_tensor.py`. The tests compare your gradients to numerical ones (nudge each input a little, see how the output moves), so a wrong derivative gets caught.
5. **Document it** in the [API Reference](API-Reference) and `CHANGELOG.md`.

One rule that matters a lot: **a `backward_fn` must never capture a `shared_ptr` to its own output.** The lambda is stored inside that output, so it would keep itself alive forever and leak the whole graph. Capture the raw pointer (`TensorImpl* o = out.impl.get();`) like the existing ops do. The full story is in the blog: [My Tensors Never Died](https://vintellx.com/blog/shared-ptr-leak).

## Checking for memory bugs (Linux)

Build with AddressSanitizer and UndefinedBehaviorSanitizer, then run the tests:

```bash
CFLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer -g -O1" \
LDFLAGS="-fsanitize=address,undefined" \
python setup.py build_ext -i

LD_PRELOAD="$(gcc -print-file-name=libasan.so) $(gcc -print-file-name=libstdc++.so.6)" \
ASAN_OPTIONS=detect_leaks=0 PYTHONPATH=. python -m pytest tests
```

Both preloads are needed, otherwise ASan can't see C++ exceptions. `detect_leaks=0` is because Python itself reports noise at exit. To check that a graph really gets freed, keep a `weak_ptr` to the loss and see that it expires once the loss goes out of scope.

## Style

- Casual comments are welcome, jokes in moderation.
- Commit messages look like `feat: ...`, `fix: ...`, `docs: ...`, `build: ...`, `ci: ...`.
- Small focused commits beat one giant one.
- Run `pytest` before pushing, and add a test for anything new.

## Releasing

Maintainer notes:

1. Bump the version in **both** `pyproject.toml` and `tensednet/__init__.py`.
2. Add an entry to `CHANGELOG.md`.
3. Merge to `master`.
4. Dry run: GitHub **Actions → Release → Run workflow**. It builds and tests every wheel and skips publishing.
5. When it's green, create a GitHub release with a new tag like `v0.2.0`. That runs the workflow again, and the publish job uploads to PyPI after approval of the `pypi` environment.

PyPI never lets you re-upload a version. If a release is broken, yank it and ship the next patch version.

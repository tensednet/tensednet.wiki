# Installation

## The easy way

```bash
pip install tensednet
```

Check that it worked:

```bash
python -c "import tensednet; print(tensednet.__version__)"
```

Upgrade later with `pip install -U tensednet`. NumPy gets installed automatically.

## Where prebuilt wheels exist

| OS | Architectures | Python |
|---|---|---|
| Linux (glibc) | x86_64 | 3.9 to 3.15 |
| macOS | Intel, Apple Silicon | 3.9 to 3.15 |
| Windows | 64 bit | 3.9 to 3.15 |

Not covered by wheels: Linux on ARM (aarch64), Alpine/musl Linux, 32 bit Windows and free-threaded Python (the `3.13t`, `3.14t` style builds). On those, pip falls back to building from source, which works if you have a compiler (next section), but nobody has tested it there. Free-threaded builds in particular are unsupported, because the C++ core isn't thread safe.

## Building from source

You need Python 3.9+ and a C++17 compiler.

| OS | Compiler |
|---|---|
| Linux | `sudo apt install build-essential` (or your distro's version) |
| macOS | `xcode-select --install` |
| Windows | Visual Studio Build Tools, with the "Desktop development with C++" workload |

```bash
git clone https://github.com/tensednet/tensednet.git
cd tensednet
pip install .
```

For development, use an editable install and run the tests:

```bash
pip install -e ".[test]"
pytest
```

After editing any C++ file, run the `pip install -e` line again to recompile.

## Using conda

tensednet isn't on conda-forge, so make a conda env and use pip inside it:

```bash
conda create -n tensednet python=3.11 -y
conda activate tensednet
pip install tensednet
```

If pip ends up building from source, get a compiler into the env first:

```bash
conda install -c conda-forge cxx-compiler -y
```

## Something broke?

See the [FAQ](FAQ). The usual suspects: a missing compiler, or running Python from inside the source folder before building.

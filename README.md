# FDSUR

This repository contains an anonymous reference implementation of FDSUR, a surrogate-assisted evolutionary method for federated many-task black-box optimization.

The algorithmic core includes:

- local DACE and RBF-kernel Gaussian process surrogates
- equal-weight LCB scoring for candidate selection
- staged local search using a genetic algorithm and L-BFGS-B
- server-side crossover and mutation of client incumbents

## Package Layout

- `fdsur/client.py`: local surrogate training, search, and candidate selection.
- `fdsur/server.py`: synchronous aggregation and evolutionary offspring generation.
- `fdsur/utils.py`: communication actions and versioned data packages.
- `fdsur/framework.py`: minimal in-process interfaces for the algorithm core.
- `examples/minimal_demo.py`: a synchronous example with shifted Sphere tasks.

## Installation

Use Python 3.12 and install the dependencies:

```bash
pip install -r requirements.txt
```

## Minimal Example

Run the demo from the repository root:

```bash
python examples/minimal_demo.py
```

The demo runs three synthetic clients with synchronous in-process communication and prints each client's evaluation count and best objective value.

## Notes

This standalone release focuses on the algorithmic core. The demo illustrates the decision loop; full paper experiments are maintained separately.

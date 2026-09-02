# Andes Documentation

This directory contains the source files for the Andes documentation, built with MkDocs.

## Quick Start

```bash
pip install mkdocs mkdocs-cinder
mkdocs serve
```

Then open http://127.0.0.1:8000.

## Building

### User Documentation (MkDocs)

```bash
mkdocs build       # Generate site in site/
mkdocs serve       # Live preview at localhost:8000
mkdocs gh-deploy   # Deploy to GitHub Pages
```

### API Documentation (Doxygen)

```bash
doxygen Doxyfile
```

Generates API docs in `doxygen_output/html/`. The MkDocs hook copies these into the site automatically.

## Structure

```
docs/
├── index.md                    # Home page
├── getting-started/
│   ├── installation.md         # Build instructions
│   └── quickstart.md           # Step-by-step first flow
├── concepts/
│   ├── flow-system.md          # Operations, fusion, data flow
│   ├── writing-functors.md     # Device functor signatures and return types
│   ├── architecture.md         # Executor rounds, queues, scheduling
│   ├── task-execution.md       # Blocks, tiles, parallelism
│   ├── futures.md              # Async result coordination
│   ├── device-flows.md         # Device-side flow construction
│   ├── wave-frontier.md        # Self-relaunching wave / frontier ops
│   ├── stats.md                # Performance measurement
│   ├── occupancy.md            # Occupancy report + .smem<N>() lever
│   ├── debugging.md            # Assertions and cuda-gdb
│   └── memory-safety.md        # Poison / leak-tracker debug modes
├── api/
│   ├── overview.md             # API summary
│   └── operators.md            # All flow operators
├── autotuning.md               # Block size autotuner guide
└── examples/
    └── index.md                # Example gallery
```

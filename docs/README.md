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
│   ├── architecture.md         # Executor rounds, queues, scheduling
│   ├── task-execution.md       # Blocks, tiles, parallelism
│   ├── futures.md              # Async result coordination
│   ├── device-flows.md         # Device-side flow construction
│   ├── stats.md                # Performance measurement
│   └── debugging.md            # Assertions and cuda-gdb
├── api/
│   ├── overview.md             # API summary
│   └── operators.md            # All flow operators
├── autotuning.md               # Block size autotuner guide
├── examples/
│   ├── basic.md                # Introductory examples
│   └── advanced.md             # Subflows, while loops, nesting
└── contributing.md
```

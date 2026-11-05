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
├── getting-started/            # installation.md, quickstart.md
├── concepts/                   # flow system, functors, architecture, task execution,
│                               # futures, device flows, wave & frontier, stats,
│                               # occupancy, debugging, memory safety
├── api/                        # overview.md, operators.md
├── reference/configuration.md  # CMake options, macros, environment variables
├── autotuning.md               # .submit_autotune() guide
├── examples/index.md           # pointer to examples/README.md
├── ANDES_AI_GUIDE.md           # condensed guide for code assistants (not published)
├── hooks.py                    # MkDocs hook that copies the Doxygen output
└── overrides/                  # theme overrides
```

The navigation is defined in `mkdocs.yml` at the repository root.

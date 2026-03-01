# Andes Documentation

This directory contains the source files for the Andes documentation, built with MkDocs.

## Setup

Install MkDocs and dependencies:

```bash
pip install mkdocs mkdocs-cinder
```

## Building Documentation

### Build API Documentation (Doxygen)

```bash
doxygen Doxyfile
```

This generates API documentation in `doxygen_output/html/`.

### Build User Documentation (MkDocs)

```bash
mkdocs build
```

This generates the full documentation site in `site/`, including links to the Doxygen API docs.

### Serve Documentation Locally

```bash
mkdocs serve
```

Then open http://127.0.0.1:8000 in your browser.

## Documentation Structure

```
docs/
├── index.md                    # Home page
├── getting-started/
│   ├── installation.md
│   └── quickstart.md
├── concepts/
│   ├── flow-system.md
│   ├── task-execution.md
│   └── futures.md
├── api/
│   ├── overview.md
│   └── operators.md
├── examples/
│   ├── basic.md
│   └── advanced.md
└── contributing.md
```

## Workflow

1. Write/edit markdown files in `docs/`
2. Run `doxygen Doxyfile` to generate API docs
3. Run `mkdocs serve` to preview changes
4. Run `mkdocs build` to generate final site
5. The MkDocs hook automatically copies Doxygen output to the site

## Deployment

To deploy to GitHub Pages:

```bash
mkdocs gh-deploy
```

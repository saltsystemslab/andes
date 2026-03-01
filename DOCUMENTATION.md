# Andes Documentation Guide

This guide explains how to build the andes documentation using Doxygen.

## Building Documentation

### Prerequisites
- Doxygen (install via `brew install doxygen` on macOS or `apt-get install doxygen` on Linux)
- Graphviz for diagrams (optional but recommended): `brew install graphviz` or `apt-get install graphviz`

### Build Steps

1. Configure CMake with documentation enabled:
```bash
mkdir build && cd build
cmake .. -DBUILD_DOCS=ON
```

2. Build the documentation:
```bash
make docs
```

3. View the documentation:
```bash
open ../docs/html/index.html  # macOS
xdg-open ../docs/html/index.html  # Linux
```

Alternatively, you can build documentation directly without CMake:
```bash
doxygen Doxyfile
```

## Output Structure

Generated documentation will be in `docs/html/`:
- `index.html` - Main page (from README.md)
- `annotated.html` - Class/struct list
- `files.html` - File list
- `namespaces.html` - Namespace list
- `examples.html` - Example code from demos/

## Continuous Integration

To ensure documentation stays up-to-date, consider adding to CI:

```bash
# In your CI script
cmake .. -DBUILD_DOCS=ON
make docs
# Check for warnings
if grep -q "warning" doxygen.log; then
    echo "Documentation has warnings"
    exit 1
fi
```

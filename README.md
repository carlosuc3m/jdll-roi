# jdll-roi

Python reader for the `.jroi` annotation indices written by [JDLL](https://github.com/bioimage-io/JDLL). It memory-maps horizontal pixel runs and their row index. A requested patch allocates only its own label array. Annotations can span Z planes, have holes, or overlap other instances.

```python
from pathlib import Path
from jdll_roi import open_index

index = open_index(Path("labels.jroi"))
patch = index.read((slice(32, 96), slice(128, 192)))  # Y, X for a 2D image
instance = index.read((slice(32, 96), slice(128, 192)), only=1)
```

Coordinates follow NumPy conventions: YX or ZYX with exclusive upper bounds. Use `check_exclusive()` before painting labels for an exclusive-instance workflow. Use `patch_memberships()` to retrieve all 2D instance memberships when an overlap matters.

The Java host resolves and decodes the original XML or GeoJSON, then writes the versioned index. Training workflows choose their splits, classes and sampling policy. Tests include 2D and 3D files created by the Java writer; their generator is in `tests/fixtures/GenerateFixtures.java`.

Install the checkout with `python -m pip install .`. To run the reader tests, install `.[test]` and run `python -m pytest`.

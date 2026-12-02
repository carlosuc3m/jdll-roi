"""Measured XY/ZYX spacing in micrometres. Unspecified spacing stays unknown."""

import json
from pathlib import Path
from xml.etree import ElementTree

import numpy as np


_UNITS = {"µm": 1., "um": 1., "micron": 1., "microns": 1., "micrometer": 1., "micrometre": 1.,
          "nm": 1e-3, "mm": 1000., "cm": 10000., "m": 1e6, "inch": 25400., "in": 25400.,
          "pm": 1e-6, "å": 1e-4}


def _um(value, unit):
    factor = _UNITS.get(str(unit).strip().lower().replace("μ", "µ"))
    if value is None or factor is None:
        return None
    try:
        length = float(value) * factor
    except (ValueError, TypeError):
        return None
    return length if np.isfinite(length) and length > 0 else None


def measured_spacing(path, *, read_tiff=None):
    """Return ZYX measurements, allowing a 2D image to supply XY alone."""
    path = Path(path)
    if not path.is_file():
        return (None,) * 3
    for candidate in (path.with_suffix(".json"), Path(f"{path}.json")):
        if candidate.is_file():
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("spacing") and payload.get("unit"):
                v = tuple(_um(s, payload["unit"]) for s in payload["spacing"])
                if len(v) in (2, 3):
                    return ((None,) + v) if len(v) == 2 else v
    if read_tiff is not None:
        return read_tiff(path)
    from tifffile import TiffFile
    with path.open("rb") as stream:
        magic = stream.read(4)
    if magic not in (b"II*\x00",b"MM\x00*",b"II+\x00",b"MM\x00+"):
        return (None,) * 3
    with TiffFile(path) as tif:
        return tiff_spacing(tif)


def tiff_spacing(tif):
    if tif.ome_metadata:
        pixels = ElementTree.fromstring(tif.ome_metadata).find(".//{*}Pixels")
        if pixels is not None:
            # OME Length uses micrometres if PhysicalSize{axis}Unit is omitted.
            return tuple(_um(pixels.get(f"PhysicalSize{a}"), pixels.get(f"PhysicalSize{a}Unit", "µm"))
                         for a in "ZYX")
    ij = tif.imagej_metadata or {}
    unit_tag = tif.pages[0].tags.get("ResolutionUnit")
    unit = ij.get("unit") or ({2: "inch", 3: "cm"}.get(int(unit_tag.value)) if unit_tag else None)
    xy = []
    for axis in "YX":
        tag = tif.pages[0].tags.get(f"{axis}Resolution")
        xy.append(_um(tag.value[1] / tag.value[0], unit) if tag and tag.value[0] else None)
    return (_um(ij.get("spacing"), ij.get("unit")), *xy)


def calibration_summary(measurements, factors):
    axes = {}
    effective = {}
    for i, axis in enumerate("zyx"):
        known = [v[i] for v in measurements.values() if v[i] is not None]
        if not known:
            continue
        axes[axis] = {f"p{q}": float(np.percentile(known, q)) for q in (10, 50, 90)}
        axes[axis]["sources"] = len(known)
        if len(known) == len(measurements):
            final = [v[i] / factors[key][i] for key, v in measurements.items()]
            if np.allclose(final, final[0], rtol=1e-5, atol=0):
                effective[axis] = float(np.median(final))
    return {"unit": "µm", "measured": axes, "effective": effective}

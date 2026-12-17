# Maker map reader and TTS integration

The reader accepts the existing maker's loose-file exports. It resolves
`models/<name>/...` paths relative to the exported JSON, identifies zones from
existing filenames/navigation, and passes absolute paths to CamIO in memory.
The maker and map JSON schema are unchanged.

## Compatibility

- Standard maker exports retain byte-identical JSON during narration generation
  and folder relocation. Empty maker descriptions disable their placeholder.
- Legacy models retain their loading behavior, including different template and
  mask dimensions; an explicit reader preflight still validates images strictly.
- Existing legacy description recordings remain available without description text.
- Both runtime and offline TTS reuse usable recordings. `--force` explicitly
  regenerates narration through the offline CLI.
- Runtime updates playback paths in memory after successful synthesis and reuses
  generated clips on later launches, including when runtime synthesis is disabled.
- Legacy overviews use their distinct generated `map_description.wav`, rather than
  accidentally adopting a hotspot recording with a shared original filename.
- Ambiguous generated destinations are rejected by the reader. Runtime skips
  colliding replacements without overwriting or reusing another zone's recording;
  independent clips can still be generated.

No map migration is required. Existing model files, images and recordings were
not changed. New local maps, generated audio, voice models, test-copy folders,
Python environments and unrelated macOS configuration changes are excluded.

## Validation

Run `python -m pytest -q tests/test_maker_reader.py` with Node.js and a
sibling checkout named `simple-camio-map-editor` for a direct comparison
with the editor exporter and rasterizer. The remaining reader tests use
temporary maps.

Use `python -m src.map_reader --input1 models/SolarSystem/SolarSystem.json --allow-missing-audio`
before generation and omit the flag after copying audio. The strict
preflight checks exact RGB mask coverage and equal image dimensions.
Heart and UkraineMap contain additional mask colors. The application keeps
these legacy maps loadable.

CnapMap has two photo and mask pairs. The model uses `Black_Map(First).png`
with `CnapColor(First).png`. For the older map on a sheet with lettering, set
`template_image` to `Black_Map.png` and `filename` to `NewCnapColor.png`.
Do not mix the pairs: the mask is read at template pixel coordinates.


## Web CamIO and SIM interoperability

The package adapter is separate from loose JSON resolution. See the
[package contract](../README.md#supported-inputs) and
[device checklist](../RASPBERRY_PI_DAEMON.md#web-camio-and-sim-on-pi-4).
Run `python -m pytest -q tests/test_web_camio.py` for synthetic fixtures.

For an independent sample, export a floor with the [SIM web client](https://sim.acad.ucsc.edu/).
Keep the original ZIP and compare it with the inner `camio_assets.camio`.
Run preflight on both and compare zone counts, titles, decoded mask pixels
and template dimensions. Exercise one archive from a different directory
and repeat with the cache disabled. A successful structural check does not
establish print alignment or SIFT tracking quality.

### Development validation

A Chromium harness ran the public SIM client's `downloadMapAsImage` function
with JSZip 3.10.1 on a synthetic 80-room SVG. The 2208 × 2112 bundle passed
strict image preflight. Its decoded BGR mask and grayscale template matched
the previous reader byte for byte. No original partner floor plan was used.

On Linux x86-64, five alternating runs per revision using the same bundle,
two OpenCV threads and a new cache per process gave these medians. The second
read in each process reused the cache. These measurements cover `read_map`
with OpenCV already imported. They are not Pi performance estimates.

| Revision | First read | Cached read | Process peak RSS |
| --- | ---: | ---: | ---: |
| PR #11 merge b767d97 | 707.9 ms | 43.3 ms | 95.3 MiB |
| Stripe-based validation | 375.7 ms | 43.5 ms | 95.5 MiB |

Separate embedded WAV, MP3, OGG and FLAC samples decoded through pygame
(dummy audio) and pyglet (headless, silent) on this host. Codec availability
varies by target. Test original archives and physical output before deployment.

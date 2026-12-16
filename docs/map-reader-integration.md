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
Older CnapMap assets have different widths. Heart and UkraineMap contain
additional mask colors. The application keeps these legacy maps loadable.

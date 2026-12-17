"""Adapt Web CamIO packages and SIM bundles to native runtime models."""

import logging
from pathlib import Path
from tempfile import TemporaryDirectory

from src import web_cache
from src.web_archive import read_files, sound_path


class WebMap(dict):
    """Keep private image and runtime narration paths alive with the model."""

    def __init__(self, model, workspace):
        super().__init__(model)
        self._workspace = workspace

    def close(self):
        if self._workspace is not None:
            self._workspace.cleanup()


def _normalize_mask(image, colors):
    """Keep exact interiors. Treat outlines and thin blended edges as background."""
    import cv2 as cv
    import numpy as np

    palette = np.array(sorted(colors), dtype=np.uint32)
    unknown = np.zeros(image.shape[:2], dtype=np.uint8)
    for start in range(0, len(image), 128):
        stripe = image[start:start + 128]
        rgb = stripe[:, :, 2].astype(np.uint32)
        rgb = (rgb << 8) | stripe[:, :, 1]
        rgb = (rgb << 8) | stripe[:, :, 0]
        # Black outlines are not zones. Avoid guessing a nearby room by color.
        other = ~np.isin(rgb, palette) & (rgb != 0xffffff)
        unknown[start:start + len(stripe)] = other & (rgb != 0)
        stripe[other] = 255
    if cv.erode(unknown, np.ones((5, 5), np.uint8), borderValue=0).any():
        raise ValueError('Mask contains a large undeclared color region')


def _prepare_images(directory, colors):
    import cv2 as cv

    for name in ('colorMap.png', 'template.png'):
        path = str(directory / name)
        try:
            image = cv.imread(path, cv.IMREAD_UNCHANGED)
            if image is None or image.dtype.name != 'uint8':
                raise ValueError(f'Expected an 8-bit PNG: {name}')
            if image.ndim == 2:
                image = cv.cvtColor(image, cv.COLOR_GRAY2BGR)
            if image.shape[2] == 4:
                alpha = image[:, :, 3:4]
                if name == 'colorMap.png' and alpha.min() != 255:
                    raise ValueError('Expected an opaque PNG: colorMap.png')
                # SIM renders its template onto a transparent canvas. Composite
                # onto white paper in stripes to bound memory on the Pi.
                if name == 'template.png':
                    for start in range(0, len(image), 128):
                        rgb = image[start:start + 128, :, :3]
                        a = alpha[start:start + 128].astype('uint16')
                        rgb[:] = 255 - ((255 - rgb) * a + 127) // 255
                image = cv.cvtColor(image, cv.COLOR_BGRA2BGR)
                del alpha
            if name == 'colorMap.png':
                _normalize_mask(image, colors)
            if not cv.imwrite(path, image):
                raise ValueError(f'Cannot prepare {name}')
            del image
        except cv.error as error:
            raise ValueError(f'Cannot prepare {name}') from error


def _text(obj, key, default=''):
    value = obj.get(key, default)
    if not isinstance(value, str) or len(value) > 4096 or '\x00' in value:
        raise ValueError(f'Invalid Web CamIO text: {key}')
    value.encode('utf-8')  # reject unpaired JSON surrogate escapes before synthesis
    return value.strip()


def _convert(document, fallback_name):
    if not isinstance(document, dict) or not isinstance(document.get('metadata'), dict):
        raise ValueError('Expected Web CamIO metadata')
    zones = document.get('hotspots')
    if not isinstance(zones, list) or not 1 <= len(zones) <= 1000:
        raise ValueError('Expected 1–1000 Web CamIO hotspots')
    model = {
        'name': _text(document['metadata'], 'title') or fallback_name,
        'modelType': 'sift_2d_mediapipe',
        'filename': 'colorMap.png', 'template_image': 'template.png',
        'blipsound': 'MP3/quick_blip.wav', 'heartbeat': 'MP3/heartbeat.wav',
        'crickets': 'MP3/crickets.mp3', 'hotspots': [],
    }
    for index, zone in enumerate(zones, 1):
        title = _text(zone, 'title') if isinstance(zone, dict) else ''
        if not title:
            raise ValueError(f'Expected a title for hotspot {index}')
        if zone.get('color') in ([255, 255, 255], [0, 0, 0]):
            raise ValueError('White background and black out-of-bounds colors are reserved')
        zone_id = f'zone-{index}'
        hotspot = {'id': zone_id, 'textDescription': title,
                   'color': zone.get('color'), 'audioDescription': sound_path(zone, index)}
        detail = _text(zone, 'description')
        if detail:
            hotspot.update(detailText=detail, detailAudio=f'Audio/tts/{zone_id}-detail.wav')
        model['hotspots'].append(hotspot)
    return {'model': model}


def load(source, app_root):
    from src.map_reader import _zone_colors, resolve_model, validate_images

    def resolved(document, directory):
        return resolve_model(_convert(document, source.stem), directory / 'data.json',
                             app_root, exact_audio=True)

    bundle = source.suffix.casefold() == '.zip'
    with source.open('rb') as stream:
        cache = web_cache.location(stream, bundle)
        if cache:
            document = web_cache.cached(cache)
            if document:
                return WebMap(resolved(document, cache), None)
        try:
            workspace = TemporaryDirectory(prefix='simple-camio-', dir=cache.parent if cache else None)
        except OSError:
            cache = None
            workspace = TemporaryDirectory(prefix='simple-camio-')
        directory = Path(workspace.name)
        try:
            document = read_files(stream, directory, bundle)
            model = resolved(document, directory)
            _prepare_images(directory, _zone_colors(model))
            validate_images(model, strict=True)
            if cache:
                try:
                    web_cache.publish(directory, cache, document)
                except OSError as error:
                    logging.getLogger(__name__).warning('Using temporary map assets: %s', error)
                    return WebMap(model, workspace)
                workspace.cleanup()
                return WebMap(resolved(document, cache), None)
            return WebMap(model, workspace)
        except BaseException:
            workspace.cleanup()
            raise

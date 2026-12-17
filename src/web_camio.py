"""Read the text-only, exact-mask subset of Web CamIO packages."""

import json
from pathlib import Path
import stat
import struct
from tempfile import TemporaryDirectory
import zipfile
import zlib


_MIB = 1024 * 1024
_LIMITS = {'data.json': _MIB, 'template.png': 16 * _MIB, 'colorMap.png': 16 * _MIB}


class WebMap(dict):
    """Keep private image and runtime narration paths alive with the model."""

    def __init__(self, model, workspace):
        super().__init__(model)
        self._workspace = workspace

    def close(self):
        self._workspace.cleanup()


def _check_directory(stream):
    # Bound the central directory before ZipFile allocates one object per entry.
    # The three-file SIM export uses an ordinary, single-disk ZIP without a comment.
    size = stream.seek(0, 2)
    if not 22 <= size <= sum(_LIMITS.values()) + 65536:
        raise ValueError('Invalid .camio archive size')
    if size >= 42:
        stream.seek(-42, 2)
        if stream.read(4) == b'PK\x06\x07':
            raise ValueError('ZIP64 .camio archives are not supported')
    stream.seek(-22, 2)
    signature, disk, start, count, total, length, offset, comment = struct.unpack(
        '<4s4H2IH', stream.read(22))
    if (signature != b'PK\x05\x06' or disk or start or comment or count != total
            or total != len(_LIMITS) or length > 65536 or offset + length != size - 22):
        raise ValueError('Expected a simple .camio ZIP with data.json, template.png and colorMap.png')


def _read_files(source, directory):
    with source.open('rb') as stream:
        _check_directory(stream)
        with zipfile.ZipFile(stream) as archive:
            members = archive.infolist()
            if len(members) != len(_LIMITS) or {m.orig_filename for m in members} != set(_LIMITS):
                raise ValueError('Unexpected, duplicate or missing .camio archive member')
            for member in members:
                kind = stat.S_IFMT(member.external_attr >> 16)
                if (kind not in (0, stat.S_IFREG) or member.flag_bits & 1
                        or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        or not 0 < member.file_size <= _LIMITS[member.filename]):
                    raise ValueError(f'Unsupported or oversized .camio entry: {member.filename}')
            document = json.loads(archive.read('data.json').decode('utf-8-sig'))
            for name in ('template.png', 'colorMap.png'):
                data = archive.read(name)
                if len(data) < 33 or data[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
                    raise ValueError(f'Invalid PNG header: {name}')
                width, height = struct.unpack_from('>II', data, 16)
                if not (0 < width <= 8192 and 0 < height <= 8192 and width * height <= 8_000_000):
                    raise ValueError(f'Invalid or oversized PNG dimensions: {name}')
                # Never use archive paths or user-provided labels as filenames.
                (directory / name).write_bytes(data)
    return document


def _check_opacity(directory):
    # IMREAD_COLOR discards alpha and can expose otherwise invisible labels.
    import cv2 as cv

    for name in ('colorMap.png', 'template.png'):
        try:
            image = cv.imread(str(directory / name), cv.IMREAD_UNCHANGED)
        except cv.error as error:
            raise ValueError(f'Cannot decode {name}') from error
        if image is None or image.dtype.name != 'uint8':
            raise ValueError(f'Expected an 8-bit PNG: {name}')
        if image.ndim == 3 and image.shape[2] == 4 and image[:, :, 3].min() != 255:
            raise ValueError(f'Expected an opaque PNG: {name}')
        del image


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
        if _text(zone, 'sound'):
            raise ValueError('Web CamIO sound assets are not supported yet')
        if zone.get('color') in ([255, 255, 255], [0, 0, 0]):
            raise ValueError('White background and black out-of-bounds colors are reserved')
        zone_id = f'zone-{index}'
        hotspot = {'id': zone_id, 'textDescription': title,
                   'color': zone.get('color'), 'audioDescription': f'Audio/tts/{zone_id}.wav'}
        detail = _text(zone, 'description')
        if detail:
            hotspot.update(detailText=detail, detailAudio=f'Audio/tts/{zone_id}-detail.wav')
        model['hotspots'].append(hotspot)
    return {'model': model}


def load(source, app_root):
    from src.map_reader import resolve_model, validate_images

    workspace = TemporaryDirectory(prefix='simple-camio-')
    directory = Path(workspace.name)
    try:
        try:
            document = _read_files(source, directory)
        except (zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError,
                struct.error, RecursionError) as error:
            raise ValueError(f'Invalid .camio archive: {error}') from error
        model = resolve_model(_convert(document, source.stem), directory / 'data.json', app_root)
        _check_opacity(directory)
        validate_images(model, strict=True)
        return WebMap(model, workspace)
    except BaseException:
        workspace.cleanup()
        raise

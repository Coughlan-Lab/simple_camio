"""Content-addressed Web CamIO assets, separate from mutable Piper output."""

import hashlib
import json
import os
from pathlib import Path
import shutil

from src.config import TTSConfig
from src.web_archive import MAX_BYTES, sound_path


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(256 * 1024), b''):
        digest.update(chunk)
    return digest.hexdigest()


def location(stream, bundle):
    override = os.environ.get('CAMIO_CACHE_DIR')
    if override == '':
        return None
    try:
        root = Path(override or os.environ.get('XDG_CACHE_HOME') or Path.home() / '.cache')
        root = root.expanduser().resolve() / 'simple-camio'
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
    except (RuntimeError, OSError):
        return None
    if stream.seek(0, 2) > MAX_BYTES:
        raise ValueError('Oversized package')
    stream.seek(0)
    key = ['web-v1', bundle, TTSConfig.VOICE, TTSConfig.GENERATED_SUBDIR, _digest(stream)]
    return root / hashlib.sha256(json.dumps(key).encode()).hexdigest()


def _files(document):
    yield 'data.json'
    yield 'template.png'
    yield 'colorMap.png'
    for index, zone in enumerate(document['hotspots'], 1):
        if zone.get('sound'):
            yield sound_path(zone, index)


def _hashes(directory, document):
    result = {}
    for name in _files(document):
        path = directory / name
        if directory not in path.resolve().parents:
            raise ValueError('Cache asset outside package')
        with path.open('rb') as stream:
            result[name] = _digest(stream)
    return result


def cached(directory):
    try:
        if directory.is_symlink():
            return None
        manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
        document = json.loads((directory / 'data.json').read_text(encoding='utf-8-sig'))
        if manifest == _hashes(directory, document):
            return document
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        pass
    return None


def publish(staging, directory, document):
    # A reader can only reuse a complete, verified set. Repair stale assets
    # individually without deleting valid speech or a concurrent reader's files.
    hashes = _hashes(staging, document)
    (staging / 'manifest.json').write_text(json.dumps(hashes), encoding='utf-8')
    directory.mkdir(mode=0o700, exist_ok=True)
    if directory.is_symlink() or (directory / 'Audio').is_symlink():
        raise ValueError('Unsafe cache directory')
    for name in [*hashes, 'manifest.json']:
        target = directory / name
        target.parent.mkdir(exist_ok=True)
        # Keep staging usable if the filesystem becomes read-only mid-publish.
        temporary = staging / 'publishing'
        try:
            os.link(staging / name, temporary)
        except OSError:
            shutil.copyfile(staging / name, temporary)
        temporary.replace(target)

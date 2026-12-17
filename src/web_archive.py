"""Bounded reads of Web CamIO and SIM archives. Never extract member paths."""

import json
from pathlib import Path
import shutil
import stat
import struct
from tempfile import TemporaryFile
import zipfile
import zlib

from src.tts.model_audio import usable


_MIB = 1024 * 1024
_LIMITS = {'data.json': _MIB, 'template.png': 16 * _MIB, 'colorMap.png': 16 * _MIB}
MAX_BYTES = 128 * _MIB
_AUDIO = {'.wav', '.mp3', '.ogg', '.flac'}


def _check_directory(stream):
    # Bound the directory before ZipFile allocates one object per entry.
    size = stream.seek(0, 2)
    if not 22 <= size <= MAX_BYTES:
        raise ValueError('Invalid package size')
    if size >= 42:
        stream.seek(-42, 2)
        if stream.read(4) == b'PK\x06\x07':
            raise ValueError('ZIP64 archives are not supported')
    stream.seek(-22, 2)
    signature, disk, start, count, total, length, offset, comment = struct.unpack(
        '<4s4H2IH', stream.read(22))
    if (signature != b'PK\x05\x06' or disk or start or comment or count != total
            or total > 1100 or length > 256 * 1024 or offset + length != size - 22):
        raise ValueError('Expected a simple single-disk ZIP without comments')


def _members(archive):
    names = set()
    size = 0
    for member in archive.infolist():
        name = member.orig_filename
        kind = stat.S_IFMT(member.external_attr >> 16)
        if (name != member.filename or name in names or '\\' in name or ':' in name
                or any(p in ('', '.', '..') for p in name.removesuffix('/').split('/'))
                or kind not in (0, stat.S_IFDIR if member.is_dir() else stat.S_IFREG)
                or member.flag_bits & 1
                or member.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)):
            raise ValueError('Invalid or duplicate archive member')
        names.add(name)
        size += member.file_size
        if size > MAX_BYTES or (member.is_dir() and member.file_size):
            raise ValueError('Invalid expanded package size')
    return {name for name in names if not name.endswith('/')}


def sound_path(zone, index):
    sound = zone.get('sound', '')
    if not isinstance(sound, str):
        raise ValueError('Expected a recording filename')
    if not sound:
        return f'Audio/tts/zone-{index}.wav'
    suffix = Path(sound).suffix.lower()
    if suffix not in _AUDIO or ':' in sound or '\\' in sound or any(
            part in ('', '.', '..') for part in sound.split('/')):
        raise ValueError('Unsupported Web CamIO recording path')
    return f'Audio/zone-{index}{suffix}'


def _read_inner(stream, directory):
    _check_directory(stream)
    with zipfile.ZipFile(stream) as archive:
        names = _members(archive)
        if not names.issuperset(_LIMITS):
            raise ValueError('Missing data.json, template.png or colorMap.png')
        for name, limit in _LIMITS.items():
            if not 0 < archive.getinfo(name).file_size <= limit:
                raise ValueError(f'Invalid size for {name}')
        raw = archive.read('data.json')
        document = json.loads(raw.decode('utf-8-sig'))
        zones = document.get('hotspots') if isinstance(document, dict) else None
        if not isinstance(zones, list) or not 1 <= len(zones) <= 1000:
            raise ValueError('Expected 1–1000 Web CamIO hotspots')
        (directory / 'data.json').write_bytes(raw)
        used = set(_LIMITS)
        expanded = 0
        for index, zone in enumerate(zones, 1):
            if not isinstance(zone, dict):
                raise ValueError('Invalid hotspot')
            target = directory / sound_path(zone, index)
            sound = zone.get('sound')
            if not sound:
                continue
            if sound not in names:
                raise ValueError(f'Missing recording for hotspot {index}')
            size = archive.getinfo(sound).file_size
            expanded += size
            if not 0 < size <= 16 * _MIB or expanded > 80 * _MIB:
                raise ValueError('Invalid recording size')
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(archive.read(sound))
            if not usable(target):
                raise ValueError(f'Invalid recording for hotspot {index}')
            used.add(sound)
        if names != used:
            raise ValueError('Unexpected Web CamIO assets')
        for name in ('template.png', 'colorMap.png'):
            data = archive.read(name)
            if len(data) < 33 or data[:16] != b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR':
                raise ValueError(f'Invalid PNG header: {name}')
            width, height = struct.unpack_from('>II', data, 16)
            if not (0 < width <= 8192 and 0 < height <= 8192 and width * height <= 8_000_000):
                raise ValueError(f'Invalid or oversized PNG dimensions: {name}')
            (directory / name).write_bytes(data)
        return document


def read_files(stream, directory, bundle):
    try:
        if not bundle:
            return _read_inner(stream, directory)
        _check_directory(stream)
        with zipfile.ZipFile(stream) as archive, TemporaryFile() as inner:
            names = _members(archive)
            packages = [n for n in names if n.lower().endswith('.camio')]
            if len(packages) != 1 or any(not n.lower().endswith('.svg') for n in names - set(packages)):
                raise ValueError('Expected a SIM bundle with exactly one .camio and optional SVGs')
            with archive.open(packages[0]) as package:
                shutil.copyfileobj(package, inner, length=65536)
            return _read_inner(inner, directory)
    except (zipfile.BadZipFile, NotImplementedError, zlib.error, EOFError,
            struct.error, RecursionError) as error:
        raise ValueError(f'Invalid Web CamIO archive: {error}') from error

"""
Planning over a map model's narration entries.

Knows the shape of a model JSON and nothing else: no Piper, no audio backends, no
file formatting. That keeps it testable with a plain dict.
"""

import struct
import wave
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from src.config import TTSConfig

#: Stand-in index for the map description, which is not part of the hotspot list.
MAP_DESCRIPTION_INDEX = -1


@dataclass(frozen=True)
class NarrationEntry:
    """One piece of narration a model asks for."""

    kind: str          # 'hotspot', 'detail' or 'map_description'
    index: int         # position in model['hotspots'], or MAP_DESCRIPTION_INDEX
    text: str          # what should be spoken; '' when the model has no text
    audio_path: str    # the path the model currently names

    @property
    def label(self):
        """Something human-readable for logs."""
        return self.text or f'{self.kind}[{self.index}]'


def generated_path(audio_path, subdir=None):
    """
    Where the generated WAV for an existing audio path belongs.

    The output goes into a subdirectory of whatever directory the current path
    points into, so a model that names its audio directory Sound/ keeps it:

        models/UkraineMap/Audio/Khreschyatik.mp3
            -> models/UkraineMap/Audio/tts/Khreschyatik.wav
        models/Heart/Sound/Aorta.mp3
            -> models/Heart/Sound/tts/Aorta.wav

    audio_path may already be a previously generated path - the CLI rewrites
    audioDescription to point here, so every run after the first reads it back as
    the model's current audio path. Appending another subdir in that case would
    nest tts/tts/... deeper on every run, so an audio_path already inside subdir
    is returned as-is (with a .wav suffix) instead.
    """
    path = Path(audio_path)
    subdir = subdir or TTSConfig.GENERATED_SUBDIR
    if path.parent.name == subdir:
        return path.with_suffix('.wav')
    return path.parent / subdir / (path.stem + '.wav')


#: Fixed output stem for a model's description, which has no basename of its own.
MAP_DESCRIPTION_STEM = 'map_description'

#: Suffix that turns a zone's clip name into its detail clip name.
DETAIL_SUFFIX = '-detail'


def detail_path(audio_path, subdir=None):
    """
    Where a zone's detail sentence (played on a double tap) is generated.

    It sits next to the zone's generated clip, so each detail stays traceable
    to its zone: Audio/tts/zone-1.wav -> Audio/tts/zone-1-detail.wav, and a
    legacy Audio/Aorta.mp3 -> Audio/tts/Aorta-detail.wav.
    """
    generated = generated_path(audio_path, subdir)
    return generated.with_name(generated.stem + DETAIL_SUFFIX + '.wav')

def valid_wav(path):
    """Check PCM metadata and declared chunk bounds without loading a clip into RAM."""
    try:
        with Path(path).open('rb') as stream:
            length = stream.seek(0, 2)
            stream.seek(0)
            riff, size, kind = struct.unpack('<4sI4s', stream.read(12))
            if riff != b'RIFF' or kind != b'WAVE' or size + 8 > length:
                return False
            while stream.tell() + 8 <= size + 8:
                name, count = struct.unpack('<4sI', stream.read(8))
                if stream.tell() + count > size + 8:
                    return False
                if name == b'data':
                    break
                stream.seek(count + count % 2, 1)
            else:
                return False
            stream.seek(0)
            with wave.open(stream, 'rb') as clip:
                width = clip.getnchannels() * clip.getsampwidth()
                return (clip.getframerate() > 0 and clip.getnframes() > 0
                        and clip.getnframes() * width == count)
    except (OSError, EOFError, ValueError, struct.error, wave.Error):
        return False


def usable(path):
    path = Path(path)
    try:
        return path.is_file() and (valid_wav(path) if path.suffix.lower() == '.wav'
                                   else path.stat().st_size > 0)
    except OSError:
        return False


def output_path(entry, subdir=None):
    """
    Where this entry's generated WAV belongs.

    A hotspot keeps its source file's basename, so each generated clip stays
    traceable to the recording it replaces. The map description gets a fixed name
    because older models sometimes share the source path with a hotspot.
    """
    if entry.kind == 'hotspot':
        return generated_path(entry.audio_path, subdir)
    if entry.kind == 'detail':
        # The reader already names the generated destination (detail_path).
        return Path(entry.audio_path)
    parent = Path(entry.audio_path).parent
    subdir = subdir or TTSConfig.GENERATED_SUBDIR
    if parent.name == subdir:
        return parent / f'{MAP_DESCRIPTION_STEM}.wav'
    return parent / subdir / f'{MAP_DESCRIPTION_STEM}.wav'


def narration_entries(model):
    """
    Every text-driven narration entry in a model, hotspots first.

    An entry with no text is still returned, so callers can warn about it instead
    of silently skipping it.
    """
    entries = [
        NarrationEntry(
            kind='hotspot',
            index=index,
            text=(hotspot.get('textDescription') or '').strip(),
            audio_path=hotspot.get('audioDescription', ''),
        )
        for index, hotspot in enumerate(model.get('hotspots', []))
    ]

    # Detail sentences come from the map's optional <name>.details.json, which
    # the reader attaches in memory as detailText/detailAudio.
    entries.extend(
        NarrationEntry(
            kind='detail',
            index=index,
            text=(hotspot.get('detailText') or '').strip(),
            audio_path=hotspot['detailAudio'],
        )
        for index, hotspot in enumerate(model.get('hotspots', []))
        if hotspot.get('detailAudio')
    )

    if model.get('map_description'):
        entries.append(NarrationEntry(
            kind='map_description',
            index=MAP_DESCRIPTION_INDEX,
            text=(model.get('mapDescriptionText') or '').strip(),
            audio_path=model['map_description'],
        ))

    return entries


def pending(entries, *, force=False, subdir=None):
    """
    The entries that need synthesizing.

    Skips anything with no text or no path. Reuses either the named recording
    or its generated output when usable, unless force is set. Invalid WAVs
    count as missing so interrupted runs self-heal on the next call.
    """
    result = []
    for entry in entries:
        if not entry.text or not entry.audio_path:
            continue
        if force or not (usable(Path(entry.audio_path))
                         or usable(output_path(entry, subdir))):
            result.append(entry)
    return result


def conflicting_outputs(entries):
    """Generated destinations claimed by multiple entries needing a recording.

    Include textless entries and explicitly owned recordings: another entry
    must not adopt their audio as its generated replacement. Explicitly shared
    usable recordings remain valid.
    """
    claims = Counter()
    generated = set()
    for entry in entries:
        if not entry.audio_path:
            continue
        source = Path(entry.audio_path)
        if usable(source):
            claims[source] += 1
        else:
            target = output_path(entry)
            claims[target] += 1
            generated.add(target)
    return {path for path in generated if claims[path] > 1}


def use_generated_audio(model):
    """Point playback at usable generated clips in memory, preserving recordings."""
    entries = narration_entries(model)
    conflicts = conflicting_outputs(entries)
    for entry in entries:
        if entry.kind == 'detail':
            continue  # already named at its generated destination
        if not entry.audio_path or usable(Path(entry.audio_path)):
            continue
        generated = output_path(entry)
        if generated in conflicts or not usable(generated):
            continue
        if entry.kind == 'hotspot':
            model['hotspots'][entry.index]['audioDescription'] = str(generated)
        else:
            model['map_description'] = str(generated)

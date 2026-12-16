import json
from pathlib import Path
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from src.audio import audio
from src.map_reader import read_map
from src.tts import engine, generate_audio, model_audio
from tests.wav_data import WAV


@pytest.mark.parametrize('payload', [b'', b'x' * 256, WAV[:44], WAV[:-1],
                                     WAV[:40] + (255).to_bytes(4, 'little') + WAV[44:]])
def test_success_exit_cannot_replace_recording_with_broken_wav(
        payload, tmp_path, monkeypatch, stub_piper, stub_voice):
    def bad_run(command, **kwargs):
        Path(command[-1]).write_bytes(payload)
        return subprocess.CompletedProcess(command, 0, stderr='')

    monkeypatch.setattr(subprocess, 'run', bad_run)
    path = tmp_path / 'clip.wav'
    path.write_bytes(WAV)
    job = engine.SynthesisJob('Текст', path)
    assert engine.synthesize([job], piper_bin=stub_piper, voices_dir=stub_voice,
                             voice='test_voice') == ([], [job])
    assert path.read_bytes() == WAV and not list(tmp_path.glob('*.tmp'))


def test_non_wav_uses_decoder_not_pcm_checks(tmp_path):
    path = tmp_path / 'original.mp3'
    path.write_bytes(b'ID3')
    assert model_audio.usable(path)


def test_synthesis_is_async_and_only_consumer_loads_clips(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    loaded, played = [], []

    def synthesize(jobs, *, progress, cancel):
        entered.set()
        if not release.wait(3):
            return
        for i, job in enumerate(jobs):
            job.output_path.parent.mkdir(exist_ok=True)
            job.output_path.write_bytes(WAV)
            progress(i + 1, len(jobs), job)

    def load(self, path, label):
        if path and model_audio.usable(path):
            loaded.append(threading.current_thread())
            return SimpleNamespace(play=lambda: played.append(path))

    monkeypatch.setattr(audio, 'USE_PYGAME', False)
    monkeypatch.setattr(engine, 'synthesize', synthesize)
    monkeypatch.setattr(audio.ZoneAudioPlayer, '_load_sound', load)
    # Construct with a silent backend to avoid creating an actual pyglet window.
    monkeypatch.setattr(audio, 'USE_PYGLET', False)
    path = tmp_path / 'm.json'
    path.write_text(json.dumps({'model': {'hotspots': [
        dict(color=[0, 0, 7], textDescription='A', audioDescription='a.mp3')],
        'map_description': 'overview.mp3', 'mapDescriptionText': 'Map'}}))
    path.with_suffix('.details.json').write_text('{"A":"details"}')
    original = path.read_bytes()
    player = audio.ZoneAudioPlayer(read_map(path))
    assert entered.wait(1) and player._generator.is_alive()
    player.play_description()
    release.set()
    player._generator.join(2)
    assert not player._generator.is_alive() and not loaded
    monkeypatch.setattr(audio, 'USE_PYGLET', True)
    player.poll_narration()
    assert loaded == [threading.current_thread()] * 3
    assert played == [str(tmp_path / 'tts/map_description.wav')]
    assert 7 in player.sound_files and 7 in player.detail_files
    assert player.hotspots[7]['audioDescription'] == str(tmp_path / 'tts/a.wav')
    assert path.read_bytes() == original
    player.close_narration()


def test_shutdown_kills_stalled_child_and_discards_temporary_output(tmp_path, monkeypatch, stub_voice):
    script = tmp_path / 'slow'
    script.write_text('#!/usr/bin/env python3\nimport time\ntime.sleep(30)\n')
    script.chmod(0o755)
    for key, value in dict(PIPER_BIN=str(script), VOICES_DIR=stub_voice, VOICE='test_voice').items():
        monkeypatch.setattr(engine.TTSConfig, key, value)
    player = audio.ZoneAudioPlayer({'hotspots': [dict(color=[1, 2, 3], textDescription='A',
                                                       audioDescription=str(tmp_path / 'a.mp3'))]})
    for _ in range(200):
        if list(tmp_path.rglob('*.tmp')):
            break
        time.sleep(.01)
    assert list(tmp_path.rglob('*.tmp'))
    player.close_narration()
    assert not player._generator.is_alive()
    assert not list(tmp_path.rglob('*.tmp')) and not list(tmp_path.rglob('*.wav'))


def test_absolute_cli_paths_become_portable(tmp_path, stub_voice, stub_piper):
    path = tmp_path / 'm.json'
    path.write_text(json.dumps({'model': {'hotspots': [
        dict(audioDescription=str(tmp_path / 'audio/a.mp3'), textDescription='A')]}}))
    assert generate_audio.generate_for_model(path, piper_bin=stub_piper,
                                             voice='test_voice', voices_dir=stub_voice) == 0
    assert json.loads(path.read_text())['model']['hotspots'][0]['audioDescription'] == 'audio/tts/a.wav'


@pytest.mark.parametrize('content', ['{', '[]', '{"model":{"pixels_per_cm":"one"}}'])
def test_invalid_input_is_reported_without_modification(tmp_path, content):
    path = tmp_path / 'm.json'
    path.write_text(content)
    assert generate_audio.main(['--input1', str(path)]) == 1
    assert path.read_text() == content


def test_sidecar_cannot_overwrite_another_zone(tmp_path):
    path = tmp_path / 'm.json'
    path.write_text(json.dumps({'model': {'hotspots': [
        dict(audioDescription='a.mp3', textDescription='A'),
        dict(audioDescription='tts/a-detail.wav', textDescription='B')]}}))
    path.with_suffix('.details.json').write_text('{"A":"details"}')
    with pytest.raises(ValueError, match='Conflicting'):
        read_map(path)


def test_identical_labels_can_play_distinct_zones():
    player = audio.ZoneAudioPlayer.__new__(audio.ZoneAudioPlayer)
    player.hotspots = {key: {'textDescription': 'Entrance'} for key in (1, 2)}
    player.prev_zone_name = ''
    played = []
    player._play_zone_audio = played.append
    for zone in (1, 1, 2, 2):
        player.convey(zone, 'pointing')
    assert played == [1, 2]

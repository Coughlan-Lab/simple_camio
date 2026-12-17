import json
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

import cv2 as cv
import numpy as np
import pytest

from src.core.interaction_policy import InteractionPolicy2D
from src.core.utils import load_map_parameters
from src.map_reader import read_map
from src.tts.model_audio import narration_entries, output_path


def png(image):
    return cv.imencode('.png', image)[1].tobytes()


@pytest.fixture
def files(monkeypatch):
    monkeypatch.setenv('CAMIO_CACHE_DIR', '')
    mask = np.full((40, 60, 3), 255, np.uint8)
    mask[:20] = [30, 20, 10]
    mask[21:] = [5, 7, 9]
    return {
        'template.png': png(np.full_like(mask, 120)),
        'colorMap.png': png(mask),
        'data.json': json.dumps({
            'metadata': {'title': 'Школа'},
            'options': {'debugMode': True},
            'hotspots': [
                {'title': 'Клас', 'description': 'Перший', 'color': [10, 20, 30], 'sound': ''},
                {'title': 'Клас', 'description': '', 'color': [9, 7, 5], 'sound': ''},
            ],
        }).encode(),
    }


def package(tmp_path, files, compression=zipfile.ZIP_DEFLATED):
    source = tmp_path / 'Школа.CAMIO'
    with zipfile.ZipFile(source, 'w', compression) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return source


@pytest.mark.parametrize('compression', [zipfile.ZIP_DEFLATED, zipfile.ZIP_STORED])
def test_runtime(tmp_path, files, compression):
    source = package(tmp_path, files, compression)
    original = source.read_bytes()
    model = load_map_parameters(str(source))
    directory = Path(model['filename']).parent
    try:
        assert model['name'] == 'Школа'
        assert model['modelType'] == 'sift_2d_mediapipe'
        assert 'pixels_per_cm' not in model and 'options' not in model
        assert [h['id'] for h in model['hotspots']] == ['zone-1', 'zone-2']
        entries = narration_entries(model)
        assert [e.text for e in entries] == ['Клас', 'Клас', 'Перший']
        assert {output_path(e).name for e in entries} == {
            'zone-1.wav', 'zone-2.wav', 'zone-1-detail.wav'}
        assert all(directory in output_path(e).parents for e in entries)
        policy = InteractionPolicy2D(model)
        assert policy.push_gesture([3, 4, 0]) == 0x0A141E
        policy.reset_zone_filter()
        assert policy.push_gesture([3, 28, 0]) == 0x090705
    finally:
        model.close()
    assert not directory.exists()
    assert source.read_bytes() == original and list(tmp_path.iterdir()) == [source]


@pytest.mark.parametrize('bad', [
    b'[]', b'{', b'{"metadata": {}, "hotspots": []}', b'\xff', b' ' * (1024 * 1024 + 1),
])
def test_invalid_json(tmp_path, files, bad):
    files['data.json'] = bad
    with pytest.raises(ValueError):
        read_map(package(tmp_path, files))


@pytest.mark.parametrize('change', [
    {'title': '  '}, {'sound': '../recording.wav'}, {'description': 8},
    {'color': [1, 2]}, {'color': [9, 7, 5]}, {'color': [255, 255, 255]},
    {'color': [10, 20, 31]}, {'color': [False, 20, 30]},
])
def test_reject_incompatible_hotspot(tmp_path, files, change):
    doc = json.loads(files['data.json'])
    doc['hotspots'][0].update(change)
    files['data.json'] = json.dumps(doc)
    with pytest.raises(ValueError):
        read_map(package(tmp_path, files))


@pytest.mark.parametrize('image', [
    b'not a PNG', png(np.zeros((41, 60, 3), np.uint8)),
    png(np.zeros((40, 60, 3), np.uint8)), png(np.zeros((1, 8193, 3), np.uint8)),
])
def test_invalid_mask(tmp_path, files, image):
    files['colorMap.png'] = image
    with pytest.raises(ValueError):
        read_map(package(tmp_path, files))


def test_archive_boundaries(tmp_path, files):
    source = package(tmp_path, files)
    source.write_bytes(source.read_bytes()[:-7])
    with pytest.raises(ValueError):
        read_map(source)
    template = files.pop('template.png')
    for name in ['../outside', '/template.png', 'sub/template.png', 'template.png']:
        member = zipfile.ZipInfo(name)
        if name == 'template.png':
            member.external_attr = (stat.S_IFLNK | 0o777) << 16
        with pytest.raises(ValueError):
            read_map(package(tmp_path, {**files, member: template}))
    assert not (tmp_path / 'outside').exists()


def test_preflight(tmp_path, files):
    source = package(tmp_path, files)
    command = [sys.executable, '-m', 'src.map_reader', '--input1', str(source)]
    result = subprocess.run(command + ['--allow-missing-audio'], capture_output=True, text=True)
    assert result.returncode == 0 and 'Школа, 2 zones' in result.stdout
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 1 and 'Missing narration' in result.stdout


def test_transparent_zone_is_not_read_as_an_opaque_target(tmp_path, files):
    mask = cv.imdecode(np.frombuffer(files['colorMap.png'], np.uint8), cv.IMREAD_COLOR)
    files['colorMap.png'] = png(cv.cvtColor(mask, cv.COLOR_BGR2BGRA))
    model = read_map(package(tmp_path, files))
    model.close()
    files['colorMap.png'] = png(np.dstack((mask, np.zeros(mask.shape[:2], np.uint8))))
    with pytest.raises(ValueError, match='opaque'):
        read_map(package(tmp_path, files))


def test_reject_extra_duplicate_and_corrupt_entries(tmp_path, files):
    source = package(tmp_path, files, zipfile.ZIP_STORED)
    source.write_bytes(source.read_bytes().replace(b'hotspots', b'hotspOts'))
    with pytest.raises(ValueError, match='CRC'):
        read_map(source)
    source = package(tmp_path, files)
    with pytest.warns(UserWarning), zipfile.ZipFile(source, 'a') as archive:
        archive.writestr('data.json', b'{}')
    with pytest.raises(ValueError):
        read_map(source)
    with pytest.raises(ValueError):
        read_map(package(tmp_path, {**files, 'extra': b'data'}))


def bundle(tmp_path, source, **other):
    target = tmp_path / 'School_bundle.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.write(source, 'camio_assets.camio')
        archive.writestr('School.svg', b'<svg/>')
        for name, data in other.items():
            archive.writestr(name, data)
    return target


def test_sim_bundle_edges_and_template(tmp_path, files):
    mask = cv.imdecode(np.frombuffer(files['colorMap.png'], np.uint8), cv.IMREAD_COLOR)
    mask[18:22] = 0
    mask[17] = [15, 10, 5]
    mask[22] = [127, 128, 130]
    files['colorMap.png'] = png(mask)
    template = np.zeros((40, 60, 4), np.uint8)
    template[1, 1, 3] = 128
    files['template.png'] = png(template)
    path = bundle(tmp_path, package(tmp_path, files))
    before = path.read_bytes()
    model = read_map(path)
    result = cv.imread(model['filename'])
    assert np.all(result[17:23] == 255)
    assert np.array_equal(result[:17], mask[:17])
    assert np.array_equal(result[23:], mask[23:])
    template = cv.imread(model['template_image'])
    assert np.all(template[0, 0] == 255) and np.all(template[1, 1] == 127)
    model.close()
    assert path.read_bytes() == before


def test_reject_unknown_interior(tmp_path, files):
    mask = cv.imdecode(np.frombuffer(files['colorMap.png'], np.uint8), cv.IMREAD_COLOR)
    mask[4:15, 4:15] = 100
    files['colorMap.png'] = png(mask)
    with pytest.raises(ValueError, match='undeclared'):
        read_map(package(tmp_path, files))


@pytest.mark.parametrize('name', ['another.camio', '../outside.svg', 'nested.zip', 'evil.js'])
def test_ambiguous_or_unsafe_bundle(tmp_path, files, name):
    with pytest.raises(ValueError):
        read_map(bundle(tmp_path, package(tmp_path, files), **{name: b'bad'}))


def test_embedded_audio_and_cache(tmp_path, files, monkeypatch):
    from src.config import TTSConfig
    from src.tts.model_audio import pending

    monkeypatch.setenv('CAMIO_CACHE_DIR', str(tmp_path / 'cache'))
    doc = json.loads(files['data.json'])
    doc['hotspots'][0]['sound'] = 'sounds/клас.wav'
    doc['hotspots'][1]['title'] = 'zone-1'
    files['data.json'] = json.dumps(doc)
    recording = (Path(__file__).parents[1] / 'MP3/quick_blip.wav').read_bytes()
    files['sounds/клас.wav'] = recording
    source = bundle(tmp_path, package(tmp_path, files))
    model = read_map(source)
    first, second = model['hotspots']
    assert Path(first['audioDescription']).read_bytes() == recording
    assert not Path(second['audioDescription']).exists()
    assert len(pending(narration_entries(model))) == 2
    generated = Path(second['audioDescription'])
    generated.parent.mkdir(exist_ok=True)
    generated.write_bytes(recording)
    mask = Path(model['filename'])
    stamp = mask.stat().st_mtime_ns
    model.close()
    again = read_map(source)
    assert again == model and mask.stat().st_mtime_ns == stamp
    assert len(pending(narration_entries(again))) == 1
    mask.write_bytes(b'interrupted write')
    assert read_map(source) == model and cv.imread(str(mask)) is not None
    assert generated.read_bytes() == recording
    with monkeypatch.context() as ctx:
        ctx.setattr(TTSConfig, 'VOICE', 'different')
        assert read_map(source)['filename'] != str(mask)
    doc['hotspots'][1]['title'] = 'Changed'
    files['data.json'] = json.dumps(doc)
    updated = read_map(bundle(tmp_path, package(tmp_path, files)))
    assert updated['filename'] != str(mask)
    assert not Path(updated['hotspots'][1]['audioDescription']).exists()


@pytest.mark.parametrize('sound', ['absent.wav', 'bad.wav', 'https://example.org/a.mp3', '/absolute.wav'])
def test_invalid_recording(tmp_path, files, sound):
    doc = json.loads(files['data.json'])
    doc['hotspots'][0]['sound'] = sound
    files['data.json'] = json.dumps(doc)
    if sound == 'bad.wav':
        files[sound] = b'not a recording'
    with pytest.raises(ValueError):
        read_map(package(tmp_path, files))


def test_unavailable_cache_uses_private_files(tmp_path, files, monkeypatch):
    source = package(tmp_path, files)
    monkeypatch.setenv('CAMIO_CACHE_DIR', str(source))
    model = read_map(source)
    mask = Path(model['filename'])
    assert mask.exists()
    model.close()
    assert not mask.exists()


def test_interrupted_cache_publish_preserves_live_model(tmp_path, files, monkeypatch):
    from src import web_cache

    monkeypatch.setenv('CAMIO_CACHE_DIR', str(tmp_path / 'cache'))
    source = package(tmp_path, files)
    replace = Path.replace

    def fail_after_first(self, target):
        if target.name == 'template.png':
            raise PermissionError('read-only')
        return replace(self, target)

    with monkeypatch.context() as ctx:
        ctx.setattr(Path, 'replace', fail_after_first)
        model = read_map(source)
        mask = Path(model['filename'])
        assert mask.is_file() and Path(model['template_image']).is_file()
        model.close()
        assert not mask.exists()
    recovered = read_map(source)
    assert web_cache.cached(Path(recovered['filename']).parent)


def test_native_regression_no_cache_side_effects(tmp_path, monkeypatch):
    monkeypatch.setenv('CAMIO_CACHE_DIR', str(tmp_path / 'cache'))
    for name, stem in [('UkraineMap', 'UkraineMap'), ('CnapMap', 'CnapFirstFloor'),
                       ('Heart', 'Heart'), ('SolarSystem', 'SolarSystem')]:
        model = read_map(Path('models') / name / (stem + '.json'))
        assert model['hotspots'] and Path(model['filename']).is_file()
    assert not (tmp_path / 'cache').exists()


@pytest.mark.parametrize('start', [0, 60, 61, 62, 63, 64, 125])
def test_reject_undeclared_region_across_stripes(tmp_path, files, start):
    mask = np.full((130, 60, 3), [30, 20, 10], np.uint8)
    mask[:, 40:] = [5, 7, 9]
    mask[start:start+5, :5] = 90
    files['colorMap.png'] = png(mask)
    files['template.png'] = png(mask)
    with pytest.raises(ValueError, match='undeclared'):
        read_map(package(tmp_path, files))


def test_single_pixel_coverage_and_thin_outline(tmp_path, files):
    mask = np.full((130, 60, 4), [30, 20, 10, 255], np.uint8)
    mask[62:66, :, :3] = 90
    mask[-1, -1, :3] = [5, 7, 9]
    files['colorMap.png'] = png(mask)
    files['template.png'] = png(mask)
    model = read_map(package(tmp_path, files))
    result = cv.imread(model['filename'])
    assert np.all(result[62:66] == 255)
    assert result[-1, -1].tolist() == [5, 7, 9]
    model.close()


def test_all_alpha_channel_combinations():
    from src.web_camio import _white_background

    gray, alpha = np.indices((256, 256), dtype=np.uint16)
    image = np.dstack((gray, gray, gray, alpha)).astype(np.uint8)
    _white_background(image)
    expected = 255 - ((255 - gray) * alpha + 127) // 255
    assert np.all(image[:, :, :3] == expected[:, :, None])
    assert np.all(image[:, :, 3] == 255)


def test_opaque_exact_images_avoid_reencoding(tmp_path, files, monkeypatch):
    path = package(tmp_path, files)
    monkeypatch.setattr(cv, 'imwrite', lambda *args: pytest.fail('unexpected PNG encode'))
    model = read_map(path)
    assert Path(model['filename']).read_bytes() == files['colorMap.png']
    model.close()


def test_profile_cache_states(tmp_path, files, monkeypatch, capsys):
    from src.map_reader import main

    path = package(tmp_path, files)
    monkeypatch.setattr(sys, 'argv', ['reader', '--input1', str(path), '--profile', '--allow-missing-audio'])
    assert main() == 0 and 'cache: temporary' in capsys.readouterr().out
    monkeypatch.setenv('CAMIO_CACHE_DIR', str(tmp_path / 'profile'))
    for status in ('built', 'hit'):
        assert main() == 0
        assert 'cache: ' + status in capsys.readouterr().out


def test_preflight_decode_failure_even_when_missing_allowed(tmp_path, files, monkeypatch, capsys):
    from src.audio import audio
    from src.map_reader import main

    doc = json.loads(files['data.json'])
    doc['hotspots'][0]['sound'] = 'bad.mp3'
    files['data.json'] = json.dumps(doc)
    files['bad.mp3'] = b'broken'
    path = package(tmp_path, files)
    args = ['reader', '--input1', str(path), '--allow-missing-audio']
    monkeypatch.setattr(sys, 'argv', args)
    monkeypatch.setattr(audio, 'AUDIO_BACKEND', 'mock')
    monkeypatch.setattr(audio, 'decode_sound', lambda path: None if 'zone-1' in path else object())
    assert main() == 0
    args.append('--check-audio')
    assert main() == 1
    assert 'Could not decode' in capsys.readouterr().out
    monkeypatch.setattr(audio, 'AUDIO_BACKEND', None)
    assert main() == 1
    assert 'No audio backend' in capsys.readouterr().out

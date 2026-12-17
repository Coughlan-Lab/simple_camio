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
def files():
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

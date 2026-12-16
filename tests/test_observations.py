import queue
import threading
from types import SimpleNamespace as NS

import numpy as np
import pytest

import simple_camio as app
from src.core.camera_thread import ThreadedCamera
from src.core.interaction_policy import InteractionPolicy2D
from src.core.tracking import FrameStamp, Observation, TrackingSnapshot
from src.core.workers import SIFTWorker
from src.detection.pose_detector import PoseDetectorMP
from tests.test_two_finger import _hand


def tracked(generation=1, flipped=False):
    return TrackingSnapshot(H=np.eye(3), tracking=True, detect_generation=generation, flipped=flipped)


def sample(number, t, status='two_finger', x=2, hand='Right'):
    return Observation(FrameStamp(number, t, False, (1, False), .75),
                       [x, 2, 0], status, None, hand)


@pytest.fixture
def rig():
    policy = InteractionPolicy2D.__new__(InteractionPolicy2D)
    policy.image_map_color = np.full((8, 100, 3), 255, np.uint8)
    policy.image_map_color[:, :5] = [7, 0, 0]
    policy.Z_THRESHOLD = 2
    policy.ZONE_FILTER_SIZE = 10
    policy.reset_zone_filter()
    commands = []
    components = NS(interact=policy, model={'pixels_per_cm': 10},
                    camio_player=NS(hotspots={7: {'textDescription': 'A'}}))
    state = dict(was_detected=False, missing_since=0, description_played=True)

    def feed(obs, snapshot=None, now=None):
        app.consume_observation(snapshot or tracked(), obs, state, components,
                                NS(enqueue_command=commands.append), 0, now or obs.stamp.captured)
        return [c.params['zone_id'] for c in commands if c.command_type == 'play_zone'
                and c.params['gesture_status'] == 'double_tap']
    return feed, state, policy


def test_single_capture_never_becomes_a_hold(rig):
    feed, state, policy = rig
    for now in np.arange(10, 10.7, .05):
        assert not feed(sample(1, 10), now=now)
    assert policy.zone_filter_cnt == state['two_finger']['count'] == 1
    assert not feed(sample(2, 10.1, 'double_tap'), now=11)
    assert not feed(sample(2, 10.1), now=11.5)
    assert not state['was_detected']


@pytest.mark.parametrize('snapshot', [tracked(2), tracked(flipped=True), TrackingSnapshot()])
def test_changed_context_discards_old_pose_and_memory(rig, snapshot):
    feed, state, policy = rig
    feed(sample(1, 10))
    assert not feed(sample(2, 10.1, 'double_tap'), snapshot)
    assert not state['was_detected'] and 'last_zone' not in state
    assert 'two_finger' not in state and policy.zone_filter_cnt == 0


@pytest.mark.parametrize('x, expected', [(10, 7), (60, 0xffffff)])
def test_tap_uses_raw_mask_even_while_filter_still_votes_for_old_zone(rig, x, expected):
    feed, _, _ = rig
    for n in range(5):
        feed(sample(n, 10 + n * .1, 'pointing'))
    obs = sample(6, 10.6, 'double_tap', x)
    assert feed(obs) == feed(obs) == [expected]


def test_slow_hold_release_and_hand_change(rig):
    feed, _, _ = rig
    for n in range(5):
        assert feed(sample(n, 10 + n * .45)) == ([] if n < 2 else [7])
    feed(sample(5, 12, 'pointing'))
    assert feed(sample(6, 12.4)) == [7]
    assert feed(sample(7, 12.7, hand='Left')) == [7]
    assert feed(sample(8, 13, hand='Left')) == [7]
    assert feed(sample(9, 13.3, hand='Left')) == [7, 7]


def test_camera_repoll_and_sleep_wake():
    cam = ThreadedCamera.__new__(ThreadedCamera)
    cam.lock = threading.Lock()
    cam.ret, cam.frame, cam.sequence, cam.captured = True, np.eye(3), 12, 10.
    assert cam.read_stamped()[2:] == cam.read_stamped()[2:] == (12, 10.)
    stamp = FrameStamp(12, 10., False, (1, False), 1.5)
    obs = Observation(stamp, [2, 2, 0], 'pointing', None)
    assert obs.usable(tracked(), 11.1)
    sleep = dict(active=True, last_activity_ts=0, target_fps=1)
    assert not app.update_sleep_mode(cam, obs.location, sleep, tracked())['active']


def test_mirror_change_invalidates_and_drops_queued_plain_frame():
    calls = []
    detector = NS(requires_homography=False, H=np.eye(3), last_rect_pts=np.eye(3),
                  homography_updated=False, frames_since_last_detection=0,
                  count_good_matches=lambda frame: int(frame[0, 0]),
                  get_tracking_status=lambda: 'searching')
    worker = SIFTWorker(detector, queue.Queue(), threading.Lock())
    worker._publish()
    raw = np.array([[0, 60]], np.uint8)
    assert worker._settle_mirror(raw)[0, 0] == 60
    assert worker.snapshot.H is None and worker.snapshot.flipped
    detector.detect = lambda frame, **kwargs: (calls.append(frame[0, 0]) or True, np.eye(3), None)
    for flipped in (False, True):
        worker.in_queue.put((raw[:, ::-1] if flipped else raw,
                             FrameStamp(1, app.time.monotonic(), flipped, None, 1)))
    worker._prepare_detection_attempts = lambda frame: [frame]
    worker.running = True
    worker.start()
    for _ in range(100):
        if calls:
            break
        app.time.sleep(.01)
    worker.stop()
    worker.join(1)
    assert calls == [60]


@pytest.mark.parametrize('tap, expected', [(False, 'two_finger'), (True, 'double_tap')])
def test_second_hand_keeps_its_coordinates(tap, expected):
    detector = PoseDetectorMP.__new__(PoseDetectorMP)
    hands = [_hand({'index'}), _hand({'index', 'middle'})]
    detector._get_hand_key = lambda _, i: str(i)
    detector._detect_taps = lambda _, key, *args: tap and key == '1'
    detector._get_finger_position = lambda h, *args: (0, 0, [22 if h is hands[1] else 1, 2, 1])
    pos, status = detector._process_detected_hands(NS(multi_hand_landmarks=hands),
                                                   100, 100, np.eye(3), False, None)
    assert status == expected and pos[0] == 22

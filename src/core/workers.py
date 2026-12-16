"""
Background worker threads for asynchronous processing.

This module contains worker threads that handle pose detection, SIFT tracking,
and audio playback in parallel with the main UI loop to maintain responsive frame rates.
"""

import threading
import queue
import time
import cv2 as cv
import logging
from src.config import WorkerConfig, SIFTConfig, CameraConfig
from src.core.mirror import MirrorState
from src.core.utils import normalize_gesture_location
from src.core.tracking import TrackingSnapshot, Observation

logger = logging.getLogger(__name__)


# ==================== Audio Worker ====================

class AudioCommand:
    """Represents an audio command to be executed."""

    def __init__(self, command_type, **kwargs):
        """
        Initialize an audio command.

        Args:
            command_type (str): Type of command ('play_zone', 'play_welcome', 'play_goodbye',
                                                  'heartbeat_play', 'heartbeat_pause', etc.)
            **kwargs: Command-specific parameters
        """
        self.command_type = command_type
        self.params = kwargs


class AudioWorker(threading.Thread):
    """
    Background thread for handling all audio playback operations.

    This worker processes audio commands from a queue, preventing audio
    operations from blocking the main processing loop. This improves
    frame processing consistency and overall system responsiveness.
    """

    def __init__(self, camio_player, heartbeat_player, crickets_player,
                 stop_event, queue_maxsize=50):
        """
        Initialize the audio worker.

        Args:
            camio_player (ZoneAudioPlayer): Player for zone-based audio
            heartbeat_player (AmbientSoundPlayer): Heartbeat sound player
            crickets_player (AmbientSoundPlayer): Ambient crickets player
            stop_event (threading.Event): Event to signal shutdown
            queue_maxsize (int): Maximum size of command queue
        """
        super().__init__(daemon=True, name="AudioWorker")

        self.camio_player = camio_player
        self.heartbeat_player = heartbeat_player
        self.crickets_player = crickets_player
        self.stop_event = stop_event
        self.command_queue = queue.Queue(maxsize=queue_maxsize)

        logger.info("AudioWorker initialized")

    def enqueue_command(self, command):
        """
        Add an audio command to the queue (non-blocking).

        Args:
            command (AudioCommand): Command to execute

        Returns:
            bool: True if command was enqueued, False if queue was full
        """
        try:
            self.command_queue.put_nowait(command)
            return True
        except queue.Full:
            logger.warning(f"Audio queue full, dropping command: {command.command_type}")
            return False
    
    def clear_queue(self):
        """
        Clear all pending commands from the queue.
        
        Useful before playing priority sounds like goodbye message.
        """
        cleared = 0
        while True:
            try:
                self.command_queue.get_nowait()
                cleared += 1
            except queue.Empty:
                break
        if cleared > 0:
            logger.info(f"Cleared {cleared} pending audio commands")
        return cleared

    def run(self):
        """Main worker loop - processes audio commands from queue."""
        logger.info("AudioWorker started")

        while not self.stop_event.is_set():
            try:
                self.camio_player.poll_narration()
                # Wait for command with timeout to allow checking stop_event
                command = self.command_queue.get(timeout=0.1)
                self._execute_command(command)
                self.command_queue.task_done()

            except queue.Empty:
                continue
            except Exception as e:
                logger.error(f"Error processing audio command: {e}", exc_info=True)

        logger.info("AudioWorker stopped")

    def _execute_command(self, command):
        """
        Execute a single audio command.

        Args:
            command (AudioCommand): Command to execute
        """
        try:
            cmd_type = command.command_type
            params = command.params

            if cmd_type == 'play_zone':
                zone_id = params.get('zone_id')
                gesture_status = params.get('gesture_status', 'pointing')
                self.camio_player.convey(zone_id, gesture_status)

            elif cmd_type == 'play_welcome':
                self.camio_player.play_welcome()

            elif cmd_type == 'play_goodbye':
                logger.info("AudioWorker executing play_goodbye command")
                self.camio_player.play_goodbye()
                logger.info("AudioWorker finished executing play_goodbye command")

            elif cmd_type == 'play_description':
                self.camio_player.play_description()

            elif cmd_type == 'heartbeat_play':
                self.heartbeat_player.play_sound()

            elif cmd_type == 'heartbeat_pause':
                self.heartbeat_player.pause_sound()

            elif cmd_type == 'crickets_play':
                self.crickets_player.play_sound()

            elif cmd_type == 'crickets_pause':
                self.crickets_player.pause_sound()

            elif cmd_type == 'toggle_blips':
                self.camio_player.enable_blips = not self.camio_player.enable_blips
                status = "enabled" if self.camio_player.enable_blips else "disabled"
                logger.info(f"Blips {status}")

            else:
                logger.warning(f"Unknown audio command type: {cmd_type}")

        except Exception as e:
            logger.error(f"Error executing command {command.command_type}: {e}", exc_info=True)
    
    def play_goodbye_blocking(self):
        """
        Play goodbye synchronously for cleanup. Returns player object.
        This bypasses the worker queue for shutdown scenarios.
        
        Returns:
            pyglet.media.Player: Player object to keep alive during playback
        """
        return self.camio_player.play_goodbye(blocking=True)

    def stop(self):
        """Signal the worker to stop."""
        logger.info("Stopping AudioWorker...")
        self.stop_event.set()


# ==================== Pose Worker ====================


class PoseWorker(threading.Thread):
    """
    Background worker thread for hand pose detection.

    This worker processes camera frames asynchronously to detect hand poses
    without blocking the main UI thread, enabling smooth video display.
    """

    def __init__(self, pose_detector, in_queue, lock, processing_scale=0.5,
                 stop_event=None):
        """
        Initialize the pose worker thread.

        Args:
            pose_detector: PoseDetectorMP instance for hand detection
            in_queue: Queue for receiving (frame, homography) tuples
            lock: Threading lock for synchronized access to results
            processing_scale (float): Scale factor for processing (smaller = faster)
            stop_event: Event to signal thread shutdown
        """
        super().__init__(daemon=True)
        self.pose_detector = pose_detector
        self.in_queue = in_queue
        self.lock = lock
        self.processing_scale = processing_scale
        self.observation = None
        self.previous_stamp = None
        self.latest = (None, None, None)  # (gesture_loc, status, annotated_image)
        self.running = True
        self.stop_event = stop_event

        logger.info(f"Initialized pose worker with scale {processing_scale}")

    def run(self):
        """Main worker loop - processes frames from queue."""
        while self.running and (self.stop_event is None or not self.stop_event.is_set()):
            try:
                frame, H, *metadata = self.in_queue.get(timeout=WorkerConfig.QUEUE_TIMEOUT)
                stamp = metadata[0] if metadata else None
                if stamp:
                    previous = self.previous_stamp
                    if (stamp.context is None or not stamp.fresh(time.monotonic())
                            or (previous and stamp.number <= previous.number)):
                        continue
                    reset = (not previous or previous.context != stamp.context
                             or stamp.captured - previous.captured > 0.75)
                    if hasattr(self.pose_detector, 'begin_frame'):
                        self.pose_detector.begin_frame(stamp.captured, reset)
                    self.previous_stamp = stamp
            except queue.Empty:
                continue

            # Run pose detection (downscaled processing inside)
            try:
                gesture_loc, gesture_status, annotated = self.pose_detector.detect(
                    frame, H, None, processing_scale=self.processing_scale, draw=True
                )
            except Exception as e:
                logger.error(f"Pose detection error: {e}")
                gesture_loc, gesture_status, annotated = None, None, None

            # Normalize gesture location to ensure consistent format
            gesture_loc = normalize_gesture_location(gesture_loc)

            # Update latest results with thread-safe lock
            with self.lock:
                self.latest = (gesture_loc, gesture_status, annotated)
                if stamp:
                    self.observation = Observation(
                        stamp, *self.latest, getattr(self.pose_detector, 'selected_hand', None))

    def stop(self):
        """Signal the worker to stop and exit."""
        logger.info("Stopping pose worker")
        self.running = False
        if self.stop_event is not None:
            self.stop_event.set()


class SIFTWorker(threading.Thread):
    """
    Background worker thread for SIFT-based template tracking.

    This worker handles template detection and validation asynchronously,
    allowing the main thread to focus on rendering and user interaction.
    """

    def __init__(self, sift_detector, in_queue, lock, stop_event=None, mirror=None):
        """
        Initialize the SIFT worker thread.

        Args:
            sift_detector: SIFTModelDetectorMP instance for template tracking
            in_queue: Queue for receiving grayscale frames
            lock: Threading lock for synchronized access to results
            stop_event: Event to signal thread shutdown
        """
        super().__init__(daemon=True)
        self.sift_detector = sift_detector
        self.in_queue = in_queue
        self.lock = lock
        self.running = True
        self.force_redetect = False
        # Seconds between validations. This used to read SIFT_RETRY_ATTEMPTS,
        # an attempt COUNT (3), so validation ran on the wrong cadence.
        self.validate_interval = SIFTConfig.VALIDATION_INTERVAL
        self._last_validation_ts = 0.0
        self.stop_event = stop_event

        # Whether captured frames get flipped; the main loop applies it at
        # capture, this worker settles it in auto mode. See src/core/mirror.py.
        self.mirror = mirror if mirror is not None else MirrorState(CameraConfig.MIRROR)
        self._last_mirror_check_ts = 0.0

        # Snapshot of the detector's tracking state, for consumers on other
        # threads. Read it only while holding self.lock.
        self.snapshot = TrackingSnapshot()
        self._generation = 0

        logger.info("Initialized SIFT worker")

    def run(self):
        """
        Main worker loop - processes frames for template detection/validation.

        If homography exists, performs periodic validation.
        If homography is missing or invalid, attempts full detection.
        """
        RETRIES = WorkerConfig.SIFT_RETRY_ATTEMPTS

        while self.running and (self.stop_event is None or not self.stop_event.is_set()):
            try:
                frame = self.in_queue.get(timeout=WorkerConfig.QUEUE_GET_TIMEOUT)
            except queue.Empty:
                continue

            try:
                if isinstance(frame, tuple):
                    frame, stamp = frame
                    if stamp.flipped != bool(self.mirror.flip) or not stamp.fresh(time.monotonic()):
                        continue
                frame = self._settle_mirror(frame)
                # If tracking is good and no force flag, do periodic validation
                if (not self.sift_detector.requires_homography) and (not self.force_redetect):
                    now = time.monotonic()
                    if now - self._last_validation_ts >= self.validate_interval:
                        self._last_validation_ts = now
                        # Thresholds default to SIFTConfig.VALIDATION_MIN_MATCHES
                        # and VALIDATION_POSITION_THRESHOLD.
                        valid = self.sift_detector.quick_validate_position(frame)
                        if not valid:
                            # Mark stale and proceed to re-detection
                            self.sift_detector.requires_homography = True
                            self.sift_detector.last_rect_pts = None
                            self.sift_detector.H = None
                            self._publish()
                        else:
                            self._publish()
                            continue

                # Need to detect/re-detect homography
                detected = False
                attempts = self._prepare_detection_attempts(frame)

                # Try detection with different preprocessing
                for attempt_img in attempts:
                    try:
                        retval, H, _ = self.sift_detector.detect(
                            attempt_img, force_redetect=self.force_redetect
                        )
                    except Exception as e:
                        logger.debug(f"Detection attempt failed: {e}")
                        retval, H = False, None

                    # Clear force flag after first attempt
                    if self.force_redetect:
                        self.force_redetect = False

                    if retval and H is not None:
                        detected = True
                        break

                # If preprocessing didn't work, try multiple retries with raw frame
                if not detected:
                    for _ in range(RETRIES):
                        try:
                            retval, H, _ = self.sift_detector.detect(
                                frame, force_redetect=False
                            )
                        except Exception as e:
                            logger.debug(f"Retry failed: {e}")
                            retval, H = False, None

                        if retval and H is not None:
                            break

                self._publish()

            except Exception as e:
                # _publish() is inside the try on purpose: a raise here used to
                # escape run(), killing the daemon thread with no log while the
                # main loop kept redrawing the last snapshot forever.
                logger.error(f"SIFT worker error: {e}")

    def _settle_mirror(self, frame):
        """
        In auto mode, until decided: compare map matches in the frame as
        captured and flipped (at most once a second, it costs two SIFT passes).
        Frames queued before the decision arrive unflipped, so a frame is
        flipped here if the decision says it should have been.
        """
        if self.mirror.decided:
            return frame
        now = time.monotonic()
        if now - self._last_mirror_check_ts < WorkerConfig.MIRROR_CHECK_INTERVAL:
            return frame
        self._last_mirror_check_ts = now
        flipped = cv.flip(frame, 1)
        try:
            plain_n = self.sift_detector.count_good_matches(frame)
            flipped_n = self.sift_detector.count_good_matches(flipped)
        except Exception as e:  # never let the mirror check block map detection
            logger.warning(f"Mirror check failed: {e}")
            return frame
        logger.debug(f"Mirror check: as captured {plain_n}, flipped {flipped_n}")
        if self.mirror.decide(plain_n, flipped_n) and self.mirror.flip:
            detector = self.sift_detector
            detector.H = detector.last_rect_pts = None
            detector.requires_homography = True
            self.force_redetect = True
            self._publish()
            return flipped
        return frame

    def _prepare_detection_attempts(self, frame):
        """
        Prepare multiple versions of the frame with different preprocessing.

        Args:
            frame (numpy.ndarray): Original grayscale frame

        Returns:
            list: List of preprocessed frames to try for detection
        """
        attempts = [frame]

        # CLAHE (Contrast Limited Adaptive Histogram Equalization)
        try:
            clahe = cv.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            attempts.append(clahe.apply(frame))
        except Exception as e:
            logger.debug(f"CLAHE preprocessing failed: {e}")

        # Gaussian blur
        try:
            attempts.append(cv.GaussianBlur(frame, (5, 5), 0))
        except Exception as e:
            logger.debug(f"Blur preprocessing failed: {e}")

        return attempts

    def _publish(self):
        """
        Copy the detector's tracking state into a fresh snapshot.

        Runs on the worker thread, which is the only thread allowed to read the
        detector's attributes. The homography_updated flag is consumed here and
        converted into a monotonic counter, so no consumer has to clear it.

        Every attribute is read bare: SIFTModelDetectorMP.__init__ defines all
        of them, so a missing one is a broken contract that should show up in
        the log rather than be papered over with a default that yields a
        plausible but wrong snapshot. run()'s except Exception covers the call.
        """
        d = self.sift_detector

        if d.homography_updated:
            self._generation += 1
            d.homography_updated = False

        snapshot = TrackingSnapshot(
            H=None if d.requires_homography else d.H,
            flipped=bool(self.mirror.flip),
            rect_pts=None if d.requires_homography else d.last_rect_pts,
            tracking=not d.requires_homography,
            age=d.frames_since_last_detection,
            status_text=d.get_tracking_status(),
            detect_generation=self._generation,
        )

        with self.lock:
            self.snapshot = snapshot

    def trigger_redetect(self):
        """Manually trigger re-detection of the template."""
        logger.info("Manual re-detection triggered")
        self.force_redetect = True

    def stop(self):
        """Signal the worker to stop and exit."""
        logger.info("Stopping SIFT worker")
        self.running = False
        if self.stop_event is not None:
            self.stop_event.set()


"""
Audio playback components for Simple CamIO.

This module handles all audio-related functionality including ambient sounds,
sound effects, and zone-based audio descriptions.

HEADLESS MODE SUPPORT:
For Raspberry Pi or other headless systems without X11, this module falls back
to pygame, which needs no display for audio.

pyglet is preferred when available, but pyglet.media cannot be imported without
a display: it pulls in pyglet.gl, which creates a shadow window. So the display
is probed first and pyglet.media is left unimported when there is none -
importing it and catching the failure also works, but leaves behind an atexit
hook that raises the same error again during interpreter shutdown.
"""

import logging
import queue
import threading

from src.config import TTSConfig
from src.tts import engine, model_audio

logger = logging.getLogger(__name__)

# Backend selection: pyglet when a display is reachable, else pygame.
AUDIO_BACKEND = None
USE_PYGLET = False
USE_PYGAME = False


def _display_reachable():
    """
    Whether pyglet can open a display, which its media stack requires.

    Probed via pyglet.display, which is cheap and creates no window, so
    pyglet.media stays unimported when the answer is no. DISPLAY is read, never
    written: setting it here would change the whole process's environment as a
    side effect of importing this module.
    """
    try:
        import pyglet.display
        pyglet.display.get_display()
        return True
    except Exception as e:
        logger.info(f"No display available for pyglet ({e})")
        return False


def _init_pygame():
    """Initialize the pygame mixer. Returns True on success."""
    global USE_PYGAME, AUDIO_BACKEND
    try:
        import pygame
        # Audio only - no display, no video subsystem.
        pygame.mixer.pre_init(frequency=22050, size=-16, channels=2, buffer=512)
        pygame.mixer.init()
        USE_PYGAME = True
        AUDIO_BACKEND = 'pygame'
        logger.info("Audio backend: pygame (headless compatible)")
        return True
    except Exception as e:
        logger.error(f"Failed to initialize pygame: {e}")
        return False


if _display_reachable():
    try:
        import pyglet.media
        USE_PYGLET = True
        AUDIO_BACKEND = 'pyglet'
        logger.info("Audio backend: pyglet")
    except Exception as e:
        logger.warning(f"Display is reachable but pyglet.media failed to load: {e}")
        _init_pygame()
else:
    _init_pygame()

if AUDIO_BACKEND is None:
    logger.warning("=" * 60)
    logger.warning("WARNING: No audio backend available! Audio will not work.")
    logger.warning("Install pygame for headless audio: pip install pygame")
    logger.warning("Or provide a display: xvfb-run python simple_camio.py --headless")
    logger.warning("=" * 60)


def decode_sound(path):
    """Decode a clip with the active backend without playing or synthesizing it."""
    if USE_PYGLET:
        import pyglet.media
        return pyglet.media.load(path, streaming=False)
    if USE_PYGAME:
        import pygame
        return pygame.mixer.Sound(path)
    return None


class AmbientSoundPlayer:
    """
    Player for looping ambient background sounds.

    This class manages a single looping audio track with volume control,
    typically used for ambient sounds like crickets or heartbeat.
    Supports both pyglet and pygame backends.
    """

    def __init__(self, soundfile):
        """
        Initialize the ambient sound player.

        Args:
            soundfile (str): Path to the audio file to play
        """
        self.soundfile = soundfile
        self.volume = 1.0
        
        self.player = self.sound = None
        if not soundfile or not model_audio.usable(soundfile):
            logger.warning("Missing ambient sound: %s", soundfile)
            return
        try:
            self._load_ambient(soundfile)
        except Exception as error:
            logger.warning("Could not load ambient sound %s: %s", soundfile, error)
            self.sound = self.player = None

    def _load_ambient(self, soundfile):
        if USE_PYGLET:
            import pyglet.media
            self.sound = pyglet.media.load(soundfile, streaming=False)
            self.player = pyglet.media.Player()
            self.player.queue(self.sound)
            self.player.eos_action = 'loop'
            self.player.loop = True
            logger.debug(f"Initialized pyglet ambient sound player with {soundfile}")
        elif USE_PYGAME:
            import pygame
            self.sound = pygame.mixer.Sound(soundfile)
            self.player = None
            self._playing = False
            logger.debug(f"Initialized pygame ambient sound player with {soundfile}")
        else:
            logger.warning(f"No audio backend - ambient sound not loaded: {soundfile}")
            self.sound = None
            self.player = None

    def set_volume(self, volume):
        """
        Set the playback volume.

        Args:
            volume (float): Volume level between 0.0 and 1.0
        """
        if 0 <= volume <= 1:
            self.volume = volume
            if USE_PYGLET and self.player:
                self.player.volume = volume
            elif USE_PYGAME and self.sound:
                self.sound.set_volume(volume)
            logger.debug(f"Set volume to {volume}")

    def play_sound(self):
        """Start playing the ambient sound if not already playing."""
        if USE_PYGLET and self.player:
            if not self.player.playing:
                self.player.play()
                logger.debug("Started pyglet ambient sound playback")
        elif USE_PYGAME and self.sound:
            if not self._playing:
                # Set volume before playing (pygame requirement)
                self.sound.set_volume(self.volume)
                self.sound.play(loops=-1)  # -1 means loop forever
                self._playing = True
                logger.debug(f"Started pygame ambient sound playback at volume {self.volume}")

    def pause_sound(self):
        """Pause the ambient sound if currently playing."""
        if USE_PYGLET and self.player:
            if self.player.playing:
                self.player.pause()
                logger.debug("Paused pyglet ambient sound playback")
        elif USE_PYGAME and self.sound:
            if self._playing:
                self.sound.stop()
                self._playing = False
                logger.debug("Stopped pygame ambient sound playback")


class ZoneAudioPlayer:
    """
    Manages audio playback for interactive zones on the map.

    This class handles playing audio descriptions when users interact with
    different zones, including blip sounds for zone transitions and
    descriptive audio for each hotspot.
    Supports both pyglet and pygame backends.
    """

    def __init__(self, model):
        """
        Initialize the zone audio player.

        Args:
            model (dict): Map model configuration containing audio file paths
        """
        self.model = model
        self.prev_zone_name = ''
        self.prev_zone_moving = -1
        self.curr_zone_moving = -1
        self.sound_files = {}
        self.detail_files = {}
        self.hotspots = {}
        self.enable_blips = False

        if USE_PYGLET:
            import pyglet.media
            self.player = pyglet.media.Player()
        else:
            self.player = None
        self.welcome_player = None
        self.goodbye_player = None
        self.current_channel = None

        self._cancel = threading.Event()
        self._ready = queue.SimpleQueue()
        self._generator = None
        self._description_requested = False
        todo = self._missing_entries()

        self.blip_sound = self._load_sound(self.model.get('blipsound'), 'blip sound')
        self.map_description = self._load_sound(
            self.model.get('map_description'), 'map description')
        self.have_played_description = self.map_description is None
        self.welcome_message = self._load_sound(
            self.model.get('welcome_message'), 'welcome message')
        self.goodbye_message = self._load_sound(
            self.model.get('goodbye_message'), 'goodbye message')

        # Load audio files for each hotspot
        self._load_hotspot_audio()
        if todo:
            self._generator = threading.Thread(target=self._synthesize_missing,
                                               args=(todo,), name='Narration', daemon=True)
            self._generator.start()

        logger.info(f"Initialized zone audio player ({AUDIO_BACKEND}) with {len(self.hotspots)} hotspots")

    def _missing_entries(self):
        """Resolve cached recordings synchronously, including with fallback off."""
        entries = model_audio.narration_entries(self.model)
        conflicts = model_audio.conflicting_outputs(entries)
        for path in sorted(conflicts):
            logger.warning(f'Ambiguous narration output {path}; skipping synthesis and reuse')
        model_audio.use_generated_audio(self.model)
        if not TTSConfig.RUNTIME_FALLBACK:
            return []

        todo = [entry for entry in model_audio.pending(entries)
                if model_audio.output_path(entry) not in conflicts]
        return todo

    def _synthesize_missing(self, todo):
        """Worker owns disk writes only. Entries and jobs are immutable."""
        jobs = {engine.SynthesisJob(e.text, model_audio.output_path(e)): e for e in todo}

        def ready(done, total, job):
            self._ready.put((jobs[job], str(job.output_path)))

        try:
            engine.synthesize(list(jobs), progress=ready, cancel=self._cancel)
        except engine.TTSUnavailable as error:
            logger.warning("Cannot synthesize missing narration: %s", error)
        except Exception:
            logger.exception("Synthesis failed")

    def poll_narration(self):
        """Called by AudioWorker, serialized with playback and channel changes."""
        while not self._cancel.is_set():
            try:
                entry, path = self._ready.get_nowait()
            except queue.Empty:
                break
            clip = self._load_sound(path, entry.label)
            if clip is None:
                continue
            if USE_PYGAME:
                clip.set_volume(getattr(self, 'zone_volume', 1.0))
            if entry.kind == 'map_description':
                self.model['map_description'] = path
                self.map_description = clip
                self.have_played_description = False
                if self._description_requested:
                    self.play_description()
                continue
            hotspot = self.model['hotspots'][entry.index]
            key = int.from_bytes(bytes(hotspot['color']), 'big')
            if entry.kind == 'detail':
                self.detail_files[key] = clip
            else:
                hotspot['audioDescription'] = path
                self.sound_files[key] = clip
                if self.prev_zone_name == hotspot['textDescription']:
                    self.prev_zone_name = None

    def close_narration(self):
        self._cancel.set()
        if self._generator:
            self._generator.join(timeout=1.0)

    def _load_sound(self, path, label=None):
        """
        Load one audio file with whichever backend is active.

        Args:
            path (str): Path to the audio file.
            label (str, optional): Name to use in log messages.

        Returns:
            The backend's sound object, or None when the path is empty, the file is
            absent, or no backend is available. Callers must tolerate None: one
            silent clip is survivable where an exception would end the session.
        """
        if not path:
            return None

        label = label or path
        if not model_audio.usable(path):
            logger.warning(f"Audio file not found: {path}")
            return None

        try:
            return decode_sound(path)
        except Exception as e:
            logger.error(f"Could not load {label}: {e}")
        return None

    def _load_hotspot_audio(self):
        """Load audio files for all hotspots defined in the model."""
        for hotspot in self.model['hotspots']:
            # Create unique key from color
            key = (hotspot['color'][2] +
                   hotspot['color'][1] * 256 +
                   hotspot['color'][0] * 256 * 256)

            self.hotspots[key] = hotspot

            sound = self._load_sound(
                hotspot.get('audioDescription'), hotspot.get('textDescription'))
            if sound is not None:
                self.sound_files[key] = sound

            if hotspot.get('detailAudio'):
                detail = self._load_sound(
                    hotspot['detailAudio'], f"{hotspot.get('textDescription')} (detail)")
                if detail is not None:
                    self.detail_files[key] = detail

    def set_zone_volume(self, volume):
        """
        Set the volume for zone audio playback (descriptions, welcome, goodbye).
        
        Args:
            volume (float): Volume level between 0.0 and 1.0
        """
        if not 0 <= volume <= 1:
            logger.warning(f"Invalid volume {volume}, must be between 0.0 and 1.0")
            return
            
        # Note: For pygame, volumes are set per-sound when playing
        # For pyglet, we'll store the volume to apply when playing
        self.zone_volume = volume
        
        # Set volume for all loaded zone sounds
        if USE_PYGAME:
            if self.blip_sound:
                self.blip_sound.set_volume(volume * 0.3)  # Blips quieter than descriptions
            if hasattr(self, 'map_description') and self.map_description:
                self.map_description.set_volume(volume)
            if self.welcome_message:
                self.welcome_message.set_volume(volume)
            if self.goodbye_message:
                self.goodbye_message.set_volume(volume)
            for sound in [*self.sound_files.values(), *self.detail_files.values()]:
                sound.set_volume(volume)
        
        logger.debug(f"Set zone audio volume to {volume}")

    def play_description(self):
        """Play the map description audio (only once)."""
        self._description_requested = True
        if not self.have_played_description:
            if USE_PYGLET:
                self.player = self.map_description.play()
            elif USE_PYGAME:
                self.current_channel = self.map_description.play()
            self.have_played_description = True
            logger.info("Playing map description")

    def play_welcome(self):
        """Play the welcome message."""
        if not self.welcome_message:
            return
        if USE_PYGLET:
            # Stop previous welcome if still playing
            if self.welcome_player and self.welcome_player.playing:
                self.welcome_player.pause()
                self.welcome_player.delete()
            self.welcome_player = self.welcome_message.play()
        elif USE_PYGAME:
            self.welcome_message.play()
        logger.info("Playing welcome message")

    def play_goodbye(self, blocking=False):
        """
        Play the goodbye message.
        
        Args:
            blocking (bool): If True, returns player object for caller to manage.
                           If False (default), plays asynchronously.
        
        Returns:
            pyglet.media.Player or None: Player object if blocking=True, else None
        """
        if not self.goodbye_message:
            return
        if USE_PYGLET:
            # Stop previous goodbye if still playing
            if self.goodbye_player and self.goodbye_player.playing:
                logger.info("Stopping previous goodbye player")
                self.goodbye_player.pause()
                self.goodbye_player.delete()
            
            try:
                player = self.goodbye_message.play()
                logger.info("Playing goodbye message")
                if blocking:
                    return player
                else:
                    self.goodbye_player = player
                    return None
            except Exception as e:
                logger.error(f"Error starting goodbye player: {e}", exc_info=True)
                raise
        elif USE_PYGAME:
            self.goodbye_message.play()
            logger.info("Playing goodbye message (pygame)")
            return None
        
        return None
    
    def stop_all(self):
        """
        Stop all currently playing audio.
        
        Stops zone audio, welcome, goodbye, description, and blips.
        """
        self.close_narration()
        logger.info("Stopping all ZoneAudioPlayer sounds...")
        
        if USE_PYGLET:
            # Stop main zone player
            try:
                if self.player and self.player.playing:
                    self.player.pause()
                    self.player.delete()
            except Exception as e:
                logger.debug(f"Error stopping main player: {e}")
            
            # Stop welcome player
            try:
                if self.welcome_player and self.welcome_player.playing:
                    self.welcome_player.pause()
                    self.welcome_player.delete()
            except Exception as e:
                logger.debug(f"Error stopping welcome player: {e}")
            
            # Stop goodbye player
            try:
                if self.goodbye_player and self.goodbye_player.playing:
                    self.goodbye_player.pause()
                    self.goodbye_player.delete()
            except Exception as e:
                logger.debug(f"Error stopping goodbye player: {e}")
        
        elif USE_PYGAME:
            import pygame
            pygame.mixer.stop()  # Stop all channels
            logger.debug("Stopped all pygame mixer channels")

    def convey(self, zone, status):
        """
        Play audio based on zone interaction.

        Args:
            zone (int): Zone ID that the user is interacting with
            status (str): Interaction status ('moving', 'still', 'double_tap', etc.)
        """
        # Handle moving status with blip sounds
        if status == "moving":
            self._handle_moving_zone(zone)
            return

        # Ignore invalid zones
        if zone not in self.hotspots:
            self.prev_zone_name = None
            return

        # Get zone name and play audio if zone changed. A double-tap is an
        # explicit "say that again", so it ignores the change check - otherwise
        # the one gesture meant for repeating a zone could never repeat it.
        # A zone with a detail sentence (<map>.details.json) speaks that on a
        # double-tap instead of repeating its name.
        zone_name = self.hotspots[zone]['textDescription']
        changed_id = getattr(self, 'previous_zone', zone) != zone
        self.previous_zone = zone
        if status == 'double_tap' and zone in self.detail_files:
            self._play_zone_detail(zone)
            self.prev_zone_name = zone_name
        elif status == 'double_tap' or changed_id or self.prev_zone_name != zone_name:
            self._play_zone_audio(zone)
            self.prev_zone_name = zone_name

    def _handle_moving_zone(self, zone):
        """
        Handle audio for moving through zones (play blip sound).

        Args:
            zone (int): Current zone ID
        """
        if (self.curr_zone_moving != zone and
            self.prev_zone_moving == zone and
            self.enable_blips and self.blip_sound):

            if USE_PYGLET:
                if self.player and self.player.playing:
                    self.player.delete()
                try:
                    self.player = self.blip_sound.play()
                    logger.debug(f"Playing blip for zone {zone}")
                except Exception as e:
                    logger.error(f"Cannot play blip sound: {e}")
            elif USE_PYGAME:
                self.blip_sound.play()
                logger.debug(f"Playing blip for zone {zone}")

            self.curr_zone_moving = zone

        self.prev_zone_moving = zone

    def _play_zone_audio(self, zone):
        """
        Play the audio description for a specific zone.

        Args:
            zone (int): Zone ID to play audio for
        """
        self._play_clip(zone, self.sound_files, 'audio')

    def _play_zone_detail(self, zone):
        """Play the zone's detail sentence (double-tap)."""
        self._play_clip(zone, self.detail_files, 'detail')

    def _play_clip(self, zone, sounds, kind):
        """Replace only the narration channel and leave ambient audio playing."""
        if zone not in sounds:
            return
        try:
            if USE_PYGLET:
                if self.player:
                    self.player.pause()
                    self.player.delete()
                self.player = sounds[zone].play()
            elif USE_PYGAME:
                if self.current_channel:
                    self.current_channel.stop()
                self.current_channel = sounds[zone].play()
        except Exception as error:
            logger.error("Cannot play zone %s: %s", kind, error)

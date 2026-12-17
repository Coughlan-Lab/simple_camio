Simple CamIO 2D

Description: Simple CamIO 2D is a Python version of CamIO specialized to a flat, rectangular model such as a tactile map. This version relies on finger/hand tracking rather than the use of a stylus.

## Features

- **Hand Tracking**: MediaPipe-based hand pose detection with adaptive thresholds
- **Tap Detection**: Multi-modal tap recognition (Z-depth, angle, palm plane penetration)
- **Double-Tap Support**: Reliable double-tap detection for triggering actions
- **Spatial Audio**: Zone-based audio feedback with ambient soundscapes
- **SIFT Tracking**: Robust map tracking using SIFT/ORB feature matching
- **Threaded Architecture**: Non-blocking camera capture and display
- **Data Collection**: Automatic collection of tap detection data for classifier training
- **Headless Mode**: Run without display window - perfect for Raspberry Pi daemon deployment
- **Low-Power Sleep**: Drops to 1 FPS once the map is tracked and no hand has been seen for a while

## Data Collection and Classifier Training

Simple CamIO can now automatically collect tap detection data while you use the program. This allows you to train the tap classifier on your real-world usage patterns for improved accuracy!

**Quick Start:**

1. Run with collection enabled: `python simple_camio.py --collect-tap-data`
2. Perform taps as usual - data is collected automatically
3. Train on your data: `python -m src.tap_classifier.train_tap_classifier --train-from-collected --data-dir data/tap_dataset`

For detailed instructions, see [DATA_COLLECTION_GUIDE.md](src/tap_classifier/DATA_COLLECTION_GUIDE.md).

## Web CamIO and SIM bundles (experimental)

Open a Web CamIO `.camio` file or a SIM `_bundle.zip` directly. The reader
follows the layout in the [SIM exporter](https://sim.acad.ucsc.edu/sim.bundle.js).
Tests use synthetic packages. Original partner exports still need verification.

```sh
python -m src.map_reader --input1 School_bundle.zip --allow-missing-audio --profile
python -m src.map_reader --input1 School_bundle.zip --check-audio
python simple_camio.py --input1 School_bundle.zip
python simple_camio.py --input1 School.camio
```

The first check allows missing narration before synthesis. The second requires
all clips and asks the active backend to decode each one without playback.
See the [Pi deployment checks](RASPBERRY_PI_DAEMON.md#web-camio-and-sim-on-pi-4)
for cache timing, service configuration and physical tests.

### Supported inputs

- The outer SIM ZIP must have one `.camio` member and may contain SVG files.
  The reader ignores SVGs. The inner package contains `data.json` (up to 1 MiB),
  `template.png`, `colorMap.png` (up to 16 MiB each) and referenced recordings.
  Each ZIP must be stored or deflated, with no encryption, ZIP64 or comments.
  Limits per layer are 128 MiB on disk and expanded, 1100 entries and a
  256 KiB central directory.
- JSON needs a `metadata` object and 1–1000 `hotspots`. Each hotspot needs a
  nonempty `title` and a unique RGB integer triple in `color`. The optional
  `description` supplies detailed narration. IDs follow list order, so repeated
  titles have separate audio paths. Web options do not override local settings.
- Use matching 8-bit PNG dimensions up to 8 million pixels and 8192 pixels
  per side. Templates with transparency are composited onto white paper.
  The mask must be opaque with white background. Keep at least one exact
  pixel per zone. The reader turns black outlines and thin undeclared shades
  into white background. It rejects a 5×5 block of unknown nonblack colors.
  Check small rooms and edges on the print. No physical scale is inferred.
  The existing 20-pixel double-tap tolerance applies without calibration.
- A nonempty `sound` must be an exact, relative archive path such as
  `sounds/room.wav`. PCM WAV is validated. MP3, OGG and FLAC playback depends
  on the audio backend and codecs. Each recording may be up to 16 MiB and
  copied recordings up to 80 MiB total, counting shared clips per zone.
  Missing references are rejected. Leave `sound` empty or omit it for
  [optional runtime synthesis](docs/tts-setup.md). Without Piper, embedded
  and cached clips play and missing speech remains silent. Preflight without
  `--allow-missing-audio` reports missing clips without generating them.
  The offline generation CLI still requires native JSON.

### Local cache

The original archive stays unchanged. The reader stores map content and
speech under `$XDG_CACHE_HOME/simple-camio` (default `~/.cache/simple-camio`).
Set `CAMIO_CACHE_DIR` to a writable private parent folder to relocate it, or
set `CAMIO_CACHE_DIR=""` to use temporary files. A service account needs its
own writable directory for persistence. Python callers should keep the model
alive until playback stops and call `model.close()` to release temporary files.

Changing archive bytes, input format, adapter cache version, voice name or
speech subdirectory selects a new entry. The reader verifies immutable assets
by SHA-256 and rebuilds incomplete entries. Generated WAVs use the normal
audio validation. There is no automatic eviction. With CamIO stopped, remove
the cache directory to reclaim space or refresh a voice replaced under the
same name. Native JSON maps bypass this cache.

## Native JSON models

- Firstly, There needs to be a json file that defines a model, that is it describes the components of an interactive map.  It contains the filenames of the various components of a model, as well as other important information such as the hotspot dictionary.  An example we recommend using as reference is `models/UkraineMap/UkraineMap.json`.

- Secondly, we require a printed map with text features along all four edges. An image of this map should be included, with its filename being specified in the element "template_image" of the model dictionary of the input json file.  We recommend using `models/UkraineMap/template.png` as an example to print out.

- Next, we require a digital version of the map that represents hotspot zones with unique indices as in `models/UkraineMap/UkraineMap.png`, and this filename should be specified in the element "filename" of the model dictionary of the input json file. Each index is a specific (R,G,B) color value. The image dimensions should match that of the template image. 

- Sound files, as named in the hotspots dictionary in the supplied json file, should be placed in the appropriate folder, as specified in the hotspots dictionary. The hotspots dictionary maps the zone index (from the zone map) to the sound file.

- Python 3.9+ installed with the required libraries specified in `requirements.txt`:
  - `mediapipe>=0.10.14,<0.10.22`
  - `numpy>=1.19.5,<1.27`
  - `scipy>=1.5.4,<2.0`
  - `opencv-contrib-python>=4.5.5.64,<5.0.0`
  - `pyglet>=1.5.0,<3.0.0`

For best performance, we recommend the camera sit above the map to get a fronto-parallel view as much as possible. The camera should have an unobstructed view of the 4 sides of the map, and the hand should be held such that the camera can clearly view it. The map should be close enough to the camera to take up most of the space in the camera image (so it is well resolved), but sufficient space (roughly 20 cm) between the map and the edges of the image should be available to ensure reliable finger/hand tracking even when the user is pointing to a feature near an edge of the map.

## Running Simple CamIO

### Maps exported by the existing maker

The reader accepts the maker's existing loose-file export. Put all four downloads
in one map folder, keeping their filenames:

```text
MyMap/
├── MyMap.json                # Runtime model
├── MyMap.png                 # RGB zone mask
├── template.png              # Source image; extension follows the original
├── MyMap.camio-project.json  # Editable maker project
└── Audio/tts/                # Generated zone-<id>.wav narration
```

The folder can be outside the application and can be renamed or moved intact.
For example, `models/MyMap/Audio/tts/zone-1.wav` in the exported JSON resolves
inside the folder containing that JSON. The reader passes absolute paths to
CamIO in memory; it does not rewrite the JSON. Application sounds such as
`MP3/welcome_message.mp3` resolve from the installed application directory.

Run these commands from the fork directory, using your Python environment:

```bash
# Check images, zone colors and shared sounds before creating narration
venv-tts/bin/python -m src.map_reader --input1 /path/MyMap/MyMap.json --allow-missing-audio

# Generate missing narration; use the actual installed Piper executable
venv-tts/bin/python -m src.tts.generate_audio --input1 /path/MyMap/MyMap.json --piper-bin venv-tts/bin/piper

# Check the completed map, including narration files
venv-tts/bin/python -m src.map_reader --input1 /path/MyMap/MyMap.json

# Start the main application; it uses the reader automatically
venv-tts/bin/python simple_camio.py --input1 /path/MyMap/MyMap.json --camera 0
```

An empty map description disables its audio reference in memory. Zone identity
comes from the maker's `zone-N` audio filename and color-linked navigation nodes.
Existing audio can also be found by a unique filename stem, then by a unique
normalized zone label. Ambiguous matches stop loading with an error. Arbitrary
renaming of image files or unrelated audio names cannot be inferred reliably.
Keep the maker filenames for the normal workflow. PNG and JPEG are supported;
other source formats depend on the installed OpenCV decoder.

For the maker's normal `Audio/tts/*.wav` output, generating narration preserves
the JSON bytes, including its original `models/<name>/...` paths. Legacy models
that need a different generated audio format or directory retain the TTS CLI's
path-update behavior. See [integration status and review findings](docs/map-reader-integration.md).

To run with the default map (UkraineMap):
```powershell
python simple_camio.py
```

To run with a custom map:
```powershell
python simple_camio.py --input1 models/UkraineMap/UkraineMap.json
```

To pick a camera explicitly instead of auto-detecting one:
```bash
python simple_camio.py --camera 0
```
Auto-detection probes `/dev/video*` in order, which is slow and ambiguous: a
single USB webcam often registers as two nodes. Always pass `--camera` for
unattended runs.

To run in headless mode (no display window, suitable for Raspberry Pi daemon):
```bash
# Without a display, use pygame
python simple_camio.py --headless --camera 0

# To use pyglet with a virtual display
xvfb-run -a python simple_camio.py --headless --camera 0 --input1 models/CnapMap/CnapFirstFloor.json

# Or against an existing display
DISPLAY=:0 python simple_camio.py --headless --camera 0
```
Stop it with Ctrl+C or `SIGTERM`; both run the full shutdown (workers joined,
camera released, goodbye message played).

With no reachable display, CamIO tries pygame. The supplied systemd
unit uses xvfb for pyglet. Both need access to an audio output.

See [RASPBERRY_PI_DAEMON.md](RASPBERRY_PI_DAEMON.md) for detailed instructions on running as a Linux daemon/service.

### Keyboard Controls

While running:
- Press **`h`** to manually re-detect the map (reset homography)
- Press **`b`** to toggle zone transition blips on/off
- Press **`q`** or **`ESC`** to quit the application

## Usage Instructions

To use, simply make a pointing gesture by extending the index finger out and curling in the other fingers.  The area on the map indicated under the tip of the index finger will be dictated aloud.  The hand should be kept flat against the surface with the finger jutting out rather than the hand being held up above the map with the finger pointed down.
![](img/pointing_yes.jpg) ![](img/pointing_no.jpg)

## Installation

### Prerequisites
- Python 3.9 or higher
- A webcam or USB camera
- A printed tactile map with clear corner features

### Installation Steps

1. **Clone the repository:**
   ```powershell
   git clone https://github.com/samaranin/simple_camio.git
   cd simple_camio
   ```

2. **Create a virtual environment (recommended):**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Verify installation:**
   ```powershell
   python -c "from src.detection import CombinedPoseDetector, SIFTModelDetectorMP; print('Installation successful!')"
   ```

## Project Structure

```
simple_camio/
├── simple_camio.py           # Main entry point (clean, UI-focused)
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── ARCHITECTURE.md           # Detailed architecture documentation
├── LAUNCH_GUIDE.md          # Launch instructions
│
├── src/                     # Source code package
│   ├── __init__.py
│   ├── config.py           # Centralized configuration
│   │
│   ├── core/               # Core components
│   │   ├── utils.py        # Utility functions
│   │   ├── workers.py      # Background worker threads (Pose, SIFT, Audio)
│   │   ├── interaction_policy.py  # Zone mapping logic
│   │   ├── camera_thread.py       # Non-blocking camera capture
│   │   └── display_thread.py      # Non-blocking display rendering
│   │
│   ├── detection/          # Detection & tracking
│   │   ├── pose_detector.py      # Hand tracking and tap detection
│   │   ├── sift_detector.py      # SIFT-based map tracking
│   │   └── gesture_detection.py  # Movement filtering
│   │
│   ├── audio/              # Audio playback
│   │   └── audio.py        # Audio players
│   │
│   ├── ui/                 # User interface
│   │   └── display.py      # Drawing and overlays
│   │
│   └── tap_classifier/     # ML tap classification
│       ├── train_tap_classifier.py
│       ├── tap_classifier.py
│       ├── DATA_COLLECTION_GUIDE.md
│       └── TAP_CLASSIFIER_README.md
│
├── models/                  # Map configurations
│   ├── UkraineMap/         # Default map (central Kyiv)
│   ├── CnapMap/            # CNAP first floor plan
│   └── Heart/              # Anatomical heart model
│
├── data/
│   └── tap_dataset/        # Collected tap data for training
│
├── tests/                  # Unit tests (future)
```

## Advanced Features

### Tap Classifier Training

Train the tap classifier on synthetic data:
```powershell
python -m src.tap_classifier.train_tap_classifier --train --samples 1000
```

Train from your collected real-world data. This starts from the default weights
and replaces `models/tap_model.json`; add `--resume` to continue training the
model that is already there instead:
```powershell
python -m src.tap_classifier.train_tap_classifier --train-from-collected --data-dir data/tap_dataset
python -m src.tap_classifier.train_tap_classifier --train-from-collected --resume --data-dir data/tap_dataset
```

Evaluate the trained model:
```powershell
python -m src.tap_classifier.train_tap_classifier --evaluate
```

For more details, see [TAP_CLASSIFIER_README.md](src/tap_classifier/TAP_CLASSIFIER_README.md).

### Configuration

All tunable parameters are centralized in `src/config.py`:
- `CameraConfig` - Camera settings, processing scale, threaded capture/display options
- `TapDetectionConfig` - Tap detection thresholds and hand size scaling
- `SIFTConfig` - SIFT feature matching parameters
- `MediaPipeConfig` - MediaPipe hand tracking settings
- `AudioConfig` - Audio volume settings
- `UIConfig` - UI overlay settings
- `WorkerConfig` - Worker thread settings

**Performance Tuning:**
- Enable `USE_THREADED_CAPTURE=True` for non-blocking camera capture
- Enable `USE_THREADED_DISPLAY=True` for non-blocking display (recommended for high FPS)
- Adjust `DISPLAY_FRAME_SKIP` to control display rate (less critical with threaded display)

**Runtime overrides:**

A handful of settings can be changed at runtime instead of by editing
`src/config.py`, via a CLI flag or a `CAMIO_*` environment variable. A flag
wins over its environment variable, which wins over the class default:

| Flag | Environment variable | Overrides |
| --- | --- | --- |
| `--headless` | `CAMIO_HEADLESS=1` | `CameraConfig.HEADLESS` |
| `--resolution WxH` | `CAMIO_RESOLUTION=WxH` | `CameraConfig.DEFAULT_WIDTH`/`DEFAULT_HEIGHT` |
| `--camera-backend {any,dshow,msmf,v4l2}` | `CAMIO_CAMERA_BACKEND=...` | `CameraConfig.BACKEND` |
| `--collect-tap-data` | `CAMIO_COLLECT_TAP_DATA=1` | `TapDetectionConfig.COLLECT_TAP_DATA` |
| `--log-level {DEBUG,INFO,WARNING,ERROR}` | `CAMIO_LOG_LEVEL=...` | the root logger's level |

Run `python simple_camio.py --help` for the full flag list.

## Zone narration

**Generate missing audio before deployment.** A fresh clone includes zone
recordings for UkraineMap, CnapMap and Heart. Their map overviews and the
15 names and 15 detail clips for SolarSystem need generation or copying.
SolarSystem has no overview text. Git ignores generated WAVs.

Install [Piper and the Ukrainian voice](docs/tts-setup.md) on the build
machine. Run this command for each model you deploy.

```bash
python -m src.tts.generate_audio --input1 models/SolarSystem/SolarSystem.json
```

Existing recordings and valid generated clips are reused. Use `--force`
after editing narration text. The CLI updates legacy paths when needed
after successful generation. Standard editor paths stay unchanged.
Copy the model folder including its audio to the device.

CamIO plays available clips without Piper. With `TTSConfig.RUNTIME_FALLBACK`
enabled (the default), a background worker tries to generate missing clips
when Piper and its local voice are available. Missing clips stay silent
until ready. Runtime leaves the JSON untouched.

Point to hear a zone. Double-tap or hold the index and middle fingers over
one zone for at least 0.4 seconds and three distinct observations to request
its detail sentence. Without a detail clip, CamIO repeats the zone name.
A tap just outside a zone may reuse a hit within 1.5 seconds and 1 cm
(20 mask pixels on maps without calibration).

## Troubleshooting

**Map not detected:**
- Ensure good lighting conditions
- Check that the template image matches your physical map
- Press `h` to manually trigger re-detection
- Adjust `SIFT_CONTRAST_THRESHOLD` in `SIFTConfig`

**Taps not detected:**
- Verify your pointing gesture (flat hand, extended index finger)
- Enable debug logging: `python simple_camio.py --log-level DEBUG`
- Check `scale_factor` values in logs (should be 0.35-1.0)
- Try collecting real-world data and retraining the classifier

**Performance issues:**
- Enable threaded capture: `USE_THREADED_CAPTURE=True` in `CameraConfig`
- Enable threaded display: `USE_THREADED_DISPLAY=True` in `CameraConfig`
- Lower `POSE_PROCESSING_SCALE` in `CameraConfig` (default: 0.35)
- Increase `REDETECT_INTERVAL` in `SIFTConfig` (default: 150 frames)
- Reduce camera resolution

**Expected Performance:**
- With threaded capture and display enabled: 60+ FPS processing
- Main loop should run smoothly without blocking on camera or display operations

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) - Detailed system architecture
- [LAUNCH_GUIDE.md](LAUNCH_GUIDE.md) - Launch instructions and backward compatibility
- [.github/copilot-instructions.md](.github/copilot-instructions.md) - Developer guide for AI agents
- [src/tap_classifier/DATA_COLLECTION_GUIDE.md](src/tap_classifier/DATA_COLLECTION_GUIDE.md) - Data collection workflow
- [src/tap_classifier/TAP_CLASSIFIER_README.md](src/tap_classifier/TAP_CLASSIFIER_README.md) - Tap classifier details

__________________________________________________
## Legacy Installation Instructions

**Note:** The following instructions are for reference. Modern installation should follow the steps above.

### Old Method (Python 3.9.13)
1. Download and install Python 3.9.13 from https://www.python.org.
2. From the command line, in your working directory, type and enter "python -m venv camio"
3. Then type and enter "camio\Scripts\activate"
4. Then type and enter "git clone https://github.com/samaranin/simple_camio.git"
5. Then type and enter "cd simple_camio" followed by "git fetch"
6. Then type and enter "pip install -r requirements.txt"

## Contributing

Contributions are welcome! Please see the developer documentation in `.github/copilot-instructions.md` for coding conventions and architecture details.

## License

See repository for license information.

## Citation

If you use Simple CamIO in your research, please cite the appropriate papers from the Coughlan Lab.

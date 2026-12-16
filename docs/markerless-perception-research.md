# Research plan: Robust, low-cost, markerless RGB-only perception engine for CamIO

**Status:** Proposed research and development plan  
**Scope:** Simple CamIO perception subsystem; initial focus on planar and shallow-relief tactile models  
**Outcome:** Evidence-based architecture decision and integration-ready prototype

## 1. Background and problem statement

Simple CamIO currently relies on SIFT/ORB-based map localisation, MediaPipe Hands (legacy Solutions API), geometric gesture heuristics and a tap classifier. In practical deployments, the current perception pipeline can fail to acquire or retain the map, miss hands/fingertips, respond slowly and require more computing power than is desirable for an affordable installation.

The current code includes global image downscaling for hand inference, a relatively high detection/tracking confidence threshold, two-hand tracking, periodic SIFT validation, multiple workers and a low-power sleep mode. These are potential contributors to the observed failures; their actual impact must be established by profiling rather than assumed.

Baseline sources:
- [Configuration](../src/config.py)
- [Map detector](../src/detection/sift_detector.py)
- [Hand and gesture detector](../src/detection/pose_detector.py)
- [Workers](../src/core/workers.py)
- [Interaction policy](../src/core/interaction_policy.py)
- [Map editor](https://github.com/samaranin/simple-camio-map-editor)
- [Original Simple CamIO](https://github.com/Coughlan-Lab/simple_camio)

The research must preserve the central value proposition of CamIO: ordinary physical objects, tactile maps and educational materials can become interactive without expensive equipment or modifications to the objects. Reintroducing physical markers, or requiring specialised cameras and accelerators, would undermine that objective even if it improved technical performance.

## 2. Research objective and scope

Identify, implement and benchmark a more robust, low-latency, CPU-efficient **markerless, monocular RGB perception engine**. Select the simplest maintainable solution that demonstrably improves correct interaction and responsiveness on resource-constrained hardware, while retaining compatibility with existing map authoring, model formats, interaction semantics and audio assets.

The outcome is not a predetermined commitment to XFeat or a new neural network. Classical methods, tuned existing models or hybrid approaches should win if the evidence supports them.

Separate three problems:

1. **Object localisation:** determine the transformation between the physical model and its digital representation.
2. **Hand/fingertip tracking:** estimate which parts of the object the user is exploring.
3. **Interaction recognition:** infer intentional pointing, taps, double taps and holds over time, including uncertainty.

The first prototype targets planar and shallow-relief (2D/2.5D) models. Arbitrary 3D objects are a separate feasibility investigation.

## 3. Non-negotiable design constraints

- One ordinary RGB webcam. No mandatory depth/stereo cameras, IR trackers, touch sensors or AI accelerators.
- No fiducial markers (AprilTag, ArUco, QR, etc.), gloves, wearable markers or physical alterations to tactile objects as a requirement.
- Local, offline CPU inference; no mandatory cloud service.
- Raspberry Pi 4 is the initial low-cost reference platform, with a conventional CPU-only PC as a second reference. Pi 5 may be an optional comparison, not a requirement.
- No per-object neural-network training. Reference photographs and optional guided initial alignment are acceptable. Permanent mounting and manual calibration must not be mandatory for general operation.
- Preserve support for natural one- and two-handed exploration and existing point, tap, double-tap and hold interaction semantics.
- Evaluate model/code/weights licences, commercial redistribution implications, maintainability and ARM/Linux support.
- Retain the existing model and audio contracts where feasible; avoid rewriting unrelated application features.

### Fundamental limitations

A monocular camera cannot always uniquely localise a textureless, symmetric or completely occluded object. Nor can it reliably establish physical contact when the relevant surface or fingertip is hidden. These are observability limits, not necessarily algorithm defects. The system must explicitly handle uncertainty and avoid misleading audio. An optional assisted setup, fixed-placement mode or accessible dwell gesture can provide a fallback without making markers or additional hardware compulsory.

## 4. Research questions and falsifiable hypotheses

| ID | Hypothesis | Validation / rejection criterion |
| --- | --- | --- |
| H1 | Lightweight learned features (XFeat) or alternative classical features (AKAZE, tuned ORB) improve acquisition/relocalisation over current SIFT/ORB. | Compare success, false locks, registration error, recovery time and CPU cost on unseen physical maps. Reject if accuracy gains do not justify compute or dependency costs. |
| H2 | Decoupling expensive global localisation from cheap local tracking (pyramidal Lucas–Kanade, optionally ECC) reduces CPU usage and latency without increasing drift or wrong locks. | Compare periodic/global matching against confidence-triggered reacquisition under motion and occlusion. |
| H3 | Real reference photos, illumination normalisation, occlusion masks and geometric confidence checks improve markerless localisation. | Ablate techniques independently; measure dropout, wrong-lock and recovery rates. |
| H4 | High-resolution hand ROIs, less frequent palm detection and efficient CPU inference improve hand recall and speed over globally downscaled legacy MediaPipe. | Compare full-frame and ROI pipelines using identical inputs, matched conditions and actual ARM hardware. |
| H5 | A task-specific fingertip model trained on natural tactile exploration improves accuracy and/or efficiency over generic hand pose models. | Compare with MediaPipe and RTMPose on unseen users, models and sessions at comparable input quality and compute. Fewer predicted points alone do not prove faster inference. |
| H6 | Reference-aligned background differencing can cheaply propose hand ROIs without losing stationary hands. | Evaluate shadows, illumination changes, motion, stationary hands and two-hand occlusion; retain detector fallback. |
| H7 | Temporal interaction classification using fingertip trajectories and local RGB evidence improves event-level recognition over existing heuristics. | Compare precision/recall/F1, false activations and latency; include hover/near-contact negatives and ambiguous contacts. |
| H8 | Confidence-aware tracking and bounded, timestamped queues reduce stale results and incorrect zone narration, even at unchanged inference FPS. | Compare end-to-end latency, wrong-zone events, dropout/recovery and behaviour under overload. |

Predefine evaluation conditions, metrics and minimum practically meaningful improvements after profiling the baseline, before inspecting held-out test results.

## 5. Work package 1 — Baseline reproduction and profiling

- [ ] Pin the baseline commit, dependencies, OS, camera and hardware configuration; provide reproducible setup commands.
- [ ] Record representative failures: map not acquired, map lost, hand not detected, two hands, finger occlusion, poor lighting, long response delay.
- [ ] Instrument capture, preprocessing, map localisation, hand inference, interaction classification, audio dispatch and actual audio onset where measurable with monotonic timestamps and frame IDs.
- [ ] Measure unique processed frames per second, not main-loop iterations or display FPS.
- [ ] Profile CPU time per stage, memory, thread contention, queue backlog, frame drops, temperature/throttling and startup/recovery.
- [ ] Review current image resize factor, MediaPipe complexity, confidence thresholds, two-hand settings, SIFT validation cadence, camera buffering and sleep/wake behaviour.
- [ ] Establish an unmodified baseline (B0) and minimally tuned baseline (B1). This separates architectural gains from configuration changes.
- [ ] Record failure modes and identify bottlenecks before deciding whether native code or a new model is necessary.

## 6. Work package 2 — Markerless map/object localisation

### Technology candidates

| Candidate | Intended role | Main question |
| --- | --- | --- |
| SIFT/ORB | Current baseline and tuned baseline | Can parameter tuning or less frequent matching solve the observed problems? |
| AKAZE / tuned ORB | Lightweight classical global matching | Are binary descriptors fast and robust enough on tactile surfaces? |
| [XFeat](https://github.com/verlab/accelerated_features) | Lightweight learned sparse/semi-dense image matching | Does it improve acquisition under lighting, viewpoint and partial occlusion at acceptable ARM CPU cost? |
| Pyramidal Lucas–Kanade | Cheap local point tracking | Can it retain accurate map geometry between global detections? |
| ECC | Optional local alignment refinement | Does it reduce registration error without excessive computation? |
| [SuperPoint/LightGlue](https://github.com/cvg/LightGlue) | Secondary learned accuracy reference | Is the extra compute justified if lighter candidates are inadequate? |

See also the [XFeat CVPR 2024 paper](https://openaccess.thecvf.com/content/CVPR2024/html/Potje_XFeat_Accelerated_Features_for_Lightweight_Image_Matching_CVPR_2024_paper.html) and [OpenCV documentation](https://docs.opencv.org/4.x/).

Published performance on desktop CPUs must not be treated as evidence of Raspberry Pi throughput. Benchmark model export/runtime feasibility and cache reference descriptors/features.

### Proposed hybrid tracking experiment

1. Perform global reference-to-camera matching and robust homography estimation.
2. Verify inlier count/ratio, spatial coverage, reprojection error, plausible projected geometry and map identity.
3. Track previously validated static points with pyramidal Lucas–Kanade; reject outliers and points covered by hands.
4. Replenish or re-anchor points to the reference to control accumulated drift.
5. Trigger expensive global relocalisation only when motion, drift, low confidence or tracking loss warrants it. Compare with periodic verification.
6. For fixed installations, optionally persist a validated calibration and detect physical changes; do not require this mode generally.
7. When localisation is invalid, suppress coordinate-dependent announcements and interaction events until confidence is restored.

### Experiments and ablations

- [ ] Compare a digital template against real photographs of the physical model and a small multi-reference gallery.
- [ ] Evaluate exposure/illumination normalisation, foreground/hand masking, exclusion of repetitive or low-information areas and local refinement.
- [ ] Test rotations, perspective changes, scale changes, camera/object movement, shadows, partial occlusion, repeated patterns and textureless relief.
- [ ] Test wrong-model and no-model negatives; penalise confident wrong locks.
- [ ] Evaluate optional assisted alignment when autonomous localisation is underconstrained.
- [ ] Compare sparse and semi-dense XFeat modes if practical; measure setup, inference, matching and geometric estimation separately.
- [ ] Record map registration in image pixels and physical coordinates when calibrated; report drift and recovery time, not only number of matches.

## 7. Work package 3 — Hand and fingertip tracking

### Technology candidates

| Candidate | Rationale |
| --- | --- |
| Legacy MediaPipe Hands (complexity 0/1) | Baseline; quantify effect of thresholds, scaling and number of hands. |
| [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) | Modern API/model pipeline; verify ARM/Linux availability and measure rather than assume improvements. |
| [OpenCV Zoo](https://github.com/opencv/opencv_zoo) palm/hand landmark models | Framework-independent ONNX alternative; retain known models while controlling scheduling and runtime. |
| [RTMPose / MMPose](https://github.com/open-mmlab/mmpose), [RTMLib](https://github.com/Tau-J/rtmlib) | Independent pose-estimation accuracy reference; include the hand detector's cost. |
| Compact task-specific fingertip detector | MobileNetV3-Small, ShuffleNetV2 or compact CNN with heatmap/offset head; train for tactile exploration if warranted. |
| Reference-aligned foreground + periodic detector + optical flow | Cheap ROI proposals and temporal tracking, with neural correction and confidence-triggered recovery. |

### Task-specific model hypothesis

A generic full 21-keypoint skeleton may be unnecessary for many CamIO interactions. Test a compact model predicting index and middle fingertips, visibility/confidence and sufficient extra geometry (e.g. palm anchor and selected finger joints) for pointing and two-finger gestures.

Start with hand crops around 128×128 or 160×160 as experimental candidates, not fixed requirements. Compare alternative resolutions and keypoint sets against full skeleton baselines. Support multiple hands and stable hand IDs; do not treat occluded keypoints as reliable observations.

The custom model must be trained for real tactile exploration rather than generic gesture imagery alone. Consider heatmaps with subpixel offsets, visibility supervision and lightweight temporal smoothing. Choose model size and architecture through measured accuracy/latency trade-offs.

### Experiments

- [ ] Compare full-frame downscaling vs high-resolution adaptive ROIs and crop margins.
- [ ] Separate initial/recovery palm detection from frequent local landmark tracking; test drift and reacquisition.
- [ ] Evaluate background/reference differencing after geometric alignment, connected components and ROI proposals under shadows and illumination changes. Do not rely exclusively on skin colour or motion; stationary hands must remain detectable.
- [ ] Compare optical flow / lightweight filtering between inference frames, with confidence-aware reset; measure jitter and lag.
- [ ] Compare feasible CPU runtimes: LiteRT/XNNPACK, NCNN, ONNX Runtime and OpenCV DNN. Benchmark FP32/FP16/INT8 only where supported; quantisation does not guarantee faster CPU inference.
- [ ] Measure detector and landmark cost separately and end to end for one and two hands.
- [ ] Evaluate visible fingertip recall, false positives, keypoint error, identity switches, stationary-hand loss and reacquisition.
- [ ] If a custom model is justified, train/export it, document weights and licences, and evaluate on an untouched test split.

## 8. Work package 4 — Interaction recognition from monocular RGB

Treat fingertip localisation and physical contact as separate tasks. Do not interpret MediaPipe relative Z as metric depth. Monocular RGB may not distinguish touching from hovering when the physical contact point is hidden.

### Candidate features and models

- Fingertip position, velocity, acceleration, dwell time and approach/withdrawal cues.
- Finger geometry, visibility and confidence.
- Local RGB patches around fingertips and local optical flow.
- Short temporal windows of tracked features and image evidence.
- Simple finite-state machine / hysteresis and MLP as baselines.
- Lightweight temporal convolutional network (TCN) or GRU if the simpler methods are insufficient.

Related research direction: [EgoTouch](https://www.figlab.com/research/2024/egotouch) investigates RGB-only contact inference in a different setting; its results must not be directly extrapolated to tactile maps.

### Interaction design and experiments

- [ ] Reproduce existing heuristics and tap classifier on labelled video sequences.
- [ ] Compare simple temporal baselines against learned temporal models.
- [ ] Support POINT/HOVER, TAP, DOUBLE_TAP, HOLD (including two-finger hold where applicable), RELEASE and UNKNOWN/LOST with explicit transitions, hysteresis and debouncing.
- [ ] Distinguish exploratory touch from intentional activation and test adjacent-zone scanning.
- [ ] Include near-contact negatives and mark occluded/ambiguous ground truth rather than forcing labels.
- [ ] Evaluate an optional dwell/hold activation mode for ambiguous contacts, without silently changing existing interactions.
- [ ] Measure event-level precision/recall/F1, false activations per minute, missed activations, duplicates and latency. Separate deliberate double-tap disambiguation delay from computational latency.

## 9. Work package 5 — Dataset and evaluation protocol

- [ ] Build a versioned benchmark dataset of real CamIO failures and representative physical maps, raised-line materials, shallow relief and educational objects.
- [ ] Include different ordinary webcams, resolutions, camera heights/angles, lighting, backgrounds, textures, hand sizes, skin tones, users, sleeves, shadows, stationary hands and overlapping hands.
- [ ] Include negative sequences: no map, wrong map, no hand, hover vs touch, ambiguous contact, object/camera movement, temporary loss.
- [ ] Annotate map reference correspondences/corners, visible fingertip coordinates, hand IDs, visibility, zones, gesture events and contact uncertainty.
- [ ] Define annotation conventions and independent annotation quality checks; estimate inter-annotator agreement where appropriate.
- [ ] Establish contact ground truth by observation/manual annotation and, if needed, a synchronised validation view or temporary instrumentation **during dataset collection only**, never as a runtime requirement.
- [ ] Split by participant, physical object and recording session; do not leak adjacent frames or the same session across train/validation/test. Report unseen-user and unseen-object generalisation separately.
- [ ] Determine sample size after the pilot and baseline variance estimates; ensure sufficient independent participants/sessions and rare failure cases.
- [ ] Obtain consent for recordings, minimise personal data, establish retention and access rules, document dataset/weights licences and public-release permissions.
- [ ] Provide reproducible replay tools, dataset manifests and a frozen held-out test set.
- [ ] Use paired comparisons and uncertainty intervals clustered by session or participant where feasible.
- [ ] Conduct formative usability validation with blind/low-vision participants, with consent and appropriate review where applicable. Sighted developer testing alone is not evidence of accessibility.

## 10. Work package 6 — Benchmark matrix and metrics

Evaluate components independently, then combine the best candidates. Use identical recordings, consistent input-quality settings and the same target hardware.

| Experiment | Map localisation | Hand tracking | Interaction |
| --- | --- | --- | --- |
| B0 | Current SIFT/ORB | Current MediaPipe | Current heuristics/classifier |
| B1 | Tuned current pipeline | Tuned MediaPipe | Current |
| M1 | AKAZE/ORB + LK | Baseline | Current |
| M2 | XFeat + LK | Baseline | Current |
| M3 | Best map tracker + masking/refinement | Baseline | Current |
| P1 | Best map tracker | MediaPipe Lite/modern + ROI | Current |
| P2 | Best map tracker | ONNX/runtime alternative + ROI | Current |
| P3 | Best map tracker | RTMPose-Hand | Current |
| P4 | Best map tracker | Foreground proposals + custom fingertip CNN | Current |
| I1 | Best map tracker | Best hand tracker | Temporal baseline |
| I2 | Best map tracker | Best hand tracker | TCN/GRU if justified |

Include ablations for LK, masks, reference gallery, ROI scaling, detector cadence, runtime/quantisation and temporal features. Avoid exhaustive combinations when component tests rule out candidates.

### Provisional engineering targets

These are **proposed acceptance targets, not measured results or guarantees**. Refine after baseline profiling and assessment of the smallest map zones. Report results across declared supported conditions and challenging out-of-scope conditions separately.

| Metric | Provisional target / reporting requirement |
| --- | --- |
| Map acquisition success | >=99% in declared supported conditions; state denominator and time window. Report wrong-map false acceptance separately. |
| Initial acquisition / recovery time | Median and P95; set threshold after baseline. |
| Registration error | Median/P95 reprojection and physical-coordinate error, drift and wrong-lock rate. |
| Visible fingertip recall | >=98% in declared supported conditions; report false positives and per-hand results. |
| Fingertip coordinate error | Median <=5 mm on calibrated planar models; report P95 and errors near zone boundaries. |
| Active unique-frame hand tracking rate | Aim for >=25 FPS on Pi 4; distinguish actual inference, interpolated tracking and repeated results. |
| Capture-to-coordinate latency | Aim for P95 <=100 ms; separately report capture-to-event and audio-onset latency. |
| Intentional gesture recognition | Aim for event-level F1 >=0.95 on clearly labelled supported gestures; report per-class metrics and false activations/minute. |
| Correct zone/audio response | Correct activation rate, missed/late activations and wrong announcements/minute. Prioritise reducing incorrect announcements over raw FPS. |
| Resource usage | CPU per stage/overall, RSS, temperature, throttling, power if measurable; demonstrate sustained improvement against baseline. |
| Robustness | Dropout rate/duration, drift, identity switches, recovery and uncertainty coverage; explicitly report failures. |

Run repeatable cold/warm and sustained (e.g. 30–60 minute) benchmarks. Distinguish replay throughput from live webcam latency, and report hardware configuration, input resolution, camera FPS, thread settings and operating conditions. Quantify trade-offs and uncertainty instead of relying on a single aggregate score.

## 11. Work package 7 — Architecture and integration

Prototype in an isolated research module/branch (or a separate experimental repository if the team decides). Do not replace the production perception code until evaluation supports the replacement.

```mermaid
flowchart TD
    C[Ordinary RGB webcam] --> F[Timestamped latest-frame source]
    F --> M[Markerless map tracker]
    F --> H[Hand and fingertip tracker]
    M --> H
    M --> S[Coordinate alignment and confidence checks]
    H --> S
    S --> G[Temporal interaction classifier]
    G --> I[Existing interaction engine]
    I --> A[Audio and TTS]
    I --> N[Navigation and educational features]
```

Proposed interfaces:
- **FrameSource:** latest timestamped frame, camera calibration metadata.
- **MapTracker:** map identity, reference/frame transformation, quality/confidence and tracking state.
- **HandTracker:** timestamped hand IDs, keypoints, confidence and visibility.
- **InteractionClassifier:** timestamped events and uncertainty, independent of inference backend.
- **InteractionEngine adapter:** valid map-space coordinates and existing zone/audio contracts.

Integration requirements:
- [ ] Bounded/latest-frame processing; use frame IDs and timestamps to prevent stale hand results or homographies being combined.
- [ ] Explicitly invalidate outputs after tracking loss; suppress unsafe/confidently incorrect zone narration.
- [ ] Keep costly global matching off the critical path when tracking confidence is high; avoid busy loops and unnecessary frame copying.
- [ ] Retain Python/OpenCV initially; migrate only profiled bottlenecks to native code if justified.
- [ ] Verify existing JSON/PNG map formats and editor exports; propose backward-compatible metadata for real reference photos and optional calibration.
- [ ] Verify compatibility with current audio and ongoing work on narration ([PR #8](https://github.com/samaranin/simple_camio/pull/8)) and map reader ([PR #9](https://github.com/samaranin/simple_camio/pull/9)); inspect their actual merge status before integration.
- [ ] Provide optional debug overlays, failure diagnostics and reproducible offline logs; respect recording consent.
- [ ] Test actual installations with ordinary webcams, including CNAP-style maps, and document setup, supported conditions and recovery.
- [ ] Keep baseline/fallback until the replacement is validated; plan a reversible migration.

## 12. Exploratory work — arbitrary 3D objects

Homographies describe planar mappings and are insufficient for arbitrary 3D geometry. Investigate multi-view reference matching, calibrated-camera pose estimation (OpenCV solvePnP with known 2D–3D correspondences), and known-object RGB tracking such as [DLR M3T/SRT3D](https://github.com/DLR-RM/3DObjectTracking).

Evaluate whether existing STL/CAD models or inexpensive reference capture permit markerless 6DoF object tracking without complicating authoring. Explicitly separate object pose estimation from fingertip-to-surface/contact estimation, which remains underconstrained from monocular RGB. Assess setup complexity, occlusion, symmetric objects and ARM CPU performance. This is a feasibility study, not a blocker for the planar MVP.

## 13. Execution order and decision gates

1. **Baseline and data pilot:** profile the current implementation, define repeatable failure cases and freeze initial evaluation protocol.
2. **Markerless localisation:** compare AKAZE/ORB and XFeat with LK, confidence checks and optional refinements. Select a map-tracker candidate.
3. **Hand tracking:** tune existing models, compare alternative runtimes and independent pose models; only then decide whether the custom fingertip model is warranted.
4. **Interaction classification:** compare temporal baselines and compact learned models on labelled events.
5. **Integration and live validation:** combine selected components, test resource usage, correct audio responses, recovery and usability.
6. **Architecture decision and migration:** document selection/rejection evidence, unresolved risks, reproducible commands and follow-up implementation work.

Advance only when component-level results justify the next step. If a candidate fails ARM deployment, licensing or affordability constraints, reject it or document an acceptable alternative. Do not introduce markers or specialised hardware to meet a metric.

## 14. Deliverables and definition of done

- [ ] Baseline performance and failure analysis, including raw metrics and reproducible commands.
- [ ] Technology/literature review covering algorithms, dependencies, CPU/ARM support, licensing and applicability.
- [ ] Versioned benchmark dataset/manifest, annotation protocol and replay/evaluation harness.
- [ ] Independent map, hand and interaction prototypes with comparable metrics and ablation results.
- [ ] Decision matrix covering accuracy, latency, resource use, authoring simplicity, portability, maintenance, licensing and failure modes.
- [ ] Architecture decision record with selected and rejected approaches, measured evidence and unresolved risks.
- [ ] Integration-ready RGB-only markerless prototype tested on Raspberry Pi 4 and representative physical models, with documented supported conditions.
- [ ] Usability observations and explicit limitations, including ambiguous contact and low-texture/occluded objects.
- [ ] Follow-up implementation tasks/PRs with migration, rollback and regression testing plan.

**Leading research candidate:** XFeat + Lucas–Kanade + an efficient ROI-based hand tracker (potentially a custom fingertip CNN) + confidence-aware temporal interaction recognition. This is a hypothesis, not a mandated architecture.

**Decision rule:** choose the lowest-cost, simplest maintainable solution that demonstrably improves correct interaction, reliability and latency relative to the baseline. Preserve CamIO's core accessibility and affordability advantages.

"""
Piper text-to-speech, wrapped as a subprocess.

The only module in the project that knows Piper exists; everything else asks it
for WAV files. Piper runs as a subprocess rather than through its Python API so
its ONNX runtime runs independently of MediaPipe. See docs/tts-setup.md
for distribution and licensing considerations.
"""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from src.config import TTSConfig
from src.tts.model_audio import valid_wav

logger = logging.getLogger(__name__)


class TTSUnavailable(RuntimeError):
    """Piper or its voice model cannot be used on this machine."""


@dataclass(frozen=True)
class SynthesisJob:
    """One piece of text to be written as one WAV file."""

    text: str
    output_path: Path


def _phonemizable(text):
    """
    Prepare text for piper by lowercasing it.

    The uk_UA voices' phoneme id maps have no entries for capital Cyrillic:
    'Хрещатик' logs "Missing phoneme from id map: Х" and is synthesized without
    its initial sound, while 'хрещатик' comes out whole. Every zone name starts
    with a capital, so this is not an edge case.

    It belongs here rather than in the narration text, because textDescription is
    also the zone name shown and logged elsewhere and has to stay capitalised.
    """
    return text.lower()


def resolve_piper(piper_bin=None):
    """
    Locate the piper executable.

    Checks, in order: the explicit argument, TTSConfig.PIPER_BIN, a `piper` sitting
    beside the running interpreter, then PATH.

    Args:
        piper_bin (str, optional): Explicit path. Falls back to TTSConfig, then to
            the interpreter's own directory, then PATH.

    Returns:
        str: Path to the executable.

    Raises:
        TTSUnavailable: Nothing usable was found.
    """
    candidate = piper_bin or TTSConfig.PIPER_BIN
    if candidate:
        if Path(candidate).is_file():
            return str(Path(candidate).absolute())
        # Also accept a bare command name (e.g. 'piper'), not just a path:
        # TTSConfig.PIPER_BIN or an explicit argument may name something on
        # PATH rather than a file that exists relative to the cwd.
        found = shutil.which(candidate)
        if found:
            return found
        raise TTSUnavailable(
            f"piper not found at {candidate}. See docs/tts-setup.md."
        )

    # Look beside the running interpreter before consulting PATH. piper installs
    # into .venv/bin/, and this project runs as .venv/bin/python without the venv
    # activated, so .venv/bin is not on PATH and shutil.which() misses it.
    beside_interpreter = Path(sys.executable).parent / 'piper'
    if beside_interpreter.is_file():
        return str(beside_interpreter)

    found = shutil.which('piper')
    if not found:
        raise TTSUnavailable(
            "piper is not on PATH. Install it with "
            "'uv pip install -r requirements-tts.txt' or set "
            "TTSConfig.PIPER_BIN. See docs/tts-setup.md."
        )
    return found


def resolve_voice(voice=None, voices_dir=None):
    """
    Locate a voice's two files.

    Returns:
        tuple[Path, Path]: The .onnx and .onnx.json paths.

    Raises:
        TTSUnavailable: Either file is missing, named in the message.
    """
    voice = voice or TTSConfig.VOICE
    directory = Path(voices_dir or TTSConfig.VOICES_DIR)
    if voices_dir is None and not directory.is_absolute() and not directory.is_dir():
        directory = Path(__file__).resolve().parents[2] / directory
    onnx = directory / f'{voice}.onnx'
    config = directory / f'{voice}.onnx.json'

    missing = [str(p) for p in (onnx, config) if not p.is_file()]
    if missing:
        raise TTSUnavailable(
            f"voice files missing: {', '.join(missing)}. "
            f"See docs/tts-setup.md for the download command."
        )
    return onnx, config


def _run(command, text, cancel):
    if cancel is None:
        return subprocess.run(command, input=text, text=True, capture_output=True,
                              timeout=TTSConfig.TIMEOUT_SECONDS)
    # Limit concurrent synthesis to one low priority child on Linux.
    if sys.platform.startswith('linux') and shutil.which('nice'):
        command = ['nice', '-n', '10', *command]
    deadline = time.monotonic() + TTSConfig.TIMEOUT_SECONDS
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                          stderr=subprocess.PIPE, text=True,
                          env=dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')) as child:
        try:
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    _, error = child.communicate(text, timeout=0.1)
                    return subprocess.CompletedProcess(command, child.returncode, stderr=error)
                except subprocess.TimeoutExpired:
                    text = None  # communicate resumes its buffered input
            raise subprocess.TimeoutExpired(command, TTSConfig.TIMEOUT_SECONDS)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()


def synthesize(jobs, *, piper_bin=None, voice=None, voices_dir=None, progress=None, cancel=None):
    """
    Write one WAV file per job, one piper process at a time.

    Args:
        jobs: Iterable of SynthesisJob.
        piper_bin (str, optional): Override the executable.
        voice (str, optional): Override the voice name.
        voices_dir (str, optional): Override the voice directory.
        progress (callable, optional): Called as progress(done, total, job) after
            each clip that succeeds.

    Returns:
        tuple[list, list]: (succeeded, failed) jobs. A clip that fails does not
            affect its neighbours.

    Raises:
        TTSUnavailable: piper or the voice could not be resolved, so nothing was
            attempted. Callers that must not crash should catch this.
    """
    jobs = list(jobs)
    if not jobs:
        return [], []

    piper = resolve_piper(piper_bin)
    onnx, _ = resolve_voice(voice, voices_dir)

    succeeded, failed = [], []
    for job in jobs:
        if cancel is not None and cancel.is_set():
            break
        tmp_path = None
        try:
            job.output_path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=job.output_path.parent, delete=False,
                                             prefix=job.output_path.name + '.', suffix='.tmp') as tmp:
                tmp_path = Path(tmp.name)
            command = [piper, '--model', str(onnx), '--output_file', str(tmp_path)]
            result = _run(command, _phonemizable(job.text), cancel)
            if result.returncode or not valid_wav(tmp_path):
                raise ValueError(f'Invalid Piper output (exit {result.returncode}): '
                                 f'{(result.stderr or "").strip()[:200]}')
            if cancel is not None and cancel.is_set():
                break
            os.replace(tmp_path, job.output_path)
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            logger.warning("Cannot synthesize %s: %s", job.output_path, error)
            failed.append(job)
            continue
        finally:
            if tmp_path is not None:
                _discard(tmp_path)
        succeeded.append(job)
        if progress:
            progress(len(succeeded) + len(failed), len(jobs), job)

    return succeeded, failed


def _discard(path):
    """Remove a leftover temporary file from a failed synthesis attempt."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass
    except OSError as error:
        logger.warning("Cannot remove %s: %s", path, error)

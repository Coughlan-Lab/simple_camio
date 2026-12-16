"""Small, complete mono PCM recording for playback and synthesis tests."""
import io
import wave


def wav_bytes():
    stream = io.BytesIO()
    with wave.open(stream, 'wb') as clip:
        clip.setparams((1, 2, 22050, 0, 'NONE', ''))
        clip.writeframes(b'\x01\x00' * 128)
    return stream.getvalue()


WAV = wav_bytes()

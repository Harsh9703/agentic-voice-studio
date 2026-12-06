from pathlib import Path

import sounddevice as sd
from scipy.io.wavfile import write


SAMPLE_RATE = 44100
CHANNELS = 1


def record_audio(
    duration: int,
    output_file: str = "outputs/recording.wav",
) -> Path:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Recording for {duration} seconds...")

    recording = sd.rec(
        int(duration * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )

    sd.wait()

    write(
        output_path,
        SAMPLE_RATE,
        recording,
    )

    print("Recording complete.")

    return output_path


if __name__ == "__main__":
    duration = int(
        input("How many seconds would you like to record? ")
    )

    path = record_audio(duration)

    print(f"Audio saved to: {path}")
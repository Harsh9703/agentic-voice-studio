from record import record_audio
from transcribe import transcribe_audio


def live_transcribe(duration: int) -> str:
    audio_path = record_audio(
        duration=duration,
        output_file="outputs/recording.wav",
    )

    print("\nTranscribing...")

    transcript = transcribe_audio(
        str(audio_path)
    )

    return transcript


if __name__ == "__main__":
    duration = int(
        input("How many seconds would you like to speak? ")
    )

    transcript = live_transcribe(duration)

    print("\n--- TRANSCRIPT ---")
    print(transcript)
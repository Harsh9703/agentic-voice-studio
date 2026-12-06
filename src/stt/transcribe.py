from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()

client = OpenAI()

SUPPORTED_FORMATS = {
    ".flac",
    ".mp3",
    ".mp4",
    ".mpeg",
    ".mpga",
    ".m4a",
    ".ogg",
    ".wav",
    ".webm",
}


def transcribe_audio(audio_path: str) -> str:
    path = Path(audio_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Audio file does not exist: {path}"
        )

    if path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported audio format: {path.suffix}"
        )

    with path.open("rb") as audio_file:
        transcription = client.audio.transcriptions.create(
            model="gpt-transcribe",
            file=audio_file,
        )

    return transcription.text


def save_transcript(text: str, output_path: str) -> Path:
    path = Path(output_path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    path.write_text(
        text,
        encoding="utf-8"
    )

    return path


if __name__ == "__main__":
    audio_path = input(
        "Enter the path to the audio file: "
    ).strip()

    print("\nTranscribing audio...\n")

    transcript = transcribe_audio(audio_path)

    print("--- TRANSCRIPT ---")
    print(transcript)

    output_path = save_transcript(
        transcript,
        "outputs/transcript.txt"
    )

    print(f"\nTranscript saved to: {output_path}")
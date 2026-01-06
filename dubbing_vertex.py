#!/usr/bin/env python3
"""
Automatic video dubbing script: English → Spanish
Uses Vertex AI for transcription/translation and Google Cloud Text-to-Speech for voice synthesis.
"""

import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from faster_whisper import WhisperModel
from dotenv import load_dotenv
import vertexai
from vertexai.generative_models import GenerativeModel
from google.cloud import texttospeech


@dataclass
class Segment:
    """Represents an audio segment with timestamps and text."""
    start: float
    end: float
    original: str
    translated: str


def extract_audio(video_path: str, output_path: str) -> None:
    """Extracts audio from a video using ffmpeg."""
    print(f"Extracting audio from {video_path}...")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"Audio extracted: {output_path}")


def get_video_duration(video_path: str) -> float:
    """Gets the duration of a video in seconds."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_audio_duration_ffprobe(audio_path: str) -> float:
    """Gets the duration of an audio file using ffprobe."""
    if not os.path.exists(audio_path):
        return 0.0

    if os.path.getsize(audio_path) == 0:
        return 0.0

    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)

    if result.returncode != 0:
        return 0.0

    try:
        return float(result.stdout.strip())
    except ValueError:
        return 0.0


def merge_short_segments(segments: list[dict], min_duration: float = 2.0, min_words: int = 3) -> list[dict]:
    """Merges very short segments with previous segments for better fluency."""
    if not segments:
        return segments

    merged = []
    i = 0

    while i < len(segments):
        current = segments[i]

        # Look forward to merge short segments
        while i + 1 < len(segments):
            next_seg = segments[i + 1]
            next_duration = next_seg["end"] - next_seg["start"]
            next_word_count = len(next_seg["text"].split())

            # Merge if next segment is very short
            if next_duration < min_duration or next_word_count < min_words:
                # Merge with current
                current = {
                    "start": current["start"],
                    "end": next_seg["end"],
                    "text": current["text"] + " " + next_seg["text"]
                }
                i += 1
            else:
                break

        merged.append(current)
        i += 1

    return merged


def transcribe_with_timestamps(audio_path: str) -> list[dict]:
    """Step 1: Transcribe audio with precise timestamps using Faster-Whisper."""
    print("Step 1: Transcribing with Whisper...")

    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments_iter, info = model.transcribe(audio_path, beam_size=5, language="en")

    segments = []
    for seg in segments_iter:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip()
        })

    print(f"  {len(segments)} initial segments found")

    # Merge very short segments
    segments = merge_short_segments(segments, min_duration=2.0, min_words=3)
    print(f"  {len(segments)} segments after merging")

    return segments


def translate_segments(model: GenerativeModel, segments: list[dict]) -> list[Segment]:
    """Step 2: Translate each segment literally."""
    print("Step 2: Translating segments...")

    texts = [seg["text"] for seg in segments]
    texts_numbered = "\n".join([f'{i}: "{text}"' for i, text in enumerate(texts)])

    prompt = f"""Translate these English texts to Spanish naturally and completely.

TEXTS:
{texts_numbered}

Respond ONLY with a JSON array of strings (translations only, no numbering):
["translation 1", "translation 2", ...]

No code blocks or additional text."""

    response = model.generate_content(prompt)

    response_text = response.text.strip()
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:])
        response_text = response_text.rsplit("```", 1)[0]

    translations = json.loads(response_text)

    result = []
    for seg, trans in zip(segments, translations):
        result.append(Segment(
            start=seg["start"],
            end=seg["end"],
            original=seg["text"],
            translated=trans
        ))

    print(f"{len(result)} segments translated")
    return result


def transcribe_and_translate(model: GenerativeModel, audio_path: str) -> list[Segment]:
    """Transcribe and translate audio in two separate steps."""
    segments = transcribe_with_timestamps(audio_path)
    return translate_segments(model, segments)


def generate_segment_audio(tts_client: texttospeech.TextToSpeechClient, text: str, output_path: str, voice: str) -> None:
    """Generates TTS audio for a segment using Google Cloud Text-to-Speech."""
    synthesis_input = texttospeech.SynthesisInput(text=text)

    voice_params = texttospeech.VoiceSelectionParams(
        language_code="es-ES",
        name=voice
    )

    audio_config = texttospeech.AudioConfig(
        audio_encoding=texttospeech.AudioEncoding.LINEAR16,
        sample_rate_hertz=24000
    )

    try:
        response = tts_client.synthesize_speech(
            input=synthesis_input,
            voice=voice_params,
            audio_config=audio_config
        )

        with open(output_path, "wb") as out:
            out.write(response.audio_content)
    except Exception as e:
        print(f"Warning: TTS failed for text: {text[:50]}... Error: {e}")
        with open(output_path, 'wb') as f:
            f.write(b'')


def adjust_audio_duration(input_path: str, output_path: str, target_duration: float) -> None:
    """Adjusts audio duration to match target duration using ffmpeg atempo."""
    current_duration = get_audio_duration_ffprobe(input_path)

    if current_duration <= 0 or target_duration <= 0:
        subprocess.run(["cp", input_path, output_path], check=True)
        return

    tempo = current_duration / target_duration

    # Limit tempo to keep audio natural
    if tempo > 1.15:
        tempo = 1.15
    elif tempo < 0.85:
        tempo = 0.85

    if 0.99 <= tempo <= 1.01:
        subprocess.run(["cp", input_path, output_path], check=True)
        return

    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-filter:a", f"atempo={tempo}",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def create_silence(duration_ms: int, output_path: str) -> None:
    """Creates a silent audio file of specified duration."""
    duration_sec = duration_ms / 1000.0
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"anullsrc=r=44100:cl=mono",
        "-t", str(duration_sec),
        "-acodec", "libmp3lame",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def concatenate_audio_files(file_list_path: str, output_path: str) -> None:
    """Concatenates multiple audio files using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", file_list_path,
        "-acodec", "libmp3lame",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def create_synced_audio(tts_client: texttospeech.TextToSpeechClient, segments: list[Segment], voice: str, total_duration: float, temp_dir: str) -> str:
    """Creates the final synchronized audio by combining all segments."""
    print("Generating dubbed audio...")

    for i, segment in enumerate(segments):
        segment_path = os.path.join(temp_dir, f"segment_{i}.wav")

        try:
            generate_segment_audio(tts_client, segment.translated, segment_path, voice)
            print(f"  Segment {i+1}/{len(segments)}: \"{segment.translated[:40]}...\")")
        except Exception as e:
            print(f"Error generating segment {i+1}: {e}")
            with open(segment_path, 'wb') as f:
                f.write(b'')

        if i < len(segments) - 1:
            time.sleep(0.5)

    audio_parts = []
    current_time = 0.0

    for i, segment in enumerate(segments):
        segment_path = os.path.join(temp_dir, f"segment_{i}.wav")
        adjusted_path = os.path.join(temp_dir, f"segment_{i}_adjusted.wav")

        segment_duration = segment.end - segment.start

        # Gap before segment
        gap_before = segment.start - current_time
        if gap_before > 0.05:
            silence_path = os.path.join(temp_dir, f"silence_{i}.mp3")
            create_silence(int(gap_before * 1000), silence_path)
            audio_parts.append(silence_path)

        # Adjust duration
        adjust_audio_duration(segment_path, adjusted_path, segment_duration)

        if os.path.exists(adjusted_path):
            audio_parts.append(adjusted_path)
        else:
            audio_parts.append(segment_path)

        current_time = segment.end

    # Silence at the end
    if current_time < total_duration:
        final_silence = os.path.join(temp_dir, "silence_final.mp3")
        create_silence(int((total_duration - current_time) * 1000), final_silence)
        audio_parts.append(final_silence)

    list_file = os.path.join(temp_dir, "concat_list.txt")
    with open(list_file, "w") as f:
        for part in audio_parts:
            f.write(f"file '{part}'\n")

    output_path = os.path.join(temp_dir, "dubbed_audio.mp3")
    concatenate_audio_files(list_file, output_path)

    print("Dubbed audio generated")
    return output_path


def combine_video_audio(video_path: str, audio_path: str, output_path: str, video_duration: float) -> None:
    """Combines original video with dubbed audio."""
    print(f"Combining video with dubbed audio...")

    audio_duration = get_audio_duration_ffprobe(audio_path)

    if audio_duration > video_duration:
        speed_factor = video_duration / audio_duration
        if speed_factor < 0.87:
            speed_factor = 0.87

        print(f"  Audio longer ({audio_duration:.1f}s vs {video_duration:.1f}s)")
        print(f"  Adjusting video speed to {speed_factor:.2f}x")

        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex", f"[0:v]setpts={1/speed_factor}*PTS[v]",
            "-map", "[v]",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-preset", "fast",
            "-c:a", "aac",
            output_path
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-c:v", "copy",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            output_path
        ]

    subprocess.run(cmd, check=True, capture_output=True)
    print(f"Final video: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Automatic video dubbing with Vertex AI + Cloud TTS"
    )
    parser.add_argument("video", help="Input video path")
    parser.add_argument(
        "-o", "--output",
        help="Output video path"
    )
    parser.add_argument(
        "-v", "--voice",
        default="es-ES-Neural2-B",
        help="Google Cloud TTS voice (default: es-ES-Neural2-B). Options: es-ES-Neural2-A (female), es-ES-Neural2-B (male)"
    )

    args = parser.parse_args()

    load_dotenv()

    credentials_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
    if not credentials_path:
        print("Error: GOOGLE_APPLICATION_CREDENTIALS not found in .env")
        return 1

    if not os.path.exists(credentials_path):
        print(f"Error: Credentials file not found: {credentials_path}")
        return 1

    project_id = "cmau-ai"
    region = "us-central1"
    vertexai.init(project=project_id, location=region)

    model = GenerativeModel("gemini-2.0-flash-exp")
    tts_client = texttospeech.TextToSpeechClient()

    video_path = args.video
    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        return 1

    if args.output:
        output_path = args.output
    else:
        video_stem = Path(video_path).stem
        output_path = f"{video_stem}_dubbed.mp4"

    print(f"\nStarting dubbing of: {video_path}")
    print(f"   Voice: {args.voice}")
    print(f"   Output: {output_path}\n")

    total_duration = get_video_duration(video_path)
    print(f"Video duration: {total_duration:.2f} seconds\n")

    video_dir = os.path.dirname(os.path.abspath(video_path))
    temp_dir = os.path.join(video_dir, "dubbing_temp")
    os.makedirs(temp_dir, exist_ok=True)

    try:
        audio_path = os.path.join(temp_dir, "extracted_audio.wav")
        extract_audio(video_path, audio_path)

        segments = transcribe_and_translate(model, audio_path)

        print("\nSegments:")
        for i, seg in enumerate(segments):
            print(f"   [{seg.start:.1f}s - {seg.end:.1f}s]")
            print(f"   EN: {seg.original}")
            print(f"   ES: {seg.translated}\n")

        dubbed_audio = create_synced_audio(tts_client, segments, args.voice, total_duration, temp_dir)
        combine_video_audio(video_path, dubbed_audio, output_path, total_duration)

        print(f"\nDubbing complete! Video saved to: {output_path}")

        import shutil
        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
            print(f"Temporary files deleted")
    except Exception as e:
        print(f"\nError during dubbing: {e}")
        print(f"Temporary files saved in: {temp_dir}")
        raise

    return 0


if __name__ == "__main__":
    exit(main())

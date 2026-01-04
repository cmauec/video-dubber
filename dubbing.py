#!/usr/bin/env python3
"""
Script de dubbing automático: Inglés → Español
Usa Gemini 2.0 Flash para transcripción/traducción y edge-tts para síntesis de voz.
"""

import argparse
import asyncio
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

import edge_tts
from faster_whisper import WhisperModel
from dotenv import load_dotenv
from google import genai


@dataclass
class Segment:
    """Representa un segmento de audio con timestamps y texto."""
    start: float
    end: float
    original: str
    translated: str


def extract_audio(video_path: str, output_path: str) -> None:
    """Extrae el audio de un video usando ffmpeg."""
    print(f"Extrayendo audio de {video_path}...")
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    print(f"Audio extraido: {output_path}")


def get_video_duration(video_path: str) -> float:
    """Obtiene la duración del video en segundos."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", video_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def get_audio_duration_ffprobe(audio_path: str) -> float:
    """Obtiene la duración de un archivo de audio usando ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", audio_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(result.stdout.strip())


def transcribe_with_timestamps(audio_path: str) -> list[dict]:
    """
    Paso 1: Transcribir el audio con timestamps precisos usando Faster-Whisper.
    """
    print("Paso 1: Transcribiendo con Whisper...")

    # Cargar modelo Whisper (base es suficiente y rápido)
    model = WhisperModel("base", device="cpu", compute_type="int8")

    # Transcribir
    segments_iter, info = model.transcribe(audio_path, beam_size=5)

    # Convertir a lista de diccionarios
    segments = []
    for seg in segments_iter:
        segments.append({
            "start": seg.start,
            "end": seg.end,
            "text": seg.text.strip()
        })

    print(f"  {len(segments)} segmentos encontrados")
    return segments


def translate_segments(client: genai.Client, segments: list[dict]) -> list[Segment]:
    """
    Paso 2: Traducir cada segmento de forma literal.
    """
    print("Paso 2: Traduciendo segmentos...")

    # Preparar lista de textos
    texts = [seg["text"] for seg in segments]
    texts_numbered = "\n".join([f'{i}: "{text}"' for i, text in enumerate(texts)])

    prompt = f"""Traduce estos textos de inglés a español de forma natural y completa.

TEXTOS:
{texts_numbered}

Responde ÚNICAMENTE con un JSON array de strings (solo las traducciones, sin numeración):
["traducción 1", "traducción 2", ...]

Sin bloques de código ni texto adicional."""

    response = client.models.generate_content(
        model="gemini-3-flash-preview",
        contents=prompt
    )

    response_text = response.text.strip()
    if response_text.startswith("```"):
        lines = response_text.split("\n")
        response_text = "\n".join(lines[1:])
        response_text = response_text.rsplit("```", 1)[0]

    translations = json.loads(response_text)

    # Combinar transcripción con traducciones
    result = []
    for seg, trans in zip(segments, translations):
        result.append(Segment(
            start=seg["start"],
            end=seg["end"],
            original=seg["text"],
            translated=trans
        ))

    print(f"{len(result)} segmentos traducidos")
    return result


def transcribe_and_translate(client: genai.Client, audio_path: str) -> list[Segment]:
    """
    Transcribe y traduce el audio en dos pasos separados.
    """
    # Paso 1: Transcribir con timestamps usando Whisper
    segments = transcribe_with_timestamps(audio_path)

    # Paso 2: Traducir con Gemini
    return translate_segments(client, segments)


async def generate_segment_audio(text: str, output_path: str, voice: str) -> None:
    """Genera audio TTS para un segmento usando edge-tts."""
    communicate = edge_tts.Communicate(text, voice)
    await communicate.save(output_path)


def adjust_audio_duration(input_path: str, output_path: str, target_duration: float) -> None:
    """
    Ajusta la duración del audio para que coincida con la duración objetivo.
    Usa ffmpeg atempo para acelerar (máximo 1.5x) o desacelerar.
    """
    current_duration = get_audio_duration_ffprobe(input_path)

    if current_duration <= 0 or target_duration <= 0:
        subprocess.run(["cp", input_path, output_path], check=True)
        return

    tempo = current_duration / target_duration

    # Limitar el tempo para mantener audio natural (muy poca aceleración)
    if tempo > 1.15:
        tempo = 1.15  # Máximo 15% más rápido para que suene natural
    elif tempo < 0.85:
        tempo = 0.85  # Máximo 15% más lento

    if 0.99 <= tempo <= 1.01:
        # No necesita ajuste
        subprocess.run(["cp", input_path, output_path], check=True)
        return

    # ffmpeg atempo solo acepta valores entre 0.5 y 2.0
    cmd = [
        "ffmpeg", "-y", "-i", input_path,
        "-filter:a", f"atempo={tempo}",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def create_silence(duration_ms: int, output_path: str) -> None:
    """Crea un archivo de audio con silencio de la duración especificada."""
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
    """Concatena múltiples archivos de audio usando ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", file_list_path,
        "-acodec", "libmp3lame",
        output_path
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def create_synced_audio(segments: list[Segment], voice: str, total_duration: float, temp_dir: str) -> str:
    """
    Crea el audio final sincronizado combinando todos los segmentos.
    """
    print("Generando audio doblado...")

    async def generate_all_segments():
        for i, segment in enumerate(segments):
            segment_path = os.path.join(temp_dir, f"segment_{i}.mp3")
            await generate_segment_audio(segment.translated, segment_path, voice)
            print(f"  Segmento {i+1}/{len(segments)}: \"{segment.translated[:40]}...\"")

    # Generar todos los segmentos de audio
    asyncio.run(generate_all_segments())

    # Lista de archivos para concatenar en orden
    audio_parts = []
    current_time = 0.0

    for i, segment in enumerate(segments):
        segment_path = os.path.join(temp_dir, f"segment_{i}.mp3")
        adjusted_path = os.path.join(temp_dir, f"segment_{i}_adjusted.mp3")

        segment_duration = segment.end - segment.start

        # Si hay un gap antes de este segmento, agregar silencio
        gap_before = segment.start - current_time
        if gap_before > 0.05:  # Solo si el gap es significativo (>50ms)
            silence_path = os.path.join(temp_dir, f"silence_{i}.mp3")
            create_silence(int(gap_before * 1000), silence_path)
            audio_parts.append(silence_path)

        # Ajustar duración del segmento si es necesario
        adjust_audio_duration(segment_path, adjusted_path, segment_duration)

        # Verificar que el archivo ajustado existe
        if os.path.exists(adjusted_path):
            audio_parts.append(adjusted_path)
        else:
            audio_parts.append(segment_path)

        current_time = segment.end

    # Si hay silencio al final
    if current_time < total_duration:
        final_silence = os.path.join(temp_dir, "silence_final.mp3")
        create_silence(int((total_duration - current_time) * 1000), final_silence)
        audio_parts.append(final_silence)

    # Crear archivo de lista para ffmpeg concat
    list_file = os.path.join(temp_dir, "concat_list.txt")
    with open(list_file, "w") as f:
        for part in audio_parts:
            f.write(f"file '{part}'\n")

    # Concatenar todos los archivos
    output_path = os.path.join(temp_dir, "dubbed_audio.mp3")
    concatenate_audio_files(list_file, output_path)

    print("Audio doblado generado")
    return output_path


def combine_video_audio(video_path: str, audio_path: str, output_path: str, video_duration: float) -> None:
    """
    Combina el video original con el nuevo audio doblado.
    Si el audio es más largo, ralentiza el video para que coincida.
    """
    print(f"Combinando video con audio doblado...")

    # Obtener duración del audio
    audio_duration = get_audio_duration_ffprobe(audio_path)

    if audio_duration > video_duration:
        # Calcular factor de ralentización (máximo 1.15x más lento)
        speed_factor = video_duration / audio_duration
        if speed_factor < 0.87:  # No ralentizar más del 15%
            speed_factor = 0.87

        print(f"  Audio más largo ({audio_duration:.1f}s vs {video_duration:.1f}s)")
        print(f"  Ajustando velocidad del video a {speed_factor:.2f}x")

        # Ralentizar video y combinar con audio
        cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-i", audio_path,
            "-filter_complex", f"[0:v]setpts={1/speed_factor}*PTS[v]",
            "-map", "[v]",
            "-map", "1:a:0",
            "-c:v", "libx264",  # Re-encode video
            "-preset", "fast",
            "-c:a", "aac",
            output_path
        ]
    else:
        # Audio cabe en el video, copiar video sin cambios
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
    print(f"Video final: {output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Dubbing automatico de videos: Ingles -> Espanol"
    )
    parser.add_argument("video", help="Ruta al video de entrada")
    parser.add_argument(
        "-o", "--output",
        help="Ruta al video de salida (por defecto: video_dubbed.mp4)"
    )
    parser.add_argument(
        "-v", "--voice",
        default="es-ES-AlvaroNeural",
        help="Voz de edge-tts a usar (por defecto: es-ES-AlvaroNeural)"
    )

    args = parser.parse_args()

    # Cargar variables de entorno
    load_dotenv()

    # Configurar Gemini
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY no encontrada en .env")
        return 1

    client = genai.Client(api_key=api_key)

    # Verificar que el video existe
    video_path = args.video
    if not os.path.exists(video_path):
        print(f"Error: Video no encontrado: {video_path}")
        return 1

    # Determinar ruta de salida
    if args.output:
        output_path = args.output
    else:
        video_stem = Path(video_path).stem
        output_path = f"{video_stem}_dubbed.mp4"

    print(f"\nIniciando dubbing de: {video_path}")
    print(f"   Voz: {args.voice}")
    print(f"   Salida: {output_path}\n")

    # Obtener duración del video
    total_duration = get_video_duration(video_path)
    print(f"Duracion del video: {total_duration:.2f} segundos\n")

    with tempfile.TemporaryDirectory() as temp_dir:
        # Paso 1: Extraer audio
        audio_path = os.path.join(temp_dir, "extracted_audio.wav")
        extract_audio(video_path, audio_path)

        # Paso 2: Transcribir y traducir con Gemini
        segments = transcribe_and_translate(client, audio_path)

        # Mostrar segmentos
        print("\nSegmentos:")
        for i, seg in enumerate(segments):
            print(f"   [{seg.start:.1f}s - {seg.end:.1f}s]")
            print(f"   EN: {seg.original}")
            print(f"   ES: {seg.translated}\n")

        # Paso 3: Generar audio sincronizado
        dubbed_audio = create_synced_audio(segments, args.voice, total_duration, temp_dir)

        # Paso 4: Combinar video con audio doblado
        combine_video_audio(video_path, dubbed_audio, output_path, total_duration)

    print(f"\nDubbing completado! Video guardado en: {output_path}")
    return 0


if __name__ == "__main__":
    exit(main())

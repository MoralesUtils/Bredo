import subprocess
import sys
import os
import tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import stft, istft
from scipy.ndimage import gaussian_filter

EXTENSIONES_VALIDAS = {".opus", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".wav"}
MODOS_VALIDOS = {"x2": 2, "x4": 4, "x8": 8, "max": 8}

def obtener_info_audio(ruta_entrada):
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate", "-of", "default=noprint_wrappers=1:nokey=1",
        str(ruta_entrada)
    ]
    resultado = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    return int(resultado.stdout.strip())

def calcular_fs_destino(fs_original, modo):
    multiplicador = MODOS_VALIDOS[modo]
    es_familia_44 = (fs_original % 44100 == 0) or (fs_original in (11025, 22050, 44100, 88200, 176400, 352800))
    
    # Tope máximo DXD (x8 de 44.1kHz o 48kHz) para no exceder límites de FLAC (655.35 kHz)
    fs_techo = 352800 if es_familia_44 else 384000
    fs_calculado = fs_original * multiplicador
    
    return min(fs_calculado, fs_techo)

def procesar_upscale(ruta_entrada, modo="x8"):
    ruta_entrada = Path(ruta_entrada)
    if not ruta_entrada.exists():
        print("Path not found.")
        return

    fs_original = obtener_info_audio(ruta_entrada)
    fs_destino = calcular_fs_destino(fs_original, modo)

    if fs_destino <= fs_original:
        print(f"Skipping '{ruta_entrada.name}' — already at {fs_original} Hz (target: {fs_destino} Hz).")
        return

    etiqueta_modo = "x8_max" if modo in ("x8", "max") else modo
    ruta_salida = ruta_entrada.with_name(f"{ruta_entrada.stem}_upscaled_{etiqueta_modo}_{fs_destino / 1000:g}kHz_24bit.flac")
    
    if ruta_salida.exists():
        print(f"Already exists. We're going to skip it — {ruta_salida.name}")
        return

    print(f"Processing [{etiqueta_modo.upper()}] — {fs_original} Hz → {fs_destino} Hz  '{ruta_entrada.name}'")

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_wav = os.path.join(temp_dir, "temp_input.wav")
        temp_out_wav = os.path.join(temp_dir, "temp_output.wav")

        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(ruta_entrada),
            "-af", f"aresample={fs_destino}:resampler=soxr",
            "-acodec", "pcm_f32le", temp_wav
        ], check=True)

        audio, _ = sf.read(temp_wav, dtype="float32")
        es_mono = False
        if audio.ndim == 1:
            audio = audio[:, np.newaxis]
            es_mono = True

        nperseg = 4096
        noverlap = 3072
        canales_procesados = []

        for ch in range(audio.shape[1]):
            f, t, Zxx = stft(audio[:, ch], fs=fs_destino, nperseg=nperseg, noverlap=noverlap)
            
            idx_bajo = np.argmin(np.abs(f - 9000.0))
            idx_alto = np.argmin(np.abs(f - 14200.0))
            banda_ref = np.abs(Zxx[idx_bajo:idx_alto, :])
            
            mapa_energia = gaussian_filter(banda_ref, sigma=(2.0, 2.5))
            
            idx_soldadura = np.argmin(np.abs(f - 13800.0))
            n_bins_ext = len(f) - idx_soldadura
            n_frames = Zxx.shape[1]
            
            indices_origen = np.linspace(0, mapa_energia.shape[0] - 1, n_bins_ext)
            indices_origen = np.clip(
                indices_origen + np.sin(np.linspace(0, 12, n_bins_ext)) * 3.0,
                0,
                mapa_energia.shape[0] - 1
            ).astype(int)
            envolvente_2d = mapa_energia[indices_origen, :]
            envolvente_2d = gaussian_filter(envolvente_2d, sigma=(1.5, 3.0))

            progreso = np.linspace(0.0, 1.0, n_bins_ext)[:, np.newaxis]
            curva_caida = np.exp(- (progreso ** 0.85) * 5.1)
            
            ruido_complejo = (np.random.normal(0, 1, (n_bins_ext, n_frames)) + 
                              1j * np.random.normal(0, 1, (n_bins_ext, n_frames))) * 0.707
            
            resp_micro = gaussian_filter(np.random.normal(1.0, 0.25, (n_bins_ext, 1)), sigma=4.0)
            extension = ruido_complejo * envolvente_2d * curva_caida * resp_micro * 1.1

            Zxx_nuevo = Zxx.copy()
            idx_fin_fade = np.argmin(np.abs(f - 16500.0))
            n_fade = idx_fin_fade - idx_soldadura
            fade_in = np.linspace(0.0, 1.0, n_fade)[:, np.newaxis]
            
            Zxx_nuevo[idx_soldadura:idx_fin_fade, :] = (
                Zxx_nuevo[idx_soldadura:idx_fin_fade, :] + 
                extension[:n_fade, :] * fade_in
            )
            Zxx_nuevo[idx_fin_fade:, :] = extension[n_fade:, :]

            _, audio_rec = istft(Zxx_nuevo, fs=fs_destino, nperseg=nperseg, noverlap=noverlap)
            canales_procesados.append(audio_rec[:audio.shape[0]])

        audio_final = np.column_stack(canales_procesados)
        audio_final += np.random.normal(0, 1.2e-5, audio_final.shape)

        pico_max = np.max(np.abs(audio_final))
        if pico_max > 0.99:
            audio_final = (audio_final / pico_max) * 0.99

        if es_mono:
            audio_final = audio_final[:, 0]

        sf.write(temp_out_wav, audio_final, fs_destino, subtype="PCM_24")

        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-i", temp_out_wav,
            "-i", str(ruta_entrada),
            "-map", "0:a",
            "-map", "1:v?",
            "-map_metadata", "1",
            "-map_metadata", "1:s:a",
            "-sample_fmt", "s32", "-ar", str(fs_destino),
            "-c:a", "flac", "-compression_level", "8",
            "-c:v", "copy",
            "-disposition:v", "attached_pic",
            str(ruta_salida)
        ], check=True)

        print(f"Done — saved to {ruta_salida.name}.")

def procesar_ruta(ruta_objetivo, modo):
    ruta = Path(ruta_objetivo)
    if not ruta.exists():
        print("The specified path does not exist.")
        return

    if ruta.is_file():
        procesar_upscale(ruta, modo)
        return

    archivos = sorted([
        p for p in ruta.rglob("*")
        if p.is_file()
        and p.suffix.lower() in EXTENSIONES_VALIDAS
        and "_upscaled_" not in p.stem
    ])

    if not archivos:
        print("No supported audio file was found in the folder.")
        return

    total = len(archivos)
    print(f"Found {total} files to process (Mode: {modo.upper()}).\n")

    for i, archivo in enumerate(archivos, start=1):
        print(f"[{i}/{total}] ", end="")
        try:
            procesar_upscale(archivo, modo)
        except Exception as e:
            print(f"Error processing '{archivo.name}': {e}")

def pedir_modo_interactivo():
    print("Selecciona el factor de reescalado:")
    print("  [1] x2       (ej. 44.1kHz → 88.2kHz  | 48kHz → 96kHz)")
    print("  [2] x4       (ej. 44.1kHz → 176.4kHz | 48kHz → 192kHz)")
    print("  [3] x8 (max) (ej. 44.1kHz → 352.8kHz | 48kHz → 384kHz)")
    
    opciones = {
        "1": "x2", "x2": "x2", "2": "x2",
        "4": "x4", "x4": "x4",
        "3": "x8", "8": "x8", "x8": "x8", "max": "x8"
    }
    while True:
        eleccion = input("Opción [x2 / x4 / x8] (Enter para 'x8'): ").strip().lower()
        if eleccion == "":
            return "x8"
        if eleccion in opciones:
            return opciones[eleccion]
        print("Opción no válida. Escribe x2, x4, x8 o max.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Invalid input. Type: python Bredo.py [file / folder] [x2 | x4 | x8 | max]")
        sys.exit(1)

    ruta_arg = sys.argv[1]
    
    if len(sys.argv) >= 3:
        modo_arg = sys.argv[2].lower()
        if modo_arg not in MODOS_VALIDOS:
            print(f"Invalid mode '{modo_arg}'. Valid options: x2, x4, x8, max")
            sys.exit(1)
    else:
        modo_arg = pedir_modo_interactivo()

    procesar_ruta(ruta_arg, modo_arg)

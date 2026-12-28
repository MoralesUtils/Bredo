import subprocess
import sys
import os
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

def procesar_upscale(ruta_entrada, modo="x8"):
    ruta_entrada = Path(ruta_entrada)
    if not ruta_entrada.exists():
        print(f"Path not found.")
        return

    fs_original = obtener_info_audio(ruta_entrada)
    if fs_original % 44100 == 0 or fs_original in (11025, 22050, 44100, 88200, 176400, 352800):
        fs_techo = 352800
    else:
        fs_techo = 384000

    fs_destino = min(fs_original * MODOS_VALIDOS[modo], fs_techo)

    if fs_destino <= fs_original:
        print(f"Already at {fs_original} Hz. We're going to skip it — {ruta_entrada.name}")
        return

    ruta_salida = ruta_entrada.with_name(f"{ruta_entrada.stem}_upscaled_{fs_destino // 1000}kHz_24bit.flac")
    if ruta_salida.exists():
        print(f"Already exists. We're going to skip it — {ruta_salida.name}")
        return

    print(f"Processing — {fs_original} Hz → {fs_destino} Hz  '{ruta_entrada.name}'")

    temp_wav = "temp_input.wav"
    temp_out_wav = "temp_output.wav"

    try:
        subprocess.run([
            "ffmpeg", "-y", "-v", "error", "-i", str(ruta_entrada),
            "-af", f"aresample={fs_destino}:resampler=soxr",
            "-acodec", "pcm_f64le", temp_wav
        ], check=True)

        audio, _ = sf.read(temp_wav, dtype="float64")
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

        print(f"Done — saved to {ruta_salida}.")

    finally:
        for temp in (temp_wav, temp_out_wav):
            if os.path.exists(temp):
                os.remove(temp)

def procesar_ruta(ruta_objetivo, modo="x8"):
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
    print(f"Found {total} files to process.\n")

    for i, archivo in enumerate(archivos, start=1):
        print(f"[{i}/{total}] ", end="")
        try:
            procesar_upscale(archivo, modo)
        except Exception as e:
            print(f"Error processing '{archivo.name}'.: {e}")

def seleccionar_modo():
    while True:
        modo = input("Select upscaling factor (x2, x4, x8 / max) — default 'x8'.").strip().lower()
        if not modo:
            return "x8"
        if modo in MODOS_VALIDOS:
            return modo
        print("Invalid option. Type 'x2', 'x4', 'x8' or 'max'.")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Invalid input. Type 'python Bredo.py [file / folder] [x2 / x4 / x8 / max]'")
    elif len(sys.argv) >= 3:
        modo_arg = sys.argv[2].lower()
        if modo_arg not in MODOS_VALIDOS:
            print("Invalid option. Type 'python Bredo.py [file / folder] [x2 / x4 / x8 / max]'")
        else:
            procesar_ruta(sys.argv[1], modo_arg)
    else:
        modo_sel = seleccionar_modo()
        procesar_ruta(sys.argv[1], modo_sel)

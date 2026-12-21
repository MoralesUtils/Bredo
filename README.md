# Bredo

> **Smart audio spectrum upscaler without AI**

**Bredo** is a lightweight, deterministic CLI tool that automatically detects the original sample rate of your audio files and reconstructs their high-frequency spectrum up to **176.4 kHz** or **192 kHz**—24-bit FLAC—preserving original metadata and cover art without relying on neural networks or AI hallucinations.

---

## Features

- **No AI** — uses Short-Time Fourier Transform (STFT), spectral envelope mapping, and `libsoxr` resampling for predictable, artifact-free high-frequency extension.

- **Automatic Master Detection**

  - `44.1 kHz` family — `11.025`, `22.05`, `44.1`, `88.2` kHz → **24-bit, 176.4 kHz in FLAC**.

  - `48 kHz` family — `48`, `96` kHz and more → **24-bit, 192 kHz in FLAC**.

- **Batch & Recursive Processing** — pass a single audio file or an entire folder to process subfolders automatically.

- **Metadata & Cover Art Preservation** — keeps all tags and embedded album artwork intact.

- **Supported Formats** — `.flac`, `.wav`, `.opus`, `.ogg`, `.mp3`, `.m4a`, `.aac`.

---

## Requirements

See [the requirements](Python/REQUIREMENTS.md) for the full list of Python packages and system dependencies — `FFmpeg` with `libsoxr` and `ffprobe`.

### Quick Install

```bash
pip install numpy scipy soundfile
```

---

## Usage

Run `Bredo.py` from your terminal passing either a file or a directory path.

```bash
python Bredo.py [file / folder]
```

### Examples

```bash
# Process a single track
python Bredo.py "audio.flac"

# Process an entire music folder recursively
python Bredo.py "/home/username/Music"
```

---

## License

This project is licensed under the [MIT License](LICENSE).

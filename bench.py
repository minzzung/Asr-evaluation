# bench.py : Whisper, Vosk, Wav2Vec2 ASR 성능 비교 (TXT 기준: WER/CER/RTF)
# -------------------------------------------------------------------------
# - dataset/audio/*.wav|mp3|mp4 ...  와 dataset/refs/*.txt  매칭
# - Whisper / Vosk / Wav2Vec2-ko 전사 → TXT 정규화 후 WER/CER/RTF 계산
# - 결과: results/details.csv, results/summary.json
# - 옵션 --save-hyp : results/hyp/<engine>/<file>.txt 저장
# -------------------------------------------------------------------------

from __future__ import annotations
import os, sys, time, json, argparse, re, shutil, subprocess
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Any, List, Tuple
import numpy as np
import librosa
import psutil
from tqdm import tqdm
import jiwer

# Whisper
import whisper

# Vosk
from vosk import Model as VoskModel, KaldiRecognizer

# Hugging Face Wav2Vec2
from transformers import pipeline


# ------------------------- 공용 유틸 -------------------------

def _find_ffmpeg() -> str:
    cmd = os.environ.get("FFMPEG_CMD")
    if cmd and Path(cmd).exists():
        return cmd
    cmd = shutil.which("ffmpeg")
    if cmd:
        return cmd
    for c in [r"C:\ffmpeg\bin\ffmpeg.exe",
              r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
              r"C:\Program Files (x86)\ffmpeg\bin\ffmpeg.exe"]:
        if Path(c).exists():
            return c
    raise RuntimeError("ffmpeg 실행 파일을 찾을 수 없습니다. PATH 또는 FFMPEG_CMD 확인.")

def read_audio_16k_mono(path: Path) -> Tuple[np.ndarray, int, float]:
    """비오디오 컨테이너(mp4 등)는 ffmpeg로 디코딩, 나머지는 librosa로 16kHz mono 로딩."""
    ext = path.suffix.lower()
    try:
        if ext in {".wav",".flac",".ogg",".wma",".aac",".mp3",".m4a"}:
            y, sr = librosa.load(str(path), sr=16000, mono=True)
            return y.astype(np.float32), 16000, len(y)/16000.0
        else:
            ff = _find_ffmpeg()
            cmd = [ff, "-v", "error", "-i", str(path),
                   "-f", "s16le", "-acodec", "pcm_s16le", "-ac", "1", "-ar", "16000", "pipe:1"]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            audio = np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0
            return audio, 16000, len(audio)/16000.0
    except Exception:
        y, sr = librosa.load(str(path), sr=16000, mono=True)
        return y.astype(np.float32), 16000, len(y)/16000.0

def normalize_text(text: str) -> str:
    """언어 불문 공통 정규화: 영문 소문자화 + 비단어문자 제거 + 공백정리."""
    if not text:
        return ""
    t = text.strip().casefold()
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def cer(ref: str, hyp: str) -> float:
    return jiwer.cer(ref, hyp)

def wer(ref: str, hyp: str) -> float:
    return jiwer.wer(ref, hyp)

def rtf(process_time_sec: float, audio_dur_sec: float) -> float:
    return process_time_sec / max(audio_dur_sec, 1e-6)

def mem_rss_mb() -> float:
    p = psutil.Process(os.getpid())
    return p.memory_info().rss / (1024 ** 2)

def save_hyp_text(out_root: Path, engine: str, base: str, text: str):
    out_dir = out_root / "hyp" / engine
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{base}.txt").write_text((text or "").strip() + "\n", encoding="utf-8")


# ------------------------- 백엔드들 -------------------------

@dataclass
class WhisperBackend:
    size: str = "small"     # tiny|base|small|medium|large
    device: str = "cpu"     # cpu|cuda
    language: str = "ko"    # 한국어 고정

    def __post_init__(self):
        self.model = whisper.load_model(self.size, device=self.device)

    def transcribe(self, audio_path: Path) -> str:
        # ✅ TXT 비교용: 타임스탬프 생성 끔
        result = self.model.transcribe(
            str(audio_path),
            language=self.language,
            verbose=False,
            without_timestamps=True,
            task="transcribe",
            temperature=0.0
        )
        return result.get("text","").strip()


@dataclass
class VoskBackend:
    model_path: str

    def __post_init__(self):
        self.model = VoskModel(self.model_path)

    def transcribe(self, audio_path: Path) -> str:
        y, sr, _ = read_audio_16k_mono(audio_path)
        pcm16 = (y * 32767).astype(np.int16).tobytes()
        rec = KaldiRecognizer(self.model, 16000)
        rec.SetWords(True)
        chunk = 16000 * 2  # 1초 분량(바이트)
        for i in range(0, len(pcm16), chunk):
            rec.AcceptWaveform(pcm16[i:i+chunk])
        import json as _json
        res = _json.loads(rec.FinalResult())
        return res.get("text","").strip()


@dataclass
class HFBackend:
    model_id: str = "kresnik/wav2vec2-large-xlsr-korean"
    device: str = "cpu"  # "cpu" 또는 "0","1" 같은 GPU index 문자열

    def __post_init__(self):
        dev = -1 if self.device == "cpu" else int(self.device)
        self.pipe = pipeline("automatic-speech-recognition", model=self.model_id, device=dev)

    def transcribe(self, audio_path: Path) -> str:
        y, sr, _ = read_audio_16k_mono(audio_path)
        out = self.pipe({"array": y, "sampling_rate": 16000})
        return (out["text"] if isinstance(out, dict) else out[0]["text"]).strip()


# ------------------------- 벤치마크 본체 -------------------------

def run_benchmark(args):
    dataset_dir = Path(args.dataset)
    audio_dir = dataset_dir / "audio"
    ref_dir = dataset_dir / "refs"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 엔진 준비
    engines: Dict[str, Any] = {}
    if args.whisper_size:
        engines[f"whisper_{args.whisper_size}"] = WhisperBackend(
            size=args.whisper_size, device=args.whisper_device, language="ko"
        )
    if args.vosk_model:
        engines["vosk"] = VoskBackend(model_path=args.vosk_model)
    if args.hf_model:
        engines["wav2vec2"] = HFBackend(model_id=args.hf_model, device=args.hf_device)

    # 대상 파일
    allowed_ext = {".wav",".mp3",".m4a",".flac",".ogg",".wma",".aac",".mp4",".mkv",".webm",".m4v"}
    audio_files = sorted([p for p in audio_dir.rglob("*") if p.is_file() and p.suffix.lower() in allowed_ext])

    print(f"[INFO] Found {len(audio_files)} audio files under {audio_dir}")
    for _p in audio_files[:5]:
        print(f"  - {_p.name}")
    if not audio_files:
        print(f"[ERROR] No audio files in: {audio_dir}", file=sys.stderr)
        return

    rows: List[Dict[str, Any]] = []
    summary: Dict[str, Dict[str, float]] = {k: {"wer":0, "cer":0, "rtf":0, "count":0, "dur_sum":0} for k in engines}

    for wav_path in tqdm(audio_files, desc="Benchmark"):
        base = wav_path.stem
        ref_path = ref_dir / f"{base}.txt"
        if not ref_path.exists():
            print(f"[WARN] reference not found for {base}, skip", file=sys.stderr)
            continue

        ref_text = normalize_text(ref_path.read_text(encoding="utf-8"))
        try:
            _, _, dur = read_audio_16k_mono(wav_path)
        except Exception:
            dur = 0.0

        for name, engine in engines.items():
            mem_before = mem_rss_mb()
            t0 = time.perf_counter()
            try:
                hyp = engine.transcribe(wav_path)
            except Exception as e:
                hyp = ""
                print(f"[ERROR] {name} failed on {base}: {e}", file=sys.stderr)
            t1 = time.perf_counter()
            mem_after = mem_rss_mb()

            if args.save_hyp:
                save_hyp_text(out_dir, name, base, hyp)

            hyp_norm = normalize_text(hyp)
            _wer = wer(ref_text, hyp_norm)
            _cer = cer(ref_text, hyp_norm)
            _rtf = rtf(t1 - t0, dur)

            rows.append({
                "file": base,
                "engine": name,
                "dur_sec": round(dur, 3),
                "time_sec": round(t1 - t0, 3),
                "RTF": round(_rtf, 6),
                "WER": round(_wer, 4),
                "CER": round(_cer, 4),
                "mem_before_mb": round(mem_before, 1),
                "mem_after_mb": round(mem_after, 1),
                "hypothesis": hyp.strip()
            })

            summary[name]["wer"] += _wer
            summary[name]["cer"] += _cer
            summary[name]["rtf"] += _rtf
            summary[name]["count"] += 1
            summary[name]["dur_sum"] += dur

    # details.csv
    import csv
    csv_path = out_dir / "details.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    # summary.json
    report = {}
    for name, stat in summary.items():
        c = max(1, int(stat["count"]))
        report[name] = {
            "files": c,
            "WER_avg": round(stat["wer"]/c, 4),
            "CER_avg": round(stat["cer"]/c, 4),
            "RTF_avg": round(stat["rtf"]/c, 6),
            "WER_dur_weighted": round(
                np.average(
                    [r["WER"] for r in rows if r["engine"]==name],
                    weights=[r["dur_sec"] for r in rows if r["engine"]==name]
                ) if any(r["engine"]==name for r in rows) else 0.0, 4),
        }

    (out_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n== Summary ==")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n[OK] Saved: {csv_path}")
    print(f"[OK] Saved: {out_dir/'summary.json'}")


# ------------------------- CLI -------------------------

def parse_args():
    ap = argparse.ArgumentParser(description="ASR benchmark (TXT-based WER/CER/RTF)")
    ap.add_argument("--dataset", type=str, required=True, help="dataset folder (with audio/ and refs/)")
    ap.add_argument("--out", type=str, required=True, help="output folder")
    # Whisper
    ap.add_argument("--whisper-size", type=str, default="small", help="tiny|base|small|medium|large")
    ap.add_argument("--whisper-device", type=str, default="cpu", help="cpu|cuda")
    # Vosk
    ap.add_argument("--vosk-model", type=str, default="", help="path to Vosk model dir (Korean)")
    # HF Wav2Vec2
    ap.add_argument("--hf-model", type=str, default="kresnik/wav2vec2-large-xlsr-korean")
    ap.add_argument("--hf-device", type=str, default="cpu", help="cpu or GPU index like 0")
    # 옵션
    ap.add_argument("--save-hyp", action="store_true", help="엔진별 전사 텍스트 저장")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(args)

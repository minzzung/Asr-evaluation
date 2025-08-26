# ASR Benchmark (Whisper / Vosk / Wav2Vec2)

한국어 음성 인식 모델 성능을 비교하기 위한 벤치마크 스크립트입니다.  
**Whisper, Vosk, Hugging Face Wav2Vec2** 모델을 대상으로 **WER / CER / RTF** 성능을 측정합니다.

---

## 📂 프로젝트 구조

```bash
asr-benchmark/
├─ bench.py # 메인 실행 스크립트
├─ requirements.txt # 패키지 의존성
├─ .gitignore # 불필요 파일 무시 설정
├─ dataset/ # 테스트 데이터셋
│ ├─ audio/ # 오디오 파일 (wav, mp3, mp4 ...)
│ └─ refs/ # 정답 텍스트 (.txt)
└─ results/ # 실행 결과 (자동 생성)


```

## ⚙️ 설치
```bash
git clone https://github.com/사용자명/asr-benchmark.git
cd asr-benchmark

# 가상환경 생성 및 패키지 설치
python -m venv venv
source venv/bin/activate   # (Windows: venv\Scripts\activate)

pip install -r requirements.txt
```

## ⚙️ 실행 예시
```bash
python bench.py \
  --dataset ./dataset \
  --out ./results \
  --whisper-size medium --whisper-device cpu \
  --vosk-model ./models/vosk-model-small-ko-0.22 \
  --hf-model kresnik/wav2vec2-large-xlsr-korean --hf-device cpu \
  --save-hyp
```
# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

데스크톱용 손글씨 숫자 인식 앱. scikit-learn MLP를 MNIST로 훈련하고, Tkinter GUI 캔버스에서 마우스로 그린 숫자를 실시간으로 예측한다. 루트의 `digit_recognizer.py`를 기반으로 한다.

## 폴더 구조

```
desktop_version/
├── main.py              # 진입점 (if __name__ == "__main__")
├── app.py               # DigitRecognizerApp (Tkinter GUI 클래스)
├── model.py             # load_or_train_model() — 학습/저장/로드
├── preprocess.py        # preprocess_canvas() — PIL→28×28 배열 변환
├── assets/
│   └── icon.ico         # (선택) 앱 아이콘
├── models/
│   ├── mnist_mlp_model.pkl
│   └── mnist_scaler.pkl
└── requirements.txt
```

## 실행

```powershell
# 콘솔 포함 (에러 확인용)
python main.py

# 콘솔 없이 (배포용)
pythonw main.py
```

## 의존성 설치

```powershell
pip install -r requirements.txt
# numpy, pillow, scikit-learn
```

## 아키텍처

### 레이어 분리 원칙

| 파일 | 책임 |
|---|---|
| `model.py` | MNIST 다운로드, 학습, pickle 직렬화/역직렬화 |
| `preprocess.py` | PIL 이미지 → 28×28 float32 배열 (MNIST 포맷 맞춤) |
| `app.py` | Tkinter UI, 이벤트 바인딩, 스레드 관리 |
| `main.py` | ttk.Style 설정 후 `DigitRecognizerApp` 실행 |

### 핵심 설계 포인트

- **이중 버퍼**: 스트로크를 `tk.Canvas`(화면 출력)와 `PIL.Image`(예측 입력) 양쪽에 동시 적용.
- **백그라운드 스레드**: 모델 로드/훈련을 daemon thread로 실행해 UI 블로킹 방지.
- **전처리 흐름**: bounding box crop → 정사각형 → 20×20 리사이즈 → 28×28 center-pad (MNIST 표준).

### 주요 상수

| 상수 | 값 | 설명 |
|---|---|---|
| `CANVAS_SIZE` | 280 | 드로잉 캔버스 픽셀 크기 |
| `IMG_SIZE` | 28 | MNIST 이미지 크기 |
| `BRUSH_RADIUS` | 12 | 마우스 브러시 반지름 |

## 모델 재훈련

`models/` 폴더의 pkl 파일을 삭제하고 재실행하면 자동으로 재훈련된다.

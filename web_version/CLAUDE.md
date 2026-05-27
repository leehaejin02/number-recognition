# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

웹 기반 손글씨 숫자 인식 앱. Flask 백엔드가 scikit-learn MLP 모델을 서빙하고, 브라우저의 HTML Canvas에서 그린 숫자를 base64 PNG로 전송해 예측 결과를 JSON으로 반환한다.

## 폴더 구조

```
web_version/
├── app.py                  # Flask 앱 진입점 + 라우트 정의
├── model.py                # load_or_train_model() — 학습/저장/로드
├── preprocess.py           # preprocess_image() — base64→28×28 배열 변환
├── models/
│   ├── mnist_mlp_model.pkl
│   └── mnist_scaler.pkl
├── static/
│   ├── app.js              # Canvas 드로잉 + fetch API 호출
│   └── style.css
├── templates/
│   └── index.html          # 단일 페이지 UI
└── requirements.txt
```

## 실행

```powershell
# 개발 서버 (자동 리로드)
flask --app app run --debug

# 또는
python app.py
```

브라우저에서 `http://127.0.0.1:5000` 접속.

## 의존성 설치

```powershell
pip install -r requirements.txt
# flask, numpy, pillow, scikit-learn
```

## 아키텍처

### 데이터 흐름

```
브라우저 Canvas (마우스 드로잉)
  → JS: canvas.toDataURL("image/png")  [base64]
  → POST /predict  { "image": "<base64>" }
  → preprocess_image(): base64 → PIL → 28×28 float32
  → model.predict_proba()
  → JSON { "digit": 3, "confidence": 0.97, "probabilities": [...] }
  → JS: UI 업데이트 (예측 숫자 + 신뢰도 바)
```

### 레이어 분리 원칙

| 파일 | 책임 |
|---|---|
| `model.py` | MNIST 학습, pickle 직렬화/역직렬화, 앱 시작 시 1회 로드 |
| `preprocess.py` | base64 PNG → grayscale → bounding box crop → 28×28 center-pad |
| `app.py` | Flask 라우트 (`GET /`, `POST /predict`), 모델 인스턴스 관리 |
| `static/app.js` | Canvas 이벤트, fetch 호출, 결과 렌더링 |

### API

| 엔드포인트 | 메서드 | 요청 | 응답 |
|---|---|---|---|
| `/` | GET | — | `index.html` |
| `/predict` | POST | `{ "image": "<base64 PNG>" }` | `{ "digit": int, "confidence": float, "probabilities": float[10] }` |

### 전처리 흐름 (`preprocess.py`)

데스크톱 버전과 동일한 MNIST 포맷을 유지한다: bounding box crop (패딩 포함) → 정사각형 → 20×20 리사이즈 → 28×28 center-pad.  
Canvas 배경은 검정(0), 획은 흰색(255) — MNIST 포맷과 일치하므로 반전 불필요.

### 모델 생명주기

`app.py`가 시작될 때 `model.py`의 `load_or_train_model()`을 1회 호출해 모듈 수준 변수에 저장한다. 요청마다 재로드하지 않는다.

## 모델 재훈련

`models/` 폴더의 pkl 파일을 삭제하고 서버를 재시작하면 자동으로 재훈련된다.

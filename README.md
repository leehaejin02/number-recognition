# 손글씨 숫자 인식기

MNIST 데이터셋으로 학습한 MLP 신경망으로 손글씨 숫자(0–9)를 실시간 예측하는 앱.  
**데스크톱(Tkinter)** 과 **웹(Flask)** 두 가지 버전을 제공한다.

---

## 스크린샷

| 데스크톱 버전 | 웹 버전 |
|---|---|
| Tkinter GUI, 캔버스에 마우스로 그리면 즉시 예측 | 브라우저 Canvas, Flask API로 예측 |

---

## 빠른 시작

### 데스크톱 버전

```powershell
# 의존성 설치
pip install numpy pillow scikit-learn

# 실행 (콘솔 창 포함)
python digit_recognizer.py

# 실행 (콘솔 창 없음)
pythonw digit_recognizer.pyw

# 배치 파일로 실행
숫자인식_실행.bat
```

### 웹 버전

```powershell
cd web_version

# 의존성 설치
pip install -r requirements.txt

# 서버 시작
python app.py
```

브라우저에서 `http://127.0.0.1:5000` 접속.

> **첫 실행 시** MNIST 데이터셋 다운로드 + 모델 학습에 약 1–2분 소요된다.  
> 이후 실행부터는 저장된 모델을 즉시 로드한다.

---

## 사용 방법

1. 검은 캔버스에 마우스(또는 터치)로 숫자를 그린다.
2. 손을 떼는 순간 자동으로 예측 결과가 표시된다.
3. **Predict** 버튼으로 수동 예측, **Clear** 버튼으로 캔버스 초기화.
4. 0–9 각 숫자에 대한 신뢰도 바(%)가 함께 표시된다.

---

## 프로젝트 구조

```
Study-01/
├── digit_recognizer.py       # 데스크톱 앱 (단일 파일)
├── digit_recognizer.pyw      # 콘솔 없는 실행 진입점
├── 숫자인식_실행.bat           # 배치 실행 파일
├── mnist_mlp_model.pkl       # 학습된 모델 캐시 (자동 생성)
├── mnist_scaler.pkl          # StandardScaler 캐시 (자동 생성)
└── web_version/
    ├── app.py                # Flask 라우트
    ├── model.py              # 모델 학습/로드
    ├── preprocess.py         # 이미지 전처리
    ├── models/               # pkl 캐시 파일
    ├── static/
    │   ├── app.js            # Canvas 드로잉 + fetch 호출
    │   └── style.css
    ├── templates/
    │   └── index.html        # 단일 페이지 UI
    └── requirements.txt
```

---

## 아키텍처

### 모델

| 항목 | 내용 |
|---|---|
| 알고리즘 | MLP (Multi-Layer Perceptron) |
| 은닉층 | 256 → 128 노드, ReLU 활성화 |
| 학습 데이터 | MNIST 70,000장 (train 80% / test 20%) |
| 테스트 정확도 | ~97% |

### 전처리 파이프라인

```
캔버스 드로잉 (280×280)
  → 그레이스케일 변환
  → 바운딩 박스 크롭 (패딩 20px 포함)
  → 정사각형으로 패딩
  → 20×20 리사이즈
  → 28×28 중앙 배치  ← MNIST 표준 포맷
  → 784차원 float32 배열 → 모델 입력
```

### 웹 버전 API

| 엔드포인트 | 메서드 | 요청 | 응답 |
|---|---|---|---|
| `/` | GET | — | `index.html` |
| `/predict` | POST | `{ "image": "<base64 PNG>" }` | `{ "digit": int, "confidence": float, "probabilities": float[10] }` |

---

## 의존성

| 패키지 | 용도 |
|---|---|
| `numpy` | 배열 연산 |
| `pillow` | 이미지 처리 |
| `scikit-learn` | MLP 모델, MNIST 로드 |
| `flask` | 웹 버전 서버 (웹 버전만) |

---

## 모델 재훈련

pkl 캐시 파일을 삭제하고 재시작하면 자동으로 재훈련된다.

```powershell
# 데스크톱 버전
Remove-Item mnist_mlp_model.pkl, mnist_scaler.pkl
python digit_recognizer.py

# 웹 버전
Remove-Item web_version\models\mnist_mlp_model.pkl, web_version\models\mnist_scaler.pkl
python web_version\app.py
```

# FX Prediction (환율 예측 프로젝트)

ARIMA + TFT/XGBoost 하이브리드 모델 기반 USD/KRW 환율 예측 프로젝트입니다.

## 프로젝트 개요

### 목표
- USD/KRW 환율의 1일 ahead 예측
- ARIMA(선형) + TFT/XGBoost(비선형) 하이브리드 모델 구현
- Random Walk, ARIMA, Hybrid 모델 성능 비교
- **모델 간 속도(Speed) 비교 분석**

### 핵심 아이디어
```
Final_Pred = ARIMA_Pred (선형 성분) + ML_Pred (비선형 잔차)
```

1. **ARIMA**: 환율의 선형적 추세/자기상관 패턴 학습
2. **TFT**: ARIMA 잔차에서 외생변수를 활용한 비선형 패턴 학습 (Deep Learning)
3. **XGBoost**: ARIMA 잔차에서 Lag Features를 활용한 비선형 패턴 학습 (Tree-based)

## 프로젝트 구조

```
fx_st_prediction/
├── src/
│   ├── crawler.py              # 데이터 수집 모듈
│   ├── process_arima.py        # ARIMA 모델링 (Rolling Forecast)
│   ├── process_tft.py          # TFT 하이브리드 모델
│   ├── process_tft_recent.py   # TFT 2024-2025 예측 (속도 측정)
│   ├── process_xgboost_recent.py # XGBoost 2024-2025 예측 (속도 측정)
│   └── process_patchtst.py     # PatchTST 모델 (참고용)
├── data/
│   ├── raw_data.csv                    # 수집된 원본 데이터
│   ├── arima_residuals.csv             # ARIMA 예측 결과 및 잔차
│   ├── final_predictions_tft.csv       # TFT 하이브리드 최종 예측
│   ├── final_predictions_tft_recent.csv # TFT 2024-2025 예측
│   └── final_predictions_xgb_recent.csv # XGBoost 2024-2025 예측
├── results/
│   ├── arima_analysis.png              # ARIMA 분석 시각화
│   ├── hybrid_tft_result.png           # TFT 하이브리드 결과 시각화
│   ├── tft_2024_2025_result.png        # TFT 2024-2025 결과
│   └── xgboost_2024_2025_result.png    # XGBoost 2024-2025 결과
├── notebooks/     # Jupyter 노트북 (EDA 등)
├── pyproject.toml # 프로젝트 설정 및 의존성
└── README.md
```

## 데이터

### 수집 기간
- **Train**: 2015-01-01 ~ 2023-12-31 (약 2,325일)
- **Test**: 2024-01-01 ~ 2025-12-30 (약 518일, 고변동성 구간)

### 데이터 소스

| 변수 | 설명 | 소스 | Time-Lag |
|------|------|------|----------|
| USD_KRW | 원/달러 환율 (Target) | yfinance | - |
| DXY | 달러 인덱스 | yfinance | t-1 |
| US_Bond_10Y | 미국 10년물 국채 수익률 | yfinance | t-1 |
| WTI | WTI 원유 선물 | yfinance | t-1 |
| Gold | 금 선물 | yfinance | t-1 |
| KOSPI | 코스피 지수 | FinanceDataReader | t |
| KOSPI200 | 코스피200 지수 | FinanceDataReader | t |
| KR_Bond_10Y | 한국 10년물 국채 수익률 | FinanceDataReader | t |
| Volatility | 20일 이동 표준편차 | 파생변수 | t |
| Interest_Diff | 한미 금리차 (US - KR) | 파생변수 | t-1 |

### Time-Lag 전략
- 한국 시장 개장(09:00) 시점에 "알 수 있는" 정보만 사용
- 미국/글로벌 데이터는 `shift(1)` 적용하여 전일 데이터 매핑

## 모델링

### 1. ARIMA (Auto-ARIMA)
- **라이브러리**: pmdarima
- **최적 모델**: ARIMA(0, 1, 1)
- **검정**: ADF Test (단위근 검정)
- **예측 방식**: Rolling Forecast (Walk-Forward Validation)
  - Test 구간에서 One-step ahead 예측 후 실제값으로 업데이트

### 2. TFT (Temporal Fusion Transformer)
- **라이브러리**: NeuralForecast
- **하이퍼파라미터**:
  - `h`: 1 (1일 예측)
  - `input_size`: 60 (60일 look-back)
  - `hidden_size`: 64
  - `max_steps`: 500
- **외생변수 (hist_exog_list)**:
  - DXY, Interest_Diff, Volatility, WTI, Gold
- **예측 방식**: Cross-Validation (n_windows=518, step_size=1)

### 3. XGBoost (Aggressive Mode)
- **라이브러리**: xgboost
- **하이퍼파라미터**:
  - `n_estimators`: 100 (강제 학습, Early Stopping 제거)
  - `learning_rate`: 0.1
  - `max_depth`: 7
  - `reg_alpha`: 0, `reg_lambda`: 0 (규제 완전 제거)
- **Feature Engineering**:
  - Lag Features (1일, 2일 전)
  - RSI_14 (14일 상대강도지수)
  - USD_KRW_Change (전일 대비 변화율)
  - Residual_Change (잔차 변화율)
  - Rolling Features (5일 평균, 표준편차)

## 실험 결과

### Test 기간 성능 비교 (2024-2025 고변동성 구간)

| Model | RMSE | MAE | DA (%) | Speed (sec) |
|-------|------|-----|--------|-------------|
| Random Walk | 8.20 | 6.05 | 46.03 | - |
| **ARIMA Only** | **8.12** | **6.00** | **57.25** | - |
| Hybrid (ARIMA+XGB) | 9.15 | 6.79 | 55.32 | **23.44** |
| Hybrid (ARIMA+TFT) | 11.39 | 8.87 | 51.26 | 942.98 |

### XGBoost vs TFT 상세 비교

| 지표 | XGBoost | TFT | 우위 |
|------|---------|-----|------|
| **RMSE** | 9.15 | 11.39 | XGBoost (+24%) |
| **MAE** | 6.79 | 8.87 | XGBoost (+31%) |
| **DA** | 55.32% | 51.26% | XGBoost (+4%p) |
| **Speed** | 23초 | 943초 | XGBoost (40배 빠름) |

### XGBoost Feature Importance (Top 5)

| 순위 | Feature | Importance |
|------|---------|------------|
| 1 | KOSPI200_lag1 | 0.0626 |
| 2 | KOSPI_lag1 | 0.0485 |
| 3 | KOSPI200_lag2 | 0.0482 |
| 4 | Residual_Change_lag1 | 0.0471 |
| 5 | RSI_14_lag1 | 0.0431 |

### 주요 발견

1. **ARIMA 단독이 최고 성능**: RMSE 8.12, DA 57.25%로 모든 하이브리드 모델보다 우수
2. **XGBoost가 TFT를 압도**: 모든 지표에서 XGBoost가 우수하며, 속도는 40배 빠름
3. **하이브리드 모델의 한계**: ARIMA 잔차가 이미 백색잡음에 가까워 추가 학습 효과 미미
4. **과적합 문제**: 복잡한 모델(TFT, XGBoost)이 학습 데이터 패턴을 과도하게 학습하여 Test 성능 악화
5. **국내 변수 중요**: XGBoost에서 KOSPI/KOSPI200 관련 변수가 가장 높은 Feature Importance

### 결론

> **"환율 예측에서 단순한 모델이 복잡한 모델보다 우수하다"**

- 2024-2025 고변동성 장세에서도 ARIMA(0,1,1)이 가장 안정적인 성능
- 딥러닝(TFT)은 속도 대비 효과가 낮음
- XGBoost는 속도와 해석 가능성 면에서 TFT보다 유리하나, ARIMA 단독 대비 개선 효과 없음

## 설치 및 실행

### 요구사항
- Python 3.10+
- uv (패키지 매니저)

### 설치된 라이브러리

| 카테고리 | 라이브러리 |
|---------|-----------|
| 데이터 분석 | pandas, numpy |
| 머신러닝 | scikit-learn, xgboost |
| 시계열 | pmdarima, statsmodels |
| 딥러닝 | neuralforecast, torch |
| 시각화 | matplotlib, seaborn |
| 금융 데이터 | yfinance, FinanceDataReader, pykrx |

### 실행 방법

```bash
# 프로젝트 디렉토리로 이동
cd fx_st_prediction

# 1. 데이터 수집
uv run python src/crawler.py

# 2. ARIMA 모델링 (잔차 추출)
uv run python src/process_arima.py

# 3-1. TFT 하이브리드 모델 (2024-2025)
uv run python src/process_tft_recent.py

# 3-2. XGBoost 하이브리드 모델 (2024-2025)
uv run python src/process_xgboost_recent.py
```

### 출력 파일

| 파일 | 설명 |
|------|------|
| `data/raw_data.csv` | 수집된 원본 데이터 (2,843행 x 9열) |
| `data/arima_residuals.csv` | ARIMA 예측값 및 잔차 |
| `data/final_predictions_tft_recent.csv` | TFT 2024-2025 예측 |
| `data/final_predictions_xgb_recent.csv` | XGBoost 2024-2025 예측 |
| `results/tft_2024_2025_result.png` | TFT 결과 시각화 |
| `results/xgboost_2024_2025_result.png` | XGBoost 결과 시각화 |

## 참고 사항

### 환율 예측의 어려움
- **효율적 시장 가설(EMH)**: 환율은 이미 모든 정보가 반영되어 예측이 어려움
- **Random Walk 현상**: 환율 변동은 본질적으로 무작위적 특성을 가짐
- **학술적 의의**: "Random Walk를 이기기 어렵다"는 것이 환율 예측의 일반적인 결론

### 본 실험의 시사점
1. **ARIMA의 효율성**: 단순한 통계 모델이 복잡한 ML/DL 모델보다 안정적
2. **속도 vs 성능 Trade-off**: TFT는 XGBoost 대비 40배 느리면서 성능도 낮음
3. **과적합의 위험**: 규제를 풀어도 학습 데이터 패턴 과적합 → Test 성능 악화

### 향후 개선 방향
- Attention 가중치 분석을 통한 중요 변수 해석
- 다양한 예측 기간(h=5, 20 등) 실험
- 추가 외생변수 탐색 (VIX, 신흥국 통화지수 등)
- Ensemble 모델 (ARIMA + XGBoost + TFT 가중 평균)

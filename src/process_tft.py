"""
TFT (Temporal Fusion Transformer) 기반 잔차 예측 모듈 (Hybrid Model)

ARIMA 모델의 잔차(Residuals)를 TFT로 학습하여
선형 성분(ARIMA) + 비선형 성분(TFT)의 하이브리드 예측 수행

모델 변경 이유:
    - PatchTST는 외생변수(hist_exog_list)를 지원하지 않음
    - TFT는 외생변수를 활용한 시계열 예측에 최적화된 모델

모델 구조:
    Input: 과거 잔차 + 외생변수(달러인덱스, 금리차, 변동성 등)
    Output: 미래 잔차 예측
    Final_Pred = ARIMA_Pred + TFT_Pred
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error

# NeuralForecast 임포트
from neuralforecast import NeuralForecast
from neuralforecast.models import TFT

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
ARIMA_RESIDUALS_PATH = "data/arima_residuals.csv"
RAW_DATA_PATH = "data/raw_data.csv"
OUTPUT_PRED_PATH = "data/final_predictions_tft.csv"
OUTPUT_PLOT_PATH = "results/hybrid_tft_result.png"

# Train/Test 분할 기준
TEST_START = "2024-01-01"

# TFT 하이퍼파라미터
HORIZON = 1           # 예측 기간 (1일 ahead)
INPUT_SIZE = 60       # 입력 시퀀스 길이 (60일)
MAX_STEPS = 500       # 학습 스텝 수
HIDDEN_SIZE = 64      # 은닉층 크기 (TFT는 좀 더 복잡하므로 설정)

# 사용할 외생변수 목록
HIST_EXOG_LIST = ['DXY', 'Interest_Diff', 'Volatility', 'WTI', 'Gold']

def load_and_merge_data() -> tuple:
    """데이터 로드 및 병합 (동일함)"""
    print("=" * 60)
    print("TFT 잔차 예측 (외생변수 포함)")
    print("=" * 60)

    print("\n[1/6] 데이터 로드 및 병합")

    # ARIMA 잔차 데이터
    arima_df = pd.read_csv(ARIMA_RESIDUALS_PATH, index_col='Date', parse_dates=True)
    # 원본 데이터 (외생변수 포함)
    raw_df = pd.read_csv(RAW_DATA_PATH, index_col='Date', parse_dates=True)

    # 외생변수 병합
    merged_df = arima_df.copy()
    exog_cols = ['DXY', 'US_Bond_10Y', 'KR_Bond_10Y', 'Volatility', 'WTI', 'Gold']

    if 'Foreigner_Net' in raw_df.columns:
        exog_cols.append('Foreigner_Net')

    for col in exog_cols:
        if col in raw_df.columns:
            merged_df[col] = raw_df[col]

    # 파생변수: 한미 금리차
    if 'US_Bond_10Y' in merged_df.columns and 'KR_Bond_10Y' in merged_df.columns:
        merged_df['Interest_Diff'] = merged_df['US_Bond_10Y'] - merged_df['KR_Bond_10Y']

    # 결측치 처리
    merged_df = merged_df.ffill().bfill()

    # 사용 가능한 외생변수 확인
    available_exog = [col for col in HIST_EXOG_LIST if col in merged_df.columns]
    print(f"  - 외생변수: {available_exog}")

    return merged_df, available_exog

def prepare_neuralforecast_data(merged_df: pd.DataFrame, exog_list: list) -> pd.DataFrame:
    """NeuralForecast 형식 변환"""
    print("\n[2/6] NeuralForecast 형식 변환")

    nf_df = pd.DataFrame({
        'unique_id': 'USD_KRW_residual',
        'ds': merged_df.index,
        'y': merged_df['Residuals'].values
    })

    for col in exog_list:
        nf_df[col] = merged_df[col].values

    return nf_df

def train_tft_with_exog(nf_df: pd.DataFrame, exog_list: list, n_windows: int) -> pd.DataFrame:
    """
    TFT 모델 학습 및 Cross-Validation
    """
    print("\n[3/6] TFT 모델 학습 (외생변수 포함)")
    print(f"  - Horizon: {HORIZON}")
    print(f"  - Input Size: {INPUT_SIZE}")
    print(f"  - 외생변수: {exog_list}")

    # TFT 모델 정의
    # TFT는 hist_exog_list를 통해 과거 변수를 입력받음
    model = TFT(
        h=HORIZON,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        max_steps=MAX_STEPS,
        scaler_type='standard',
        early_stop_patience_steps=-1,
        hist_exog_list=exog_list,  # 외생변수 입력
        random_seed=42
    )

    nf = NeuralForecast(
        models=[model],
        freq='B'
    )

    print(f"\n  Cross-Validation 진행 중 (총 {n_windows}개 윈도우)...")

    cv_results = nf.cross_validation(
        df=nf_df,
        n_windows=n_windows,
        step_size=1
    )

    print(f"  - CV 완료: {len(cv_results):,}개 예측")
    return cv_results

def create_hybrid_predictions(merged_df: pd.DataFrame, cv_results: pd.DataFrame) -> pd.DataFrame:
    """하이브리드 예측값 생성 (PatchTST -> TFT 변경)"""
    print("\n[4/6] 하이브리드 예측값 생성")

    result_df = merged_df[['USD_KRW', 'Split', 'ARIMA_Pred', 'Residuals']].copy()
    result_df['TFT_Pred'] = np.nan

    cv_results = cv_results.copy()
    cv_results['ds'] = pd.to_datetime(cv_results['ds'])
    cv_results = cv_results.set_index('ds')

    test_idx = result_df[result_df['Split'] == 'Test'].index

    for idx in test_idx:
        if idx in cv_results.index:
            # 결과 컬럼명이 'TFT'로 나옴
            result_df.loc[idx, 'TFT_Pred'] = cv_results.loc[idx, 'TFT']

    # Hybrid Calculation
    result_df['Hybrid_Pred'] = result_df['ARIMA_Pred'] + result_df['TFT_Pred'].fillna(0)
    result_df['RW_Pred'] = result_df['USD_KRW'].shift(1)

    return result_df

def evaluate_models(result_df: pd.DataFrame) -> pd.DataFrame:
    """모델 성능 평가"""
    print("\n[5/6] 모델 성능 평가")

    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['TFT_Pred', 'RW_Pred'])
    actual = test_df['USD_KRW'].values

    rw_pred = test_df['RW_Pred'].values
    arima_pred = test_df['ARIMA_Pred'].values
    hybrid_pred = test_df['Hybrid_Pred'].values # TFT Hybrid

    actual_direction = (actual[1:] > actual[:-1]).astype(int)
    rw_direction = (rw_pred[1:] > actual[:-1]).astype(int)
    arima_direction = (arima_pred[1:] > actual[:-1]).astype(int)
    hybrid_direction = (hybrid_pred[1:] > actual[:-1]).astype(int)

    results = []
    models = {
        'Random Walk': rw_pred,
        'ARIMA Only': arima_pred,
        'Hybrid (ARIMA+TFT)': hybrid_pred
    }

    directions = {
        'Random Walk': rw_direction,
        'ARIMA Only': arima_direction,
        'Hybrid (ARIMA+TFT)': hybrid_direction
    }

    for name, pred in models.items():
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        da = (directions[name] == actual_direction).mean() * 100
        results.append({'Model': name, 'RMSE': rmse, 'MAE': mae, 'DA (%)': da})

    perf_df = pd.DataFrame(results)

    print("\n  [Test 기간 성능 비교]")
    print(perf_df.to_string(index=False))

    return perf_df

def create_visualizations(result_df: pd.DataFrame, perf_df: pd.DataFrame):
    """시각화 (TFT 라벨 적용)"""
    print("\n[6/6] 시각화 생성")

    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['TFT_Pred'])
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. Actual vs Hybrid
    ax1 = axes[0, 0]
    ax1.plot(test_df.index, test_df['USD_KRW'], label='Actual', color='black')
    ax1.plot(test_df.index, test_df['ARIMA_Pred'], label='ARIMA', color='blue', alpha=0.6)
    ax1.plot(test_df.index, test_df['Hybrid_Pred'], label='Hybrid (TFT)', color='red', alpha=0.8)
    ax1.set_title('Hybrid Prediction (ARIMA+TFT)')
    ax1.legend()

    # 2. Residuals vs TFT
    ax2 = axes[0, 1]
    ax2.plot(test_df.index, test_df['Residuals'], label='Actual Resid', color='gray', alpha=0.5)
    ax2.plot(test_df.index, test_df['TFT_Pred'], label='TFT Pred', color='green')
    ax2.set_title('Residual Prediction by TFT')
    ax2.legend()

    # 3. Error Distribution
    ax3 = axes[1, 0]
    rw_error = test_df['USD_KRW'] - test_df['RW_Pred']
    arima_error = test_df['USD_KRW'] - test_df['ARIMA_Pred']
    hybrid_error = test_df['USD_KRW'] - test_df['Hybrid_Pred']
    ax3.boxplot([rw_error, arima_error, hybrid_error],
                labels=['Random Walk', 'ARIMA', 'Hybrid (TFT)'])
    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_title('Prediction Error Distribution')

    # 4. Bar Chart
    ax4 = axes[1, 1]
    x = np.arange(len(perf_df))
    ax4.bar(x, perf_df['RMSE'], label='RMSE')
    ax4.set_xticks(x)
    ax4.set_xticklabels(perf_df['Model'], rotation=15)
    ax4.set_title('Model Performance')

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH)
    print(f"  - 시각화 저장: {OUTPUT_PLOT_PATH}")

def main():
    merged_df, exog_list = load_and_merge_data()
    nf_df = prepare_neuralforecast_data(merged_df, exog_list)
    n_windows = (merged_df['Split'] == 'Test').sum()

    # TFT 학습
    cv_results = train_tft_with_exog(nf_df, exog_list, n_windows)

    result_df = create_hybrid_predictions(merged_df, cv_results)
    perf_df = evaluate_models(result_df)
    create_visualizations(result_df, perf_df)

    result_df.to_csv(OUTPUT_PRED_PATH)
    print("\n[완료] TFT Hybrid 모델링 종료")

if __name__ == "__main__":
    main()

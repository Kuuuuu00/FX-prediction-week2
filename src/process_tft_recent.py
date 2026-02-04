"""
TFT (Temporal Fusion Transformer) 기반 잔차 예측 모듈 (2024-2025 예측)

ARIMA 모델의 잔차(Residuals)를 TFT로 학습하여
선형 성분(ARIMA) + 비선형 성분(TFT)의 하이브리드 예측 수행

XGBoost와 동일한 조건에서 비교:
    - Train: 2015-2023
    - Test: 2024-2025 (고변동성 구간)
    - 속도(Speed) 측정 포함
"""

import os
import time
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pmdarima import auto_arima

from neuralforecast import NeuralForecast
from neuralforecast.models import TFT

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
RAW_DATA_PATH = "data/raw_data.csv"
OUTPUT_PRED_PATH = "data/final_predictions_tft_recent.csv"
OUTPUT_PLOT_PATH = "results/tft_2024_2025_result.png"

# 기간 설정
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"

# TFT 하이퍼파라미터
HORIZON = 1
INPUT_SIZE = 60
MAX_STEPS = 500
HIDDEN_SIZE = 64

# 외생변수 목록
HIST_EXOG_LIST = ['DXY', 'Interest_Diff', 'Volatility', 'WTI', 'Gold']


# ============================================================
# 한글 폰트 설정
# ============================================================
def setup_korean_font():
    """matplotlib 한글 폰트 설정"""
    font_candidates = [
        '/usr/share/fonts/truetype/nanum/NanumGothic.ttf',
        '/usr/share/fonts/truetype/nanum/NanumBarunGothic.ttf',
        '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
        '/Library/Fonts/AppleGothic.ttf',
    ]
    for font_path in font_candidates:
        if os.path.exists(font_path):
            try:
                fm.fontManager.addfont(font_path)
                font_name = fm.FontProperties(fname=font_path).get_name()
                plt.rcParams['font.family'] = font_name
                plt.rcParams['axes.unicode_minus'] = False
                return
            except Exception:
                continue
    plt.rcParams['font.family'] = 'DejaVu Sans'
    plt.rcParams['axes.unicode_minus'] = False


# ============================================================
# Step 1: 데이터 로드 및 ARIMA 학습
# ============================================================
def load_data() -> pd.DataFrame:
    """데이터 로드 및 전처리"""
    print("\n[1/6] 데이터 로드")

    df = pd.read_csv(RAW_DATA_PATH, index_col='Date', parse_dates=True)
    df = df.ffill().bfill()

    # Train/Test Split 레이블
    df['Split'] = 'Train'
    df.loc[df.index >= TEST_START, 'Split'] = 'Test'

    train_count = (df['Split'] == 'Train').sum()
    test_count = (df['Split'] == 'Test').sum()

    print(f"  - 전체 데이터: {len(df)}행")
    print(f"  - 기간: {df.index.min().date()} ~ {df.index.max().date()}")
    print(f"  - Train: {train_count}행 (~{TRAIN_END})")
    print(f"  - Test: {test_count}행 ({TEST_START}~)")

    return df


def train_arima_and_forecast(df: pd.DataFrame) -> pd.DataFrame:
    """ARIMA 학습 및 Rolling Forecast"""
    print("\n[2/6] ARIMA 모델링 (Rolling Forecast)")

    train_df = df[df['Split'] == 'Train'].copy()
    test_df = df[df['Split'] == 'Test'].copy()

    y_train = train_df['USD_KRW']

    # Auto-ARIMA
    print("  - Auto-ARIMA 파라미터 탐색 중...")
    arima_model = auto_arima(
        y_train,
        start_p=0, max_p=5,
        start_q=0, max_q=5,
        d=None, max_d=2,
        seasonal=False,
        trace=False,
        suppress_warnings=True,
        stepwise=True
    )

    order = arima_model.order
    print(f"  - 최적 모델: ARIMA{order}")

    # Train 구간 In-sample 예측
    df['ARIMA_Pred'] = np.nan
    train_fitted = arima_model.predict_in_sample()
    df.loc[train_df.index, 'ARIMA_Pred'] = train_fitted

    # Test 구간 Rolling Forecast
    print(f"  - Test Rolling Forecast ({len(test_df)}일)...")
    test_preds = []

    for i, (idx, row) in enumerate(test_df.iterrows()):
        pred_result = arima_model.predict(n_periods=1)
        pred = float(pred_result.iloc[0]) if hasattr(pred_result, 'iloc') else float(pred_result[0])
        test_preds.append(pred)
        arima_model.update([row['USD_KRW']])

        if (i + 1) % 100 == 0:
            print(f"    {i+1}/{len(test_df)}일 완료...")

    df.loc[test_df.index, 'ARIMA_Pred'] = test_preds

    # 잔차 계산
    df['Residuals'] = df['USD_KRW'] - df['ARIMA_Pred']

    # ARIMA 성능
    test_actual = df.loc[test_df.index, 'USD_KRW']
    test_pred = df.loc[test_df.index, 'ARIMA_Pred']
    arima_rmse = np.sqrt(mean_squared_error(test_actual, test_pred))
    print(f"  - ARIMA Test RMSE: {arima_rmse:.4f}")

    return df


# ============================================================
# Step 2: 외생변수 준비
# ============================================================
def prepare_exog_features(df: pd.DataFrame) -> tuple:
    """외생변수 준비"""
    print("\n[3/6] 외생변수 준비")

    result_df = df.copy()

    # 파생변수: 한미 금리차
    if 'US_Bond_10Y' in result_df.columns and 'KR_Bond_10Y' in result_df.columns:
        result_df['Interest_Diff'] = result_df['US_Bond_10Y'] - result_df['KR_Bond_10Y']

    # 사용 가능한 외생변수 확인
    available_exog = [col for col in HIST_EXOG_LIST if col in result_df.columns]
    print(f"  - 사용 가능한 외생변수: {available_exog}")

    return result_df, available_exog


# ============================================================
# Step 3: TFT 학습
# ============================================================
def train_tft(df: pd.DataFrame, exog_list: list) -> tuple:
    """TFT 모델 학습 및 Cross-Validation"""
    print("\n[4/6] TFT 모델 학습")
    print(f"  - Horizon: {HORIZON}")
    print(f"  - Input Size: {INPUT_SIZE}")
    print(f"  - Max Steps: {MAX_STEPS}")
    print(f"  - 외생변수: {exog_list}")

    # NeuralForecast 형식으로 변환
    nf_df = pd.DataFrame({
        'unique_id': 'USD_KRW_residual',
        'ds': df.index,
        'y': df['Residuals'].values
    })

    for col in exog_list:
        nf_df[col] = df[col].values

    n_windows = (df['Split'] == 'Test').sum()
    print(f"  - CV 윈도우 수: {n_windows}")

    # TFT 모델 정의
    model = TFT(
        h=HORIZON,
        input_size=INPUT_SIZE,
        hidden_size=HIDDEN_SIZE,
        max_steps=MAX_STEPS,
        scaler_type='standard',
        early_stop_patience_steps=-1,
        hist_exog_list=exog_list,
        random_seed=42
    )

    nf = NeuralForecast(models=[model], freq='B')

    print(f"  - Cross-Validation 진행 중...")
    cv_results = nf.cross_validation(
        df=nf_df,
        n_windows=n_windows,
        step_size=1
    )

    print(f"  - CV 완료: {len(cv_results)}개 예측")

    return cv_results, df


# ============================================================
# 하이브리드 예측 및 평가
# ============================================================
def create_hybrid_and_evaluate(df: pd.DataFrame, cv_results: pd.DataFrame,
                                exec_time: float) -> tuple:
    """하이브리드 예측 생성 및 성능 평가"""
    print("\n[5/6] 하이브리드 예측 및 평가")

    result_df = df[['USD_KRW', 'Split', 'ARIMA_Pred', 'Residuals', 'Volatility']].copy()
    result_df['TFT_Pred'] = np.nan

    cv_results = cv_results.copy()
    cv_results['ds'] = pd.to_datetime(cv_results['ds'])
    cv_results = cv_results.set_index('ds')

    test_idx = result_df[result_df['Split'] == 'Test'].index

    for idx in test_idx:
        if idx in cv_results.index:
            result_df.loc[idx, 'TFT_Pred'] = cv_results.loc[idx, 'TFT']

    # Hybrid = ARIMA + TFT
    result_df['Hybrid_Pred'] = result_df['ARIMA_Pred'] + result_df['TFT_Pred'].fillna(0)

    # Random Walk
    result_df['RW_Pred'] = result_df['USD_KRW'].shift(1)

    # 평가 (Test 구간)
    test_eval = result_df[result_df['Split'] == 'Test'].dropna(subset=['TFT_Pred', 'RW_Pred'])
    actual = test_eval['USD_KRW'].values

    models = {
        'Random Walk': test_eval['RW_Pred'].values,
        'ARIMA Only': test_eval['ARIMA_Pred'].values,
        'Hybrid (ARIMA+TFT)': test_eval['Hybrid_Pred'].values
    }

    # Directional Accuracy
    actual_dir = (actual[1:] > actual[:-1]).astype(int)

    results = []
    for name, pred in models.items():
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        pred_dir = (pred[1:] > actual[:-1]).astype(int)
        da = (pred_dir == actual_dir).mean() * 100
        results.append({
            'Model': name,
            'RMSE': rmse,
            'MAE': mae,
            'DA (%)': da,
            'Speed (sec)': exec_time if name == 'Hybrid (ARIMA+TFT)' else '-'
        })

    perf_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("2024-2025 Test 기간 성능 비교 (TFT)")
    print("=" * 70)
    print(perf_df.to_string(index=False))
    print(f"\n총 소요 시간: {exec_time:.4f}초")

    return result_df, perf_df


# ============================================================
# 시각화
# ============================================================
def create_visualization(result_df: pd.DataFrame, perf_df: pd.DataFrame):
    """2024-2025 예측 결과 시각화"""
    print("\n[6/6] 시각화 생성")
    setup_korean_font()

    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['TFT_Pred'])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # (좌상) 실제 vs 예측 환율
    ax1 = axes[0, 0]
    ax1.plot(test_df.index, test_df['USD_KRW'], label='Actual', color='black', linewidth=1.5)
    ax1.plot(test_df.index, test_df['ARIMA_Pred'], label='ARIMA', color='blue', alpha=0.6)
    ax1.plot(test_df.index, test_df['Hybrid_Pred'], label='Hybrid (ARIMA+TFT)', color='red', alpha=0.8)
    ax1.set_title('USD/KRW Exchange Rate Prediction (2024-2025)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('KRW')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # (우상) 잔차 예측 비교
    ax2 = axes[0, 1]
    ax2.plot(test_df.index, test_df['Residuals'], label='Actual Residuals', color='gray', alpha=0.5, linewidth=1)
    ax2.plot(test_df.index, test_df['TFT_Pred'], label='TFT Predicted', color='green', alpha=0.8, linewidth=1)
    ax2.set_title('Residual Prediction (Actual vs TFT)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Residuals')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)

    # (좌하) 예측 오차 vs 변동성 Scatter
    ax3 = axes[1, 0]
    hybrid_error = np.abs(test_df['USD_KRW'] - test_df['Hybrid_Pred'])
    ax3.scatter(test_df['Volatility'], hybrid_error, alpha=0.5, c='steelblue', s=20)
    ax3.set_xlabel('Volatility')
    ax3.set_ylabel('Absolute Error')
    ax3.set_title('Error vs Volatility Correlation', fontsize=12, fontweight='bold')

    # 상관계수 표시
    corr = np.corrcoef(test_df['Volatility'], hybrid_error)[0, 1]
    ax3.text(0.05, 0.95, f'Correlation: {corr:.3f}', transform=ax3.transAxes,
             fontsize=10, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax3.grid(True, alpha=0.3)

    # (우하) 모델 성능 비교
    ax4 = axes[1, 1]
    x = np.arange(len(perf_df))
    width = 0.25

    ax4.bar(x - width, perf_df['RMSE'], width, label='RMSE', color='steelblue')
    ax4.bar(x, perf_df['MAE'], width, label='MAE', color='darkorange')
    ax4.bar(x + width, perf_df['DA (%)'] / 10, width, label='DA(%)/10', color='green', alpha=0.7)

    ax4.set_xticks(x)
    ax4.set_xticklabels(perf_df['Model'], rotation=15, ha='right')
    ax4.set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH, dpi=150, bbox_inches='tight')
    print(f"  - 저장: {OUTPUT_PLOT_PATH}")


# ============================================================
# 메인 실행
# ============================================================
def main():
    print("=" * 70)
    print("ARIMA + TFT Hybrid Model (2024-2025 High Volatility Period)")
    print("=" * 70)

    # 시작 시간 기록
    start_time = time.time()

    # Step 1: 데이터 로드 및 ARIMA
    df = load_data()
    df = train_arima_and_forecast(df)

    # Step 2: 외생변수 준비
    df, exog_list = prepare_exog_features(df)

    # Step 3: TFT 학습
    cv_results, df = train_tft(df, exog_list)

    # 종료 시간 기록
    end_time = time.time()
    exec_time = end_time - start_time

    # 평가 및 시각화
    result_df, perf_df = create_hybrid_and_evaluate(df, cv_results, exec_time)
    create_visualization(result_df, perf_df)

    # 결과 저장
    result_df.to_csv(OUTPUT_PRED_PATH)
    print(f"\n  - 예측 결과 저장: {OUTPUT_PRED_PATH}")

    print("\n" + "=" * 70)
    print("완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()

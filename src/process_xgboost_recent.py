"""
ARIMA + XGBoost 하이브리드 모델 (2024-2025 고변동성 구간 예측)

목표:
    - 2015-2023 데이터로 학습, 2024-2025 최근 고변동성 구간 예측
    - ARIMA(선형) + XGBoost(비선형) 하이브리드로 정확도 향상
    - 실행 속도(Training + Inference) 측정 포함

구조:
    Step 1: ARIMA Baseline (Rolling Forecast)
    Step 2: Feature Engineering (Lag Features)
    Step 3: XGBoost Residual Correction
    Final_Pred = ARIMA_Pred + XGB_Pred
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
from xgboost import XGBRegressor

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
RAW_DATA_PATH = "data/raw_data.csv"
OUTPUT_PRED_PATH = "data/final_predictions_xgb_recent.csv"
OUTPUT_PLOT_PATH = "results/xgboost_2024_2025_result.png"

# 기간 설정
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"

# 외생변수 목록
EXOG_COLS = ['DXY', 'US_Bond_10Y', 'KR_Bond_10Y', 'WTI', 'Gold',
             'KOSPI', 'KOSPI200', 'Volatility']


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
    print("\n[1/5] 데이터 로드")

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
    print("\n[2/5] ARIMA 모델링 (Rolling Forecast)")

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
        # numpy array 또는 pandas Series 모두 대응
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
# Step 2: Feature Engineering (Aggressive Version)
# ============================================================
def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """RSI (Relative Strength Index) 계산"""
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    avg_gain = gain.rolling(window=period, min_periods=period).mean()
    avg_loss = loss.rolling(window=period, min_periods=period).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi


def create_features(df: pd.DataFrame) -> tuple:
    """XGBoost용 Lag Features + 기술적 지표 생성 (Aggressive Version)"""
    print("\n[3/5] Feature Engineering (Aggressive)")

    result_df = df.copy()
    feature_cols = []

    # 외생변수 Lag Features (1일, 2일 전)
    for col in EXOG_COLS:
        if col in result_df.columns:
            for lag in [1, 2]:
                lag_name = f"{col}_lag{lag}"
                result_df[lag_name] = result_df[col].shift(lag)
                feature_cols.append(lag_name)

    # 파생변수: 한미 금리차
    if 'US_Bond_10Y' in result_df.columns and 'KR_Bond_10Y' in result_df.columns:
        result_df['Interest_Diff'] = result_df['US_Bond_10Y'] - result_df['KR_Bond_10Y']
        for lag in [1, 2]:
            lag_name = f"Interest_Diff_lag{lag}"
            result_df[lag_name] = result_df['Interest_Diff'].shift(lag)
            feature_cols.append(lag_name)

    # 잔차 Lag Features
    for lag in [1, 2, 3, 5]:
        lag_name = f"Residual_lag{lag}"
        result_df[lag_name] = result_df['Residuals'].shift(lag)
        feature_cols.append(lag_name)

    # Rolling Features
    result_df['Residual_roll5_mean'] = result_df['Residuals'].shift(1).rolling(5).mean()
    result_df['USD_KRW_roll5_std'] = result_df['USD_KRW'].shift(1).rolling(5).std()
    feature_cols.extend(['Residual_roll5_mean', 'USD_KRW_roll5_std'])

    # ============================================================
    # [신규] 기술적 지표 추가 (Aggressive Features)
    # ============================================================
    # 1. USD_KRW 변화율 (Rate of Change)
    result_df['USD_KRW_Change'] = (
        (result_df['USD_KRW'] - result_df['USD_KRW'].shift(1)) /
        result_df['USD_KRW'].shift(1)
    )
    result_df['USD_KRW_Change_lag1'] = result_df['USD_KRW_Change'].shift(1)
    feature_cols.append('USD_KRW_Change_lag1')

    # 2. RSI (Relative Strength Index, 14일)
    result_df['RSI_14'] = compute_rsi(result_df['USD_KRW'], period=14)
    result_df['RSI_14_lag1'] = result_df['RSI_14'].shift(1)  # Data Leakage 방지
    feature_cols.append('RSI_14_lag1')

    # 3. 잔차 변화율
    result_df['Residual_Change'] = result_df['Residuals'] - result_df['Residuals'].shift(1)
    result_df['Residual_Change_lag1'] = result_df['Residual_Change'].shift(1)
    feature_cols.append('Residual_Change_lag1')

    # 결측치 제거
    result_df = result_df.dropna(subset=feature_cols)

    print(f"  - 생성된 피처 수: {len(feature_cols)}")
    print(f"  - 신규 추가: USD_KRW_Change_lag1, RSI_14_lag1, Residual_Change_lag1")
    print(f"  - 피처 생성 후 데이터: {len(result_df)}행")

    return result_df, feature_cols


# ============================================================
# Step 3: XGBoost 학습
# ============================================================
def train_xgboost(df: pd.DataFrame, feature_cols: list) -> tuple:
    """XGBoost로 잔차 예측"""
    print("\n[4/5] XGBoost 학습")

    train_df = df[df['Split'] == 'Train'].copy()
    test_df = df[df['Split'] == 'Test'].copy()

    X_train = train_df[feature_cols]
    y_train = train_df['Residuals']
    X_test = test_df[feature_cols]
    y_test = test_df['Residuals']

    print(f"  - Train: {len(X_train)}행, Test: {len(X_test)}행")

    # Validation set (Train 마지막 20%)
    val_size = int(len(X_train) * 0.2)
    X_tr, X_val = X_train.iloc[:-val_size], X_train.iloc[-val_size:]
    y_tr, y_val = y_train.iloc[:-val_size], y_train.iloc[-val_size:]

    # 모델 정의 및 학습 (강제 학습 모드: 과적합 유도)
    model = XGBRegressor(
        objective='reg:squarederror',
        n_estimators=100,        # 100회 강제 학습 (Early Stopping 없음)
        learning_rate=0.1,       # 빠른 학습
        max_depth=7,             # 복잡한 패턴 허용
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0,             # L1 규제 완전 제거
        reg_lambda=0,            # L2 규제 완전 제거 (과적합 유도)
        random_state=42,
        n_jobs=-1
        # early_stopping_rounds 제거 - 강제로 100회 학습
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    print(f"  - 강제 학습 완료: {model.n_estimators} iterations (no early stopping)")
    # Validation RMSE 계산
    val_pred = model.predict(X_val)
    val_rmse = np.sqrt(mean_squared_error(y_val, val_pred))
    print(f"  - Validation RMSE: {val_rmse:.4f}")

    # Test 예측
    y_pred = model.predict(X_test)

    # Feature Importance 상위 5개
    importance = pd.Series(model.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print(f"  - Top 5 Features:")
    for i, (feat, score) in enumerate(importance.head(5).items()):
        print(f"    {i+1}. {feat}: {score:.4f}")

    return model, y_pred, test_df


# ============================================================
# 하이브리드 예측 및 평가
# ============================================================
def create_hybrid_and_evaluate(df: pd.DataFrame, y_pred: np.ndarray,
                                test_df: pd.DataFrame, exec_time: float) -> pd.DataFrame:
    """하이브리드 예측 생성 및 성능 평가"""
    print("\n[5/5] 하이브리드 예측 및 평가")

    result_df = df.copy()
    result_df['XGB_Pred'] = np.nan
    result_df.loc[test_df.index, 'XGB_Pred'] = y_pred

    # Hybrid = ARIMA + XGBoost
    result_df['Hybrid_Pred'] = result_df['ARIMA_Pred'] + result_df['XGB_Pred'].fillna(0)

    # Random Walk
    result_df['RW_Pred'] = result_df['USD_KRW'].shift(1)

    # 평가 (Test 구간)
    test_eval = result_df[result_df['Split'] == 'Test'].dropna(subset=['XGB_Pred', 'RW_Pred'])
    actual = test_eval['USD_KRW'].values

    models = {
        'Random Walk': test_eval['RW_Pred'].values,
        'ARIMA Only': test_eval['ARIMA_Pred'].values,
        'Hybrid (ARIMA+XGB)': test_eval['Hybrid_Pred'].values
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
            'Speed (sec)': exec_time if name == 'Hybrid (ARIMA+XGB)' else '-'
        })

    perf_df = pd.DataFrame(results)

    print("\n" + "=" * 70)
    print("2024-2025 Test 기간 성능 비교")
    print("=" * 70)
    print(perf_df.to_string(index=False))
    print(f"\n총 소요 시간: {exec_time:.4f}초")

    return result_df, perf_df


# ============================================================
# 시각화
# ============================================================
def create_visualization(result_df: pd.DataFrame, perf_df: pd.DataFrame):
    """2024-2025 예측 결과 시각화"""
    print("\n시각화 생성 중...")
    setup_korean_font()

    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['XGB_Pred'])

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    # (좌상) 실제 vs 예측 환율
    ax1 = axes[0, 0]
    ax1.plot(test_df.index, test_df['USD_KRW'], label='Actual', color='black', linewidth=1.5)
    ax1.plot(test_df.index, test_df['ARIMA_Pred'], label='ARIMA', color='blue', alpha=0.6)
    ax1.plot(test_df.index, test_df['Hybrid_Pred'], label='Hybrid (ARIMA+XGB)', color='red', alpha=0.8)
    ax1.set_title('USD/KRW Exchange Rate Prediction (2024-2025)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('KRW')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # (우상) 잔차 예측 비교
    ax2 = axes[0, 1]
    ax2.plot(test_df.index, test_df['Residuals'], label='Actual Residuals', color='gray', alpha=0.5, linewidth=1)
    ax2.plot(test_df.index, test_df['XGB_Pred'], label='XGB Predicted', color='green', alpha=0.8, linewidth=1)
    ax2.set_title('Residual Prediction (Actual vs XGBoost)', fontsize=12, fontweight='bold')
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
    print("ARIMA + XGBoost Hybrid Model (2024-2025 High Volatility Period)")
    print("=" * 70)

    # 시작 시간 기록
    start_time = time.time()

    # Step 1: 데이터 로드 및 ARIMA
    df = load_data()
    df = train_arima_and_forecast(df)

    # Step 2: Feature Engineering
    df, feature_cols = create_features(df)

    # Step 3: XGBoost 학습
    model, y_pred, test_df = train_xgboost(df, feature_cols)

    # 종료 시간 기록
    end_time = time.time()
    exec_time = end_time - start_time

    # 평가 및 시각화
    result_df, perf_df = create_hybrid_and_evaluate(df, y_pred, test_df, exec_time)
    create_visualization(result_df, perf_df)

    # 결과 저장
    result_df.to_csv(OUTPUT_PRED_PATH)
    print(f"\n  - 예측 결과 저장: {OUTPUT_PRED_PATH}")

    print("\n" + "=" * 70)
    print("완료!")
    print("=" * 70)


if __name__ == "__main__":
    main()

"""
ARIMA 모델링 및 잔차(Residual) 추출 모듈

하이브리드 모델의 첫 번째 단계:
1. USD/KRW 환율 데이터에 대해 ARIMA 모델 적합
2. 잔차(Residual) 추출 → PatchTST 입력으로 사용

Time-Series Split:
    - Train: 2015년 ~ 2023년 (9년)
    - Test: 2024년 ~ 2025년 (2년)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

from statsmodels.tsa.stattools import adfuller
from pmdarima import auto_arima

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
INPUT_PATH = "data/raw_data.csv"
OUTPUT_PATH = "data/arima_residuals.csv"
RESULTS_DIR = "results"

# Train/Test 분리 기준
TRAIN_END = "2023-12-31"
TEST_START = "2024-01-01"


def load_data() -> pd.DataFrame:
    """
    raw_data.csv 로드 및 전처리

    Returns:
        Date 인덱스를 가진 DataFrame
    """
    print("=" * 60)
    print("ARIMA 모델링 시작")
    print("=" * 60)

    print("\n[1/6] 데이터 로드")
    df = pd.read_csv(INPUT_PATH, parse_dates=['Date'], index_col='Date')
    print(f"  - 데이터 크기: {df.shape[0]:,}행 × {df.shape[1]}열")
    print(f"  - 기간: {df.index.min().date()} ~ {df.index.max().date()}")

    return df


def train_test_split(df: pd.DataFrame) -> tuple:
    """
    시계열 순서를 유지하며 Train/Test 분리

    Args:
        df: 전체 데이터프레임

    Returns:
        (train_df, test_df) 튜플
    """
    print("\n[2/6] Train/Test 분리 (Time-Series Split)")

    train_df = df[df.index <= TRAIN_END].copy()
    test_df = df[df.index >= TEST_START].copy()

    print(f"  - Train: {train_df.index.min().date()} ~ {train_df.index.max().date()} ({len(train_df):,}일)")
    print(f"  - Test:  {test_df.index.min().date()} ~ {test_df.index.max().date()} ({len(test_df):,}일)")

    return train_df, test_df


def adf_test(series: pd.Series, name: str = "USD_KRW") -> dict:
    """
    Augmented Dickey-Fuller 정상성 검정

    귀무가설(H0): 단위근이 존재한다 (비정상 시계열)
    대립가설(H1): 단위근이 존재하지 않는다 (정상 시계열)

    Args:
        series: 검정할 시계열 데이터
        name: 시계열 이름

    Returns:
        검정 결과 딕셔너리
    """
    print("\n[3/6] 정상성 검정 (ADF Test)")

    result = adfuller(series.dropna(), autolag='AIC')

    adf_result = {
        'ADF Statistic': result[0],
        'p-value': result[1],
        'Lags Used': result[2],
        'Observations': result[3],
        'Critical Values': result[4]
    }

    print(f"  - ADF Statistic: {adf_result['ADF Statistic']:.4f}")
    print(f"  - p-value: {adf_result['p-value']:.4f}")
    print(f"  - Lags Used: {adf_result['Lags Used']}")
    print(f"  - Critical Values:")
    for key, value in adf_result['Critical Values'].items():
        print(f"      {key}: {value:.4f}")

    # 정상성 판단
    if adf_result['p-value'] > 0.05:
        print(f"\n  ⚠️  [연구 기록] p-value > 0.05 → 비정상(Non-stationary) 데이터")
        print(f"      Auto-ARIMA가 차분(d)을 자동으로 결정합니다.")
    else:
        print(f"\n  ✓  [연구 기록] p-value ≤ 0.05 → 정상(Stationary) 데이터")

    return adf_result


def fit_auto_arima(train_series: pd.Series) -> object:
    """
    Auto-ARIMA를 사용하여 최적 모델 탐색

    Args:
        train_series: 훈련 데이터 시계열

    Returns:
        학습된 ARIMA 모델 객체
    """
    print("\n[4/6] Auto-ARIMA 모델링")
    print("  - 최적 (p, d, q) 파라미터 탐색 중...")

    model = auto_arima(
        train_series,
        start_p=0, max_p=5,
        start_q=0, max_q=5,
        d=None,  # 자동 결정
        max_d=2,
        seasonal=False,  # 비계절성 모델
        stepwise=True,   # 단계적 탐색 (빠름)
        suppress_warnings=True,
        error_action='ignore',
        trace=False,
        information_criterion='aic'
    )

    # 모델 요약 출력
    order = model.order
    print(f"\n  [최적 모델] ARIMA{order}")
    print(f"  - AIC: {model.aic():.2f}")
    print(f"  - BIC: {model.bic():.2f}")

    # 모델 계수 출력
    print(f"\n  [모델 계수]")
    params = model.params()
    param_names = model.param_names if hasattr(model, 'param_names') else [f'param_{i}' for i in range(len(params))]
    for name, value in zip(param_names, params):
        print(f"    {name}: {value:.6f}")

    return model


def generate_predictions_and_residuals(
    model: object,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame
) -> pd.DataFrame:
    """
    전체 기간에 대한 예측값과 잔차 생성 (Rolling Forecast 적용)

    Rolling Forecast (Walk-Forward Validation):
        Test 구간에서 한 번에 예측(Multi-step)하는 대신,
        실제 값을 하나씩 관측하며 갱신하는 One-step ahead 예측 적용.
        이렇게 해야 ARIMA가 직전까지의 추세를 반영하여 선형 정보를 제거하고,
        PatchTST가 순수한 비선형 잔차만 학습할 수 있음.

    Args:
        model: 학습된 ARIMA 모델
        train_df: 훈련 데이터
        test_df: 테스트 데이터
        full_df: 전체 데이터

    Returns:
        예측값과 잔차가 포함된 DataFrame
    """
    print("\n[5/6] 예측값 및 잔차(Residual) 계산")

    # 결과 저장용 DataFrame
    result_df = pd.DataFrame(index=full_df.index)
    result_df['USD_KRW'] = full_df['USD_KRW']

    # Split 컬럼 추가
    result_df['Split'] = 'Train'
    result_df.loc[result_df.index >= TEST_START, 'Split'] = 'Test'

    # Train/Test 인덱스
    train_idx = result_df[result_df['Split'] == 'Train'].index
    test_idx = result_df[result_df['Split'] == 'Test'].index

    # ---------------------------------------------------------
    # 1. Train 구간: In-sample 예측
    # ---------------------------------------------------------
    print("  - Train 구간 예측 (in-sample)...")
    train_pred = model.predict_in_sample()

    # ---------------------------------------------------------
    # 2. Test 구간: Rolling Forecast (One-step ahead)
    # ---------------------------------------------------------
    print("  - Test 구간 예측 (Rolling Forecast)...")
    print(f"    총 {len(test_df)}일 예측 중...", end='')

    test_pred = []
    # Test 데이터를 하나씩 순회하며 예측 -> 업데이트
    # 모델 파라미터를 다시 학습(refit)하는 게 아니라, 관측값만 업데이트(update)
    for i, new_ob in enumerate(test_df['USD_KRW']):
        # 1 step 예측
        fc = model.predict(n_periods=1)
        # 결과가 Series나 array로 나올 수 있어 값만 추출
        pred_val = fc.iloc[0] if isinstance(fc, pd.Series) else fc[0]
        test_pred.append(pred_val)

        # 모델에 실제 관측값 업데이트 (State 갱신)
        model.update(new_ob)

        # 진행률 표시
        if (i + 1) % 100 == 0:
            print(f"\r    {i+1}/{len(test_df)}일 완료...", end='')

    print(f"\r    {len(test_df)}/{len(test_df)}일 완료!")

    # ---------------------------------------------------------
    # 3. 결과 병합 및 잔차 계산
    # ---------------------------------------------------------
    # 예측값 할당
    result_df['ARIMA_Pred'] = np.nan
    result_df.loc[train_idx, 'ARIMA_Pred'] = train_pred
    result_df.loc[test_idx, 'ARIMA_Pred'] = test_pred

    # 잔차 계산: Residual = Actual - Predicted
    result_df['Residuals'] = result_df['USD_KRW'] - result_df['ARIMA_Pred']

    # 결측치 제거
    result_df = result_df.dropna(subset=['ARIMA_Pred', 'Residuals'])

    # 통계 출력
    print(f"\n  [잔차 통계]")
    train_res = result_df[result_df['Split'] == 'Train']['Residuals']
    test_res = result_df[result_df['Split'] == 'Test']['Residuals']
    print(f"    - Train 잔차 평균: {train_res.mean():.4f}")
    print(f"    - Train 잔차 표준편차: {train_res.std():.4f}")
    print(f"    - Test 잔차 평균: {test_res.mean():.4f}")
    print(f"    - Test 잔차 표준편차: {test_res.std():.4f}")

    # 예측 성능 (RMSE, MAE)
    from sklearn.metrics import mean_squared_error, mean_absolute_error

    train_mask = result_df['Split'] == 'Train'
    test_mask = result_df['Split'] == 'Test'

    train_rmse = np.sqrt(mean_squared_error(
        result_df.loc[train_mask, 'USD_KRW'],
        result_df.loc[train_mask, 'ARIMA_Pred']
    ))
    test_rmse = np.sqrt(mean_squared_error(
        result_df.loc[test_mask, 'USD_KRW'],
        result_df.loc[test_mask, 'ARIMA_Pred']
    ))

    train_mae = mean_absolute_error(
        result_df.loc[train_mask, 'USD_KRW'],
        result_df.loc[train_mask, 'ARIMA_Pred']
    )
    test_mae = mean_absolute_error(
        result_df.loc[test_mask, 'USD_KRW'],
        result_df.loc[test_mask, 'ARIMA_Pred']
    )

    print(f"\n  [예측 성능 (ARIMA Only)]")
    print(f"    - Train RMSE: {train_rmse:.4f}, MAE: {train_mae:.4f}")
    print(f"    - Test RMSE:  {test_rmse:.4f}, MAE: {test_mae:.4f}")
    print(f"    * Rolling Forecast 적용으로 One-step ahead 예측 수행")

    return result_df


def create_visualizations(result_df: pd.DataFrame, model: object):
    """
    분석 결과 시각화

    생성 그래프:
        1. 실제값 vs ARIMA 예측값
        2. 잔차 분포

    Args:
        result_df: 예측 결과 DataFrame
        model: 학습된 ARIMA 모델
    """
    print("\n[6/6] 시각화 생성")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('ARIMA Model Analysis for USD/KRW Exchange Rate', fontsize=14, fontweight='bold')

    # 1. 실제값 vs 예측값 (전체 기간)
    ax1 = axes[0, 0]
    train_mask = result_df['Split'] == 'Train'
    test_mask = result_df['Split'] == 'Test'

    ax1.plot(result_df.index[train_mask], result_df.loc[train_mask, 'USD_KRW'],
             label='Actual (Train)', color='blue', alpha=0.7)
    ax1.plot(result_df.index[test_mask], result_df.loc[test_mask, 'USD_KRW'],
             label='Actual (Test)', color='green', alpha=0.7)
    ax1.plot(result_df.index, result_df['ARIMA_Pred'],
             label='ARIMA Prediction', color='red', linestyle='--', alpha=0.8)
    ax1.axvline(x=pd.Timestamp(TEST_START), color='gray', linestyle=':', label='Train/Test Split')
    ax1.set_title('Actual vs ARIMA Prediction')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('USD/KRW')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)

    # 2. 잔차 시계열
    ax2 = axes[0, 1]
    ax2.plot(result_df.index[train_mask], result_df.loc[train_mask, 'Residuals'],
             label='Train Residuals', color='blue', alpha=0.6)
    ax2.plot(result_df.index[test_mask], result_df.loc[test_mask, 'Residuals'],
             label='Test Residuals', color='green', alpha=0.6)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax2.axvline(x=pd.Timestamp(TEST_START), color='gray', linestyle=':', label='Train/Test Split')
    ax2.set_title('Residuals Over Time')
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Residual (Actual - Predicted)')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.3)

    # 3. 잔차 분포 히스토그램
    ax3 = axes[1, 0]
    ax3.hist(result_df.loc[train_mask, 'Residuals'], bins=50, alpha=0.6,
             label='Train', color='blue', density=True)
    ax3.hist(result_df.loc[test_mask, 'Residuals'], bins=50, alpha=0.6,
             label='Test', color='green', density=True)
    ax3.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax3.set_title('Residuals Distribution')
    ax3.set_xlabel('Residual')
    ax3.set_ylabel('Density')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # 4. 잔차 ACF (자기상관)
    ax4 = axes[1, 1]
    from statsmodels.graphics.tsaplots import plot_acf
    plot_acf(result_df['Residuals'].dropna(), ax=ax4, lags=40, alpha=0.05)
    ax4.set_title('Residuals ACF (Autocorrelation)')
    ax4.set_xlabel('Lag')
    ax4.set_ylabel('Autocorrelation')

    plt.tight_layout()

    # 저장
    output_path = f"{RESULTS_DIR}/arima_analysis.png"
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  - 시각화 저장: {output_path}")


def main():
    """메인 실행 함수"""
    # 1. 데이터 로드
    df = load_data()

    # 2. Train/Test 분리
    train_df, test_df = train_test_split(df)

    # 3. ADF 검정
    adf_result = adf_test(train_df['USD_KRW'])

    # 4. Auto-ARIMA 모델링
    model = fit_auto_arima(train_df['USD_KRW'])

    # 5. 예측 및 잔차 계산
    result_df = generate_predictions_and_residuals(model, train_df, test_df, df)

    # 6. 시각화
    create_visualizations(result_df, model)

    # 7. 결과 저장
    print(f"\n  - 결과 저장: {OUTPUT_PATH}")
    result_df.to_csv(OUTPUT_PATH)

    # 완료 메시지
    print("\n" + "=" * 60)
    print("ARIMA 모델링 완료!")
    print("=" * 60)
    print(f"\n[저장된 파일]")
    print(f"  - 잔차 데이터: {OUTPUT_PATH}")
    print(f"  - 시각화: {RESULTS_DIR}/arima_analysis.png")
    print(f"\n[다음 단계]")
    print(f"  - 잔차(Residuals)를 PatchTST 모델의 입력으로 사용")
    print(f"  - 최종 예측 = ARIMA 예측 + PatchTST(잔차) 예측")

    # 데이터 미리보기
    print(f"\n[데이터 미리보기]")
    print(result_df.head(10))


if __name__ == "__main__":
    main()

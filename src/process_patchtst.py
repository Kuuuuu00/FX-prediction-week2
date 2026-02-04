"""
PatchTST 기반 잔차 예측 모듈 (Hybrid Model with Exogenous Variables)

ARIMA 모델의 잔차(Residuals)를 PatchTST로 학습하여
선형 성분(ARIMA) + 비선형 성분(PatchTST)의 하이브리드 예측 수행

개선점:
    - 외생변수(Exogenous Variables) 추가로 잔차 예측력 향상
    - hist_exog_list: DXY, Interest_Diff, Volatility, Foreigner_Net 등

모델 구조:
    Input: 과거 잔차 + 외생변수(달러인덱스, 금리차, 변동성 등)
    Output: 미래 잔차 예측
    Final_Pred = ARIMA_Pred + PatchTST_Pred

평가 지표:
    - RMSE (Root Mean Squared Error)
    - MAE (Mean Absolute Error)
    - DA (Directional Accuracy) - 방향 예측 정확도
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.metrics import mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
ARIMA_RESIDUALS_PATH = "data/arima_residuals.csv"
RAW_DATA_PATH = "data/raw_data.csv"
OUTPUT_PRED_PATH = "data/final_predictions.csv"
OUTPUT_PLOT_PATH = "results/hybrid_final_result.png"

# Train/Test 분할 기준
TEST_START = "2018-01-01"

# PatchTST 하이퍼파라미터
HORIZON = 1           # 예측 기간 (1일 ahead)
INPUT_SIZE = 60       # 입력 시퀀스 길이 (60일)
MAX_STEPS = 500       # 학습 스텝 수

# 사용할 외생변수 목록
HIST_EXOG_LIST = ['DXY', 'Interest_Diff', 'Volatility', 'WTI', 'Gold']


def load_and_merge_data() -> pd.DataFrame:
    """
    ARIMA 잔차 데이터와 원본 데이터를 병합

    외생변수 처리:
        - DXY: 달러 인덱스
        - Interest_Diff: 한미 금리차 (US_Bond_10Y - KR_Bond_10Y)
        - Volatility: 20일 변동성
        - WTI: 유가
        - Gold: 금 가격
        - Foreigner_Net: 외국인 순매수 (있는 경우)

    Returns:
        병합된 DataFrame (잔차 + 외생변수)
    """
    print("=" * 60)
    print("PatchTST 잔차 예측 (외생변수 포함)")
    print("=" * 60)

    print("\n[1/6] 데이터 로드 및 병합")

    # ARIMA 잔차 데이터
    arima_df = pd.read_csv(ARIMA_RESIDUALS_PATH, index_col='Date', parse_dates=True)
    print(f"  - ARIMA 잔차 데이터: {len(arima_df):,}행")

    # 원본 데이터 (외생변수 포함)
    raw_df = pd.read_csv(RAW_DATA_PATH, index_col='Date', parse_dates=True)
    print(f"  - 원본 데이터: {len(raw_df):,}행")

    # 외생변수 병합
    merged_df = arima_df.copy()

    # 필요한 외생변수 추가
    exog_cols = ['DXY', 'US_Bond_10Y', 'KR_Bond_10Y', 'Volatility', 'WTI', 'Gold']

    # Foreigner_Net이 있으면 추가
    if 'Foreigner_Net' in raw_df.columns:
        exog_cols.append('Foreigner_Net')

    for col in exog_cols:
        if col in raw_df.columns:
            merged_df[col] = raw_df[col]

    # 파생변수: 한미 금리차 (Interest Rate Differential)
    if 'US_Bond_10Y' in merged_df.columns and 'KR_Bond_10Y' in merged_df.columns:
        merged_df['Interest_Diff'] = merged_df['US_Bond_10Y'] - merged_df['KR_Bond_10Y']
        print("  - 파생변수 생성: Interest_Diff (한미 금리차)")

    # 결측치 처리
    merged_df = merged_df.ffill().bfill()

    # Train/Test 분할 정보
    train_count = (merged_df['Split'] == 'Train').sum()
    test_count = (merged_df['Split'] == 'Test').sum()
    print(f"  - Train: {train_count:,}일, Test: {test_count:,}일")

    # 사용 가능한 외생변수 확인
    available_exog = [col for col in HIST_EXOG_LIST if col in merged_df.columns]
    print(f"  - 외생변수: {available_exog}")

    return merged_df, available_exog


def prepare_neuralforecast_data(
    merged_df: pd.DataFrame,
    exog_list: list
) -> pd.DataFrame:
    """
    NeuralForecast 형식으로 데이터 변환 (외생변수 포함)

    NeuralForecast 요구 형식:
        - unique_id: 시계열 식별자
        - ds: 날짜 (datetime)
        - y: 타겟 변수 (잔차)
        - 외생변수들: hist_exog_list에 포함된 변수들

    Args:
        merged_df: 병합된 데이터
        exog_list: 사용할 외생변수 목록

    Returns:
        NeuralForecast 형식의 DataFrame
    """
    print("\n[2/6] NeuralForecast 형식 변환")

    # 기본 컬럼
    nf_df = pd.DataFrame({
        'unique_id': 'USD_KRW_residual',
        'ds': merged_df.index,
        'y': merged_df['Residuals'].values
    })

    # 외생변수 추가
    for col in exog_list:
        nf_df[col] = merged_df[col].values

    print(f"  - 변환 완료: {len(nf_df):,}행")
    print(f"  - 잔차 범위: [{nf_df['y'].min():.2f}, {nf_df['y'].max():.2f}]")
    print(f"  - 외생변수 {len(exog_list)}개 포함")

    return nf_df


def train_patchtst_with_exog(
    nf_df: pd.DataFrame,
    exog_list: list,
    n_windows: int
) -> pd.DataFrame:
    """
    외생변수를 포함한 PatchTST 모델 학습 및 Cross-Validation

    hist_exog_list를 사용하여 과거 외생변수 정보를 모델에 전달

    Args:
        nf_df: NeuralForecast 형식 데이터 (외생변수 포함)
        exog_list: 외생변수 목록
        n_windows: CV 윈도우 수 (Test 기간 일수)

    Returns:
        Cross-validation 예측 결과 DataFrame
    """
    print("\n[3/6] PatchTST 모델 학습 (외생변수 포함)")
    print(f"  - Horizon: {HORIZON}")
    print(f"  - Input Size: {INPUT_SIZE}")
    print(f"  - Max Steps: {MAX_STEPS}")
    print(f"  - CV Windows: {n_windows}")
    print(f"  - 외생변수: {exog_list}")

    # NeuralForecast 임포트
    from neuralforecast import NeuralForecast
    from neuralforecast.models import PatchTST

    # PatchTST 모델 정의 (외생변수 포함)
    model = PatchTST(
        h=HORIZON,
        input_size=INPUT_SIZE,
        max_steps=MAX_STEPS,
        scaler_type='standard',
        early_stop_patience_steps=-1,  # EarlyStopping 비활성화
        hist_exog_list=exog_list,      # 과거 외생변수 목록
        random_seed=42
    )

    # NeuralForecast 객체 생성
    nf = NeuralForecast(
        models=[model],
        freq='B'  # Business day frequency
    )

    # Cross-validation 수행
    print(f"\n  Cross-Validation 진행 중 (총 {n_windows}개 윈도우)...")
    print("  외생변수를 활용한 잔차 예측을 수행합니다...")

    cv_results = nf.cross_validation(
        df=nf_df,
        n_windows=n_windows,
        step_size=1
    )

    print(f"  - CV 완료: {len(cv_results):,}개 예측")

    return cv_results


def create_hybrid_predictions(
    merged_df: pd.DataFrame,
    cv_results: pd.DataFrame
) -> pd.DataFrame:
    """
    하이브리드 예측값 생성

    Final_Pred = ARIMA_Pred + PatchTST_Pred

    Args:
        merged_df: 병합된 원본 데이터
        cv_results: PatchTST CV 예측 결과

    Returns:
        모든 예측값이 포함된 DataFrame
    """
    print("\n[4/6] 하이브리드 예측값 생성")

    # 결과 DataFrame 생성
    result_df = merged_df[['USD_KRW', 'Split', 'ARIMA_Pred', 'Residuals']].copy()

    # PatchTST 예측값 매핑
    result_df['PatchTST_Pred'] = np.nan

    # cv_results에서 예측값 추출
    cv_results = cv_results.copy()
    cv_results['ds'] = pd.to_datetime(cv_results['ds'])
    cv_results = cv_results.set_index('ds')

    # Test 기간에 대해 PatchTST 예측값 할당
    test_idx = result_df[result_df['Split'] == 'Test'].index

    for idx in test_idx:
        if idx in cv_results.index:
            result_df.loc[idx, 'PatchTST_Pred'] = cv_results.loc[idx, 'PatchTST']

    # Hybrid 예측값 계산
    # Final = ARIMA (선형) + PatchTST (비선형 잔차 예측)
    result_df['Hybrid_Pred'] = result_df['ARIMA_Pred'] + result_df['PatchTST_Pred'].fillna(0)

    # Random Walk 예측 (전일 종가)
    result_df['RW_Pred'] = result_df['USD_KRW'].shift(1)

    # NaN 제거 (Test 기간만)
    valid_test = result_df[result_df['Split'] == 'Test'].dropna(subset=['PatchTST_Pred'])

    print(f"  - 유효 Test 예측: {len(valid_test):,}일")
    print(f"  - PatchTST 잔차 예측 범위: [{valid_test['PatchTST_Pred'].min():.2f}, {valid_test['PatchTST_Pred'].max():.2f}]")

    # 실제 잔차와 예측 잔차 상관관계
    corr = valid_test['Residuals'].corr(valid_test['PatchTST_Pred'])
    print(f"  - 실제 잔차 vs 예측 잔차 상관계수: {corr:.4f}")

    return result_df


def evaluate_models(result_df: pd.DataFrame) -> pd.DataFrame:
    """
    모델 성능 평가

    비교 모델:
        1. Random Walk (Naive): 전일 종가
        2. ARIMA Only: ARIMA 단독 예측
        3. Hybrid: ARIMA + PatchTST (외생변수 포함)

    평가 지표:
        - RMSE: Root Mean Squared Error
        - MAE: Mean Absolute Error
        - DA: Directional Accuracy (방향 예측 정확도)

    Args:
        result_df: 모든 예측값이 포함된 DataFrame

    Returns:
        성능 비교 DataFrame
    """
    print("\n[5/6] 모델 성능 평가")

    # Test 데이터 추출 (유효한 예측값만)
    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['PatchTST_Pred', 'RW_Pred'])

    actual = test_df['USD_KRW'].values

    # 각 모델 예측값
    rw_pred = test_df['RW_Pred'].values
    arima_pred = test_df['ARIMA_Pred'].values
    hybrid_pred = test_df['Hybrid_Pred'].values

    # 실제 방향 변화 (상승=1, 하락=0)
    # t일의 방향 = t일 종가 > t-1일 종가
    actual_direction = (actual[1:] > actual[:-1]).astype(int)

    # 각 모델의 방향 예측
    # 예측값이 전일 실제값보다 높으면 상승 예측
    rw_direction = (rw_pred[1:] > actual[:-1]).astype(int)
    arima_direction = (arima_pred[1:] > actual[:-1]).astype(int)
    hybrid_direction = (hybrid_pred[1:] > actual[:-1]).astype(int)

    # 성능 지표 계산
    results = []

    models = {
        'Random Walk': rw_pred,
        'ARIMA Only': arima_pred,
        'Hybrid (ARIMA+PatchTST)': hybrid_pred
    }

    directions = {
        'Random Walk': rw_direction,
        'ARIMA Only': arima_direction,
        'Hybrid (ARIMA+PatchTST)': hybrid_direction
    }

    for name, pred in models.items():
        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        da = (directions[name] == actual_direction).mean() * 100

        results.append({
            'Model': name,
            'RMSE': rmse,
            'MAE': mae,
            'DA (%)': da
        })

    perf_df = pd.DataFrame(results)

    # 결과 출력
    print("\n  [Test 기간 성능 비교]")
    print(f"  {'Model':<30} {'RMSE':>10} {'MAE':>10} {'DA (%)':>10}")
    print("  " + "-" * 62)

    for _, row in perf_df.iterrows():
        print(f"  {row['Model']:<30} {row['RMSE']:>10.4f} {row['MAE']:>10.4f} {row['DA (%)']:>10.2f}")

    # 개선율 계산
    rw_rmse = perf_df[perf_df['Model'] == 'Random Walk']['RMSE'].values[0]
    arima_rmse = perf_df[perf_df['Model'] == 'ARIMA Only']['RMSE'].values[0]
    hybrid_rmse = perf_df[perf_df['Model'] == 'Hybrid (ARIMA+PatchTST)']['RMSE'].values[0]

    arima_da = perf_df[perf_df['Model'] == 'ARIMA Only']['DA (%)'].values[0]
    hybrid_da = perf_df[perf_df['Model'] == 'Hybrid (ARIMA+PatchTST)']['DA (%)'].values[0]

    print("\n  [RMSE 개선율]")
    print(f"  - ARIMA vs Random Walk: {(1 - arima_rmse/rw_rmse)*100:+.2f}%")
    print(f"  - Hybrid vs Random Walk: {(1 - hybrid_rmse/rw_rmse)*100:+.2f}%")
    print(f"  - Hybrid vs ARIMA: {(1 - hybrid_rmse/arima_rmse)*100:+.2f}%")

    print("\n  [DA (방향 정확도) 비교]")
    print(f"  - ARIMA DA: {arima_da:.2f}%")
    print(f"  - Hybrid DA: {hybrid_da:.2f}%")
    print(f"  - DA 변화: {hybrid_da - arima_da:+.2f}%p")

    return perf_df


def create_visualizations(result_df: pd.DataFrame, perf_df: pd.DataFrame):
    """
    최종 결과 시각화

    4개의 서브플롯:
        1. 실제 환율 vs 모델별 예측 (Test 기간)
        2. 잔차 및 PatchTST 예측
        3. 예측 오차 비교
        4. 모델 성능 비교 (바 차트)

    Args:
        result_df: 예측 결과 DataFrame
        perf_df: 성능 비교 DataFrame
    """
    print("\n[6/6] 시각화 생성")

    # Test 데이터
    test_df = result_df[result_df['Split'] == 'Test'].dropna(subset=['PatchTST_Pred'])

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # --------------------------------------------------------
    # 1. 실제 환율 vs 예측 (Test 기간)
    # --------------------------------------------------------
    ax1 = axes[0, 0]
    ax1.plot(test_df.index, test_df['USD_KRW'],
             label='Actual', color='black', linewidth=1.5)
    ax1.plot(test_df.index, test_df['ARIMA_Pred'],
             label='ARIMA', color='blue', alpha=0.7, linewidth=1)
    ax1.plot(test_df.index, test_df['Hybrid_Pred'],
             label='Hybrid (w/ Exog)', color='red', alpha=0.7, linewidth=1)
    ax1.set_title('USD/KRW: Actual vs Predictions (Test Period)\nWith Exogenous Variables', fontsize=12)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Exchange Rate (KRW)')
    ax1.legend(loc='best')
    ax1.grid(True, alpha=0.3)

    # --------------------------------------------------------
    # 2. 잔차 및 PatchTST 예측
    # --------------------------------------------------------
    ax2 = axes[0, 1]
    ax2.plot(test_df.index, test_df['Residuals'],
             label='Actual Residuals', color='gray', alpha=0.7, linewidth=1)
    ax2.plot(test_df.index, test_df['PatchTST_Pred'],
             label='PatchTST Prediction', color='green', linewidth=1)
    ax2.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax2.set_title('ARIMA Residuals vs PatchTST Predictions\n(Using Exogenous Variables)', fontsize=12)
    ax2.set_xlabel('Date')
    ax2.set_ylabel('Residual Value')
    ax2.legend(loc='best')
    ax2.grid(True, alpha=0.3)

    # --------------------------------------------------------
    # 3. 예측 오차 분포
    # --------------------------------------------------------
    ax3 = axes[1, 0]

    rw_error = test_df['USD_KRW'] - test_df['RW_Pred']
    arima_error = test_df['USD_KRW'] - test_df['ARIMA_Pred']
    hybrid_error = test_df['USD_KRW'] - test_df['Hybrid_Pred']

    ax3.boxplot([rw_error, arima_error, hybrid_error],
                labels=['Random Walk', 'ARIMA', 'Hybrid'])
    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    ax3.set_title('Prediction Error Distribution (Test Period)', fontsize=12)
    ax3.set_ylabel('Error (Actual - Predicted)')
    ax3.grid(True, alpha=0.3)

    # --------------------------------------------------------
    # 4. 모델 성능 비교 (바 차트)
    # --------------------------------------------------------
    ax4 = axes[1, 1]

    x = np.arange(len(perf_df))
    width = 0.25

    bars1 = ax4.bar(x - width, perf_df['RMSE'], width, label='RMSE', color='steelblue')
    bars2 = ax4.bar(x, perf_df['MAE'], width, label='MAE', color='coral')
    bars3 = ax4.bar(x + width, perf_df['DA (%)'] / 10, width, label='DA (%)/10', color='seagreen')

    ax4.set_title('Model Performance Comparison', fontsize=12)
    ax4.set_xticks(x)
    ax4.set_xticklabels(['Random Walk', 'ARIMA', 'Hybrid\n(w/ Exog)'], rotation=0)
    ax4.legend(loc='best')
    ax4.grid(True, alpha=0.3, axis='y')

    # 값 표시
    for bar in bars1:
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=8)
    for bar in bars3:
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{bar.get_height()*10:.1f}%', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    plt.savefig(OUTPUT_PLOT_PATH, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  - 시각화 저장: {OUTPUT_PLOT_PATH}")


def main():
    """메인 실행 함수"""
    # 1. 데이터 로드 및 병합 (외생변수 포함)
    merged_df, exog_list = load_and_merge_data()

    # 2. NeuralForecast 형식 변환 (외생변수 포함)
    nf_df = prepare_neuralforecast_data(merged_df, exog_list)

    # 3. Test 기간 윈도우 수 계산
    n_windows = (merged_df['Split'] == 'Test').sum()

    # 4. PatchTST 학습 및 CV (외생변수 활용)
    cv_results = train_patchtst_with_exog(nf_df, exog_list, n_windows)

    # 5. 하이브리드 예측값 생성
    result_df = create_hybrid_predictions(merged_df, cv_results)

    # 6. 모델 성능 평가
    perf_df = evaluate_models(result_df)

    # 7. 시각화
    create_visualizations(result_df, perf_df)

    # 8. 결과 저장
    print(f"\n  - 예측 결과 저장: {OUTPUT_PRED_PATH}")
    result_df.to_csv(OUTPUT_PRED_PATH)

    # 최종 요약
    print("\n" + "=" * 60)
    print("PatchTST 하이브리드 모델 분석 완료! (외생변수 포함)")
    print("=" * 60)
    print(f"\n[사용된 외생변수]")
    for var in exog_list:
        print(f"  - {var}")

    print(f"\n[저장된 파일]")
    print(f"  - 예측 결과: {OUTPUT_PRED_PATH}")
    print(f"  - 시각화: {OUTPUT_PLOT_PATH}")

    print(f"\n[최종 성능 요약 (Test 기간)]")
    print(perf_df.to_string(index=False))

    # 결론
    hybrid_rmse = perf_df[perf_df['Model'] == 'Hybrid (ARIMA+PatchTST)']['RMSE'].values[0]
    arima_rmse = perf_df[perf_df['Model'] == 'ARIMA Only']['RMSE'].values[0]
    rw_rmse = perf_df[perf_df['Model'] == 'Random Walk']['RMSE'].values[0]

    hybrid_da = perf_df[perf_df['Model'] == 'Hybrid (ARIMA+PatchTST)']['DA (%)'].values[0]
    arima_da = perf_df[perf_df['Model'] == 'ARIMA Only']['DA (%)'].values[0]

    print(f"\n[결론]")
    if hybrid_rmse < arima_rmse:
        print("  ✓ Hybrid 모델이 ARIMA 단독보다 RMSE 개선!")
        print(f"    개선율: {(1 - hybrid_rmse/arima_rmse)*100:.2f}%")
    else:
        print("  △ Hybrid 모델의 RMSE가 ARIMA보다 높음")
        print("    외생변수 추가에도 잔차 예측이 어려움")

    if hybrid_da >= arima_da:
        print(f"  ✓ DA(방향 정확도) 유지/개선: {arima_da:.1f}% -> {hybrid_da:.1f}%")
    else:
        print(f"  △ DA(방향 정확도) 하락: {arima_da:.1f}% -> {hybrid_da:.1f}%")

    if hybrid_rmse < rw_rmse:
        print("  ✓ Hybrid 모델이 Random Walk를 능가!")
    else:
        print("  △ Random Walk가 여전히 가장 낮은 RMSE")
        print("    (환율의 Random Walk 특성)")


if __name__ == "__main__":
    main()

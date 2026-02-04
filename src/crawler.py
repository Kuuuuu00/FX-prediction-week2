"""
환율 예측용 데이터 수집 모듈

수집 기간: 2015-01-01 ~ 2025-12-31
데이터 소스:
    - yfinance: USD/KRW 환율, 달러 인덱스(DXY), 미국 10년물 국채, 원유, 금
    - FinanceDataReader: KOSPI, KRX100, 한국 국채 10년물
    - pykrx: KOSPI 외국인 순매수 금액

Time-Lag 전략:
    - 한국 시장 개장(09:00) 시점에 '알 수 있는' 정보만 사용
    - 미국/글로벌 데이터는 shift(1) 적용하여 전일 데이터 매핑
"""

import pandas as pd
import yfinance as yf
import FinanceDataReader as fdr
from pykrx import stock as pykrx
import time
import warnings

warnings.filterwarnings('ignore')

# ============================================================
# 설정
# ============================================================
START_DATE = "2015-01-01"
END_DATE = "2025-12-31"
OUTPUT_PATH = "data/raw_data.csv"


def fetch_yfinance_data(ticker: str, name: str) -> pd.DataFrame:
    """
    yfinance에서 종가 데이터 수집

    Args:
        ticker: Yahoo Finance 티커 심볼
        name: 컬럼명으로 사용할 이름

    Returns:
        Date 인덱스와 종가 컬럼을 가진 DataFrame
    """
    print(f"  - {name} ({ticker}) 수집 중...")
    df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False)

    # 종가만 추출하고 컬럼명 변경
    if isinstance(df.columns, pd.MultiIndex):
        # MultiIndex인 경우 Close 컬럼 추출
        close_data = df['Close']
        if isinstance(close_data, pd.DataFrame):
            # 단일 티커이므로 첫 번째 컬럼 사용
            result = close_data.iloc[:, 0].to_frame()
        else:
            result = close_data.to_frame()
        result.columns = [name]
    else:
        result = df[['Close']].rename(columns={'Close': name})

    result.index = pd.to_datetime(result.index).tz_localize(None)
    result.index.name = 'Date'
    return result


def fetch_fdr_data(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    FinanceDataReader에서 한국 시장 데이터 수집

    Args:
        date_index: 기준 날짜 인덱스 (월간 데이터 reindex용)

    수집 항목:
        - KOSPI 종가
        - KOSPI200 종가 (KRX100 대체)
        - 한국 국채 10년물 수익률 (FRED 월간 -> 일간 변환)

    Returns:
        Date 인덱스를 가진 DataFrame
    """
    print("\n[2/4] FinanceDataReader 데이터 수집")

    # KOSPI 지수
    print("  - KOSPI 수집 중...")
    kospi = fdr.DataReader('KS11', START_DATE, END_DATE)[['Close']]
    kospi.columns = ['KOSPI']
    kospi.index = pd.to_datetime(kospi.index)

    # KOSPI200 지수 (KRX100 대신 사용 - 더 안정적인 심볼)
    print("  - KOSPI200 수집 중...")
    kospi200 = fdr.DataReader('KS200', START_DATE, END_DATE)[['Close']]
    kospi200.columns = ['KOSPI200']
    kospi200.index = pd.to_datetime(kospi200.index)

    # 한국 국채 10년물 (FRED 월간 데이터 -> 일간 변환)
    print("  - 한국 국채 10년물 수집 중...")
    try:
        kr_bond = fdr.DataReader('KR10Y', START_DATE, END_DATE)[['Close']]
        kr_bond.columns = ['KR_Bond_10Y']
        kr_bond.index = pd.to_datetime(kr_bond.index)
    except Exception:
        # 대체 심볼 시도 (FRED 월간 데이터)
        print("    [대체] FRED IRLTLT01KRM156N (월간 -> 일간 변환)")
        kr_bond = fdr.DataReader('FRED:IRLTLT01KRM156N', START_DATE, END_DATE)
        kr_bond = kr_bond.iloc[:, [0]]
        kr_bond.columns = ['KR_Bond_10Y']
        kr_bond.index = pd.to_datetime(kr_bond.index)
        # 월간 데이터를 일간 인덱스에 맞춰 reindex 후 ffill
        kr_bond = kr_bond.reindex(date_index).ffill()

    # 병합
    df = kospi.join(kospi200, how='outer').join(kr_bond, how='outer')
    df.index.name = 'Date'

    return df


def fetch_foreigner_net_purchase(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    pykrx에서 KOSPI 시장 외국인 순매수 금액 수집 (1년 단위 분할 수집)

    pykrx는 네이버 금융을 크롤링하므로 10년치 한번 요청 시 차단될 수 있음.
    안정성을 위해 1년 단위로 분할 수집하고, 실패 시 재시도 로직 적용.

    Args:
        date_index: 기준 날짜 인덱스 (reindex용)

    Returns:
        Date 인덱스와 Foreigner_Net 컬럼을 가진 DataFrame
    """
    print("\n[3/4] pykrx 외국인 순매수 데이터 수집")
    print("  - 안정성을 위해 1년 단위로 분할 수집합니다...")

    # 결과를 담을 리스트
    df_list = []

    # 연도별로 루프 (2015 ~ 2025)
    years = range(2015, 2026)

    for year in years:
        start_date = f"{year}0101"
        end_date = f"{year}1231"

        # 재시도 로직 (최대 3번)
        for attempt in range(3):
            try:
                print(f"    {year}년 수집 중 (시도 {attempt+1}/3)...", end='')

                temp_df = pykrx.get_market_net_purchases_of_equities(
                    fromdate=start_date,
                    todate=end_date,
                    market="KOSPI",
                    investor="외국인"
                )

                # 데이터가 잘 왔는지 확인
                if not temp_df.empty:
                    # 순매수 컬럼 추출
                    if '순매수' in temp_df.columns:
                        target_col = temp_df[['순매수']]
                    else:
                        # 첫 번째 컬럼 사용
                        target_col = temp_df.iloc[:, [0]]

                    target_col.columns = ['Foreigner_Net']
                    df_list.append(target_col)
                    print(f" 성공 ({len(target_col)}일)")
                    time.sleep(1)  # 차단 방지용 1초 휴식
                    break  # 성공하면 다음 연도로
                else:
                    print(" 빈 데이터")
                    break

            except Exception as e:
                print(f" 오류: {str(e)[:30]}")
                time.sleep(2)  # 에러 시 2초 쉬고 재시도
        else:
            print(f"    [실패] {year}년도 데이터 수집 최종 실패")

    # 데이터 합치기
    if df_list:
        final_df = pd.concat(df_list)
        final_df.index = pd.to_datetime(final_df.index)
        final_df.index.name = 'Date'

        # 메인 데이터 인덱스와 맞추기 (reindex)
        final_df = final_df.reindex(date_index)
        print(f"  [완료] 총 {final_df.notna().sum().values[0]:,}일 데이터 수집")
        return final_df
    else:
        print("  [최종 실패] 외국인 순매수 데이터를 가져오지 못했습니다.")
        print("  [참고] Foreigner_Net 컬럼 없이 진행합니다.")
        # 실패 시 빈 DataFrame 반환 (모델링 때 feature 제외)
        return pd.DataFrame(index=date_index)


def collect_all_data() -> pd.DataFrame:
    """
    모든 데이터를 수집하고 병합하는 메인 함수

    처리 과정:
        1. yfinance에서 글로벌 데이터 수집
        2. FinanceDataReader에서 한국 시장 데이터 수집
        3. pykrx에서 외국인 순매수 데이터 수집
        4. 날짜 기준 병합
        5. 글로벌 데이터 shift(1) 적용 (Time-Lag)
        6. 결측치 ffill 처리
        7. 20일 변동성 계산

    Returns:
        전처리 완료된 최종 DataFrame
    """
    print("=" * 60)
    print("환율 예측 데이터 수집 시작")
    print(f"기간: {START_DATE} ~ {END_DATE}")
    print("=" * 60)

    # --------------------------------------------------------
    # 1. yfinance 데이터 수집 (Target + Global)
    # --------------------------------------------------------
    print("\n[1/4] yfinance 데이터 수집")

    # Target: USD/KRW 환율
    usd_krw = fetch_yfinance_data('KRW=X', 'USD_KRW')

    # Global 데이터 (t-1 시차 적용 대상)
    dxy = fetch_yfinance_data('DX-Y.NYB', 'DXY')           # 달러 인덱스
    us_bond = fetch_yfinance_data('^TNX', 'US_Bond_10Y')  # 미국 10년물 국채
    wti = fetch_yfinance_data('CL=F', 'WTI')               # WTI 원유
    gold = fetch_yfinance_data('GC=F', 'Gold')             # 금 선물

    # Global 데이터 병합
    global_df = dxy.join(us_bond, how='outer') \
                   .join(wti, how='outer') \
                   .join(gold, how='outer')

    # 기준 날짜 인덱스 생성 (USD/KRW 기준)
    date_index = usd_krw.index

    # --------------------------------------------------------
    # 2. FinanceDataReader 데이터 수집 (Local)
    # --------------------------------------------------------
    local_df = fetch_fdr_data(date_index)

    # --------------------------------------------------------
    # 3. pykrx 외국인 순매수 데이터 수집 (Local)
    # --------------------------------------------------------
    foreigner_df = fetch_foreigner_net_purchase(date_index)

    # --------------------------------------------------------
    # 4. 전체 데이터 병합
    # --------------------------------------------------------
    print("\n[4/4] 데이터 병합 및 전처리")
    print("  - 날짜 기준 병합 중...")

    # Target (USD/KRW)을 기준으로 시작
    df = usd_krw.copy()

    # Global 데이터 병합 후 shift(1) 적용 (Time-Lag 전략)
    # 한국 시장 개장 시점에 알 수 있는 전일 미국 데이터 사용
    print("  - Time-Lag 적용 (Global 데이터 shift(1))...")
    global_shifted = global_df.shift(1)
    df = df.join(global_shifted, how='left')

    # Local 데이터 병합 (당일 데이터)
    df = df.join(local_df, how='left')
    df = df.join(foreigner_df, how='left')

    # --------------------------------------------------------
    # 5. 결측치 처리 (ffill + bfill)
    # --------------------------------------------------------
    print("  - 결측치 처리 (ffill)...")
    df = df.ffill()
    # 첫 행의 NaN은 bfill로 처리 (shift로 인한 첫 행 NaN)
    df = df.bfill()

    # --------------------------------------------------------
    # 6. 파생변수: 20일 이동 표준편차 (Volatility)
    # --------------------------------------------------------
    print("  - 20일 변동성(Volatility) 계산 중...")
    df['Volatility'] = df['USD_KRW'].rolling(window=20).std()

    # Volatility 계산으로 생긴 첫 19행 NaN만 제거
    df = df.dropna(subset=['Volatility'])

    return df


def main():
    """메인 실행 함수"""
    # 데이터 수집 및 전처리
    df = collect_all_data()

    # 결과 저장
    print(f"\n  - 저장 중: {OUTPUT_PATH}")
    df.to_csv(OUTPUT_PATH)

    # 결과 요약 출력
    print("\n" + "=" * 60)
    print("데이터 수집 완료!")
    print("=" * 60)
    print(f"\n[저장 위치] {OUTPUT_PATH}")
    print(f"[데이터 기간] {df.index.min().date()} ~ {df.index.max().date()}")
    print(f"[데이터 크기] {df.shape[0]:,}행 × {df.shape[1]}열")
    print(f"\n[컬럼 목록]")
    for col in df.columns:
        print(f"  - {col}")
    print(f"\n[데이터 미리보기 (첫 5행)]")
    print(df.head())
    print(f"\n[기초 통계량]")
    print(df.describe().round(2))


if __name__ == "__main__":
    main()

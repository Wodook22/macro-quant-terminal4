# Macro Quant Terminal v16

공개 배포용 매크로 퀀트 터미널입니다.

## v16 핵심 개선

- 섹터 최대 비중 제한을 MPT 최적화에 실제 반영
- 지표별 발표 주기에 맞는 데이터 기준일 경고
- 섹터 PER 페널티와 지정학 뉴스 섹터 보정을 섹터 점수에 반영
- 추천 포트폴리오 신뢰도 점수 추가
- 포트폴리오 예상 변동성, SPY 베타, MDD, 집중도, 리스크 기여도, 상관관계 표시
- LLM 분석에 신뢰도/리스크 진단 정보 포함
- requirements 버전 범위 고정

## 로컬 실행

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud Secrets

```toml
GEMINI_API_KEY = ""
ANTHROPIC_API_KEY = ""
FRED_API_KEY = ""
KRX_ID = ""
KRX_PW = ""
```

`.env`와 `.streamlit/secrets.toml`은 GitHub에 올리지 마세요.

## 주의

이 앱은 연구·학습·분석용 도구이며 투자 조언이 아닙니다.

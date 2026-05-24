# ⚽ FIFA 월드컵 RAG 챗봇

> **Web Programming Week 3 Assignment**
> DeepSeek-R1 · LangChain · ChromaDB · Streamlit 기반의 멀티턴 RAG 챗봇

Wikipedia의 FIFA 월드컵 문서를 임베딩해 ChromaDB에 저장하고, 사용자의 질문을 의미 기반으로 검색한 뒤 DeepSeek-R1 모델이 한국어로 답변하는 챗봇입니다. 멀티턴 대화 컨텍스트를 유지하며, 답변 근거가 된 출처 문서를 함께 보여줍니다.

---

## 🧱 기술 스택

| 영역 | 사용 기술 |
|---|---|
| **LLM** | DeepSeek-R1 7B (Ollama 로컬 서빙) |
| **체인 / 멀티턴** | LangChain · LCEL · `RunnableWithMessageHistory` |
| **임베딩** | `BAAI/bge-m3` (HuggingFace, CPU) |
| **벡터 DB** | ChromaDB (영구 저장, MMR 검색) |
| **문서 소스** | Wikipedia (영문/한글, FIFA 월드컵 관련 11개 페이지) |
| **UI** | Streamlit + 커스텀 CSS 테마 |
| **언어 / 환경** | Python 3.12.x · Windows 10/11 (pyenv-win) |

---

## ✨ 주요 기능

- **멀티턴 대화**: 이전 대화 맥락 유지 (예: "그 대회 득점왕은?" → 직전 질문의 월드컵을 자동 인지)
- **RAG 기반 답변**: Wikipedia 위키 문서에서 의미 기반(MMR) 검색 후, 검색 결과만 근거로 답변
- **출처 표시**: 답변 아래 expander에 참고한 문서 카드(제목 + 미리보기) 표시
- **답변 정화 파이프라인** (`app/llm.py`):
  - 한자 → 한글 자동 변환 (예: `卡塔尔` → `카타르`)
  - LaTeX/마크다운 노이즈 제거 (`$\textit{...}$`, `\boxed{}` 등)
  - 영어 단어/문구를 한국어로 치환 (`cannot predict` → `예측할 수 없습니다` 등)
  - 깨진 한국어 단어 복원 (`카르 월드컵` → `카타르 월드컵`)
  - 같은 문장 반복 제거 + 최대 3문장으로 요약
- **R1 추론(`<think>`) 분리**: 토글로 추론 과정 표시/숨김
- **세션 관리**: 사이드바에서 대화 초기화 / 새 세션 시작

---

## 📁 프로젝트 구조

```text
worldcup-rag/
├── streamlit_app.py          # Streamlit UI 진입점
├── requirements.txt          # Python 의존성
├── .gitignore
├── .env.example              # 환경 변수 템플릿 (선택)
├── .streamlit/
│   └── config.toml           # Streamlit 테마 (라이트 강제)
├── app/
│   ├── llm.py                # Ollama 래퍼 + 답변 정화 파이프라인
│   ├── chat.py               # 일반 멀티턴 체인 (RAG 미사용 버전)
│   └── rag.py                # RAG 체인 + 멀티턴 + 출처 반환
├── scripts/
│   └── ingest.py             # Wikipedia → 청킹 → 임베딩 → Chroma 적재
├── assets/
│   └── icons/                # UI 아이콘 PNG (flaticon)
└── data/
    └── chroma/               # ChromaDB 영구 저장 (gitignore)
```

---

## 🚀 빠른 시작 (Windows / PowerShell)

### 1. 사전 요구사항

- **Python 3.12.x** (3.12.9 권장)
- **Ollama** 설치 — <https://ollama.com/download/windows>
- Git (선택)

### 2. 저장소 클론 & 가상환경

```powershell
git clone <repo-url>
cd worldcup-rag

# 가상환경 생성 (Python 3.12 기준)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 의존성 설치
pip install -r requirements.txt
```

### 3. Ollama로 DeepSeek-R1 모델 받기

```powershell
ollama pull deepseek-r1:7b

# 백그라운드 서버가 자동으로 떠 있어야 합니다
# 확인:
ollama list
```

> Ollama는 보통 Windows 시작 시 자동 실행됩니다. 트레이 아이콘으로 확인하세요.

### 4. Wikipedia → ChromaDB 적재 (최초 1회)

```powershell
python -m scripts.ingest
```

- 첫 실행 시 임베딩 모델(`bge-m3`, 약 2GB)을 자동 다운로드합니다 (수 분 소요).
- 완료 후 `./data/chroma/`에 약 1,500~3,000개 벡터가 저장됩니다.
- 재인덱싱이 필요하면: `python -m scripts.ingest --reset`

### 5. Streamlit 챗봇 실행

```powershell
streamlit run streamlit_app.py
```

브라우저가 자동으로 `http://localhost:8501`을 엽니다.

---

## 💬 CLI로 빠른 테스트

UI 없이 터미널에서 바로 챗봇을 호출할 수도 있습니다.

```powershell
# RAG 체인 (위키 검색 + 멀티턴)
python -m app.rag

# 일반 멀티턴 체인 (RAG 없이 LLM만)
python -m app.chat
```

명령: `reset`(히스토리 초기화), `exit` / `quit` / `종료`(나가기)

---

## 🧪 예시 질문

```text
- 2022 카타르 월드컵 우승팀은?
- 그 대회 득점왕은 누구야?            (← 멀티턴: 직전 월드컵 자동 인지)
- 2018 러시아 월드컵 결승전 결과는?
- 역대 월드컵 최다 우승 국가는?
- 리오넬 메시는 어떤 활약을 했어?
```

---

## ⚙️ 환경 변수 (선택)

`.env` 파일을 프로젝트 루트에 두면 기본값을 덮어쓸 수 있습니다.

```bash
# .env (예시)
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=deepseek-r1:7b
EMBEDDING_MODEL=BAAI/bge-m3
CHROMA_PATH=./data/chroma
```

---

## 🏗️ 아키텍처

```text
   ┌─────────────────────┐
   │   사용자 (브라우저)  │
   └──────────┬──────────┘
              │ chat_input
   ┌──────────▼──────────┐
   │   Streamlit UI      │  streamlit_app.py
   │  (멀티턴, 출처표시) │
   └──────────┬──────────┘
              │ ask(session_id, question)
   ┌──────────▼──────────────────────────────┐
   │   app/rag.py  —  RAG 체인              │
   │                                         │
   │   1) build_search_query (질문 보강)    │
   │   2) Chroma MMR retriever (k=8)         │
   │   3) format_docs → context              │
   │   4) RunnableWithMessageHistory         │
   │   5) prompt | llm | StrOutputParser     │
   │   6) clean_answer (한자/영어/노이즈)    │
   └──────────┬──────────────────────────────┘
              │
       ┌──────┴──────┐
       │             │
┌──────▼──────┐ ┌────▼─────────┐
│  ChromaDB   │ │  Ollama API  │
│  (bge-m3)   │ │ deepseek-r1  │
└─────────────┘ └──────────────┘
```

---

## 🛠️ 트러블슈팅

| 증상 | 해결 |
|---|---|
| `ConnectionError: Could not connect to Ollama` | Ollama가 실행 중인지 확인 (`ollama list`) |
| 첫 실행이 매우 느림 | `bge-m3` 임베딩 모델 최초 다운로드(약 2GB). 2회차부터 즉시 |
| 답변이 영어/한자 섞임 | `app/llm.py`의 `_BROKEN_WORDS` / `_HANJA_MAP`에 항목 추가 가능 |
| Chroma 디렉토리 손상 | `python -m scripts.ingest --reset` 으로 재구축 |
| Streamlit 입력창 글씨 안 보임 | 브라우저 캐시 비우고 새로고침 (CSS 적용 확인) |

---

## 📚 데이터 출처

본 챗봇은 다음 Wikipedia 페이지를 의미 기반으로 인덱싱합니다.

- FIFA World Cup (en)
- 2010 / 2014 / 2018 / 2022 FIFA World Cup (en)
- List of FIFA World Cup finals / top goalscorers / winning managers (en)
- FIFA 월드컵 (ko)
- 2018 / 2022년 FIFA 월드컵 (ko)

추가/변경은 `scripts/ingest.py`의 `PAGES` 리스트에서 가능합니다.

---

## 🎨 라이센스 / 크레딧

- LLM: [DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) (MIT)
- 임베딩: [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) (MIT)
- UI 아이콘: [flaticon](https://www.flaticon.com/) (Attribution 필요)
- 코드: 학습 / 과제 목적

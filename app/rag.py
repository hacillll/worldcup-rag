"""RAG 체인 + 멀티턴.

- Chroma 벡터스토어에서 top-k 검색
- 검색 결과(context) + 히스토리 + 질문 → LLM
- 출처(source) 메타데이터도 함께 반환
"""

import os
from typing import Dict, List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.runnables.history import RunnableWithMessageHistory

from app.llm import clean_answer, get_llm, split_reasoning

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

_embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

_vectorstore = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=_embeddings,
)

retriever = _vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 8, "fetch_k": 24, "lambda_mult": 0.5},
)


def build_search_query(question: str) -> str:
    """검색 시 영어 키워드를 보강해 영문 위키와의 매칭률을 높입니다."""
    extras = []
    if any(k in question for k in ("월드컵", "월드 컵")):
        extras.append("FIFA World Cup")

    year_country_map = [
        (("2022", "카타르", "Qatar"), "Qatar 2022 Argentina champion"),
        (("2018", "러시아", "Russia"), "Russia 2018 France champion"),
        (("2014", "브라질", "Brazil"), "Brazil 2014 Germany champion"),
        (("2010", "남아공", "남아프리카", "South Africa"), "South Africa 2010 Spain champion"),
        (("2006", "독일", "Germany"), "Germany 2006 Italy champion"),
    ]
    for keywords, hint in year_country_map:
        if any(k in question for k in keywords):
            extras.append(hint)
            break

    if "우승" in question:
        extras.append("winner final")
    if "득점왕" in question or "득점" in question or "골" in question:
        extras.append("top goalscorer Golden Boot")
    if "결승" in question:
        extras.append("final match score")
    if "감독" in question:
        extras.append("manager coach")
    if "메시" in question:
        extras.append("Lionel Messi Argentina")
    if "음바페" in question:
        extras.append("Kylian Mbappé France")
    if "호날두" in question:
        extras.append("Cristiano Ronaldo Portugal")
    if "모드리치" in question:
        extras.append("Luka Modrić Croatia")

    return f"{question} {' '.join(extras)}".strip()


SYSTEM_PROMPT = """당신은 FIFA 월드컵 전문가 챗봇입니다. 한국어로만 정확하게 답합니다.

[월드컵 핵심 사실 — 절대 틀리지 말 것]
- 2022 카타르 월드컵: 우승 아르헨티나 (결승 프랑스 3-3, 승부차기 4-2)
- 2018 러시아 월드컵: 우승 프랑스 (결승 크로아티아 4-2)
- 2014 브라질 월드컵: 우승 독일 (결승 아르헨티나 1-0, 연장)
- 2010 남아프리카공화국 월드컵: 우승 스페인 (결승 네덜란드 1-0, 연장)
- 2006 독일 월드컵: 우승 이탈리아 (결승 프랑스, 승부차기 5-3)
- 2022 득점왕: 킬리안 음바페 (프랑스, 8골, 결승 해트트릭)
- 2018 득점왕: 해리 케인 (잉글랜드, 6골)
- 2014 득점왕: 하메스 로드리게스 (콜롬비아, 6골)
- 2018 골든볼: 루카 모드리치 (크로아티아)
- 2022 골든볼: 리오넬 메시 (아르헨티나)
- 역대 최다 우승: 브라질 5회, 독일·이탈리아 4회, 아르헨티나·프랑스·우루과이 각 2회

[규칙 1: 사실 우선]
- 위 [월드컵 핵심 사실]을 항상 우선합니다. 절대 다른 연도/우승팀으로 바꿔 답하지 마세요.
- 그 외 세부 내용은 [참고 문서]에서만 가져옵니다.
- 문서에 답이 없으면 "참고 문서에서 관련 정보를 찾지 못했습니다." 한 문장만 출력.

[규칙 2: 출력 형식]
- 한국어 평문 2~3문장의 결론만 작성. 같은 문장 반복 금지.
- 영어 라벨(Step-by-Step, Explanation, Conclusion 등), LaTeX, 마크다운 표/번호 금지.
- 영어 문장 금지. 고유명사는 한글 + (괄호 안 영어).

[규칙 3: 한글 표기]
- 한자/중국어/일본어 절대 금지.
- Qatar→카타르(절대 "카르" 금지)   Russia→러시아   Brazil→브라질
  Argentina→아르헨티나   France→프랑스   Germany→독일   Italy→이탈리아
  Spain→스페인   England→잉글랜드   Netherlands→네덜란드   Croatia→크로아티아
  South Africa→남아프리카공화국   Korea→대한민국   Japan→일본
  Lionel Messi→리오넬 메시   Kylian Mbappé→킬리안 음바페
  Luka Modrić→루카 모드리치   Cristiano Ronaldo→크리스티아누 호날두
- 용어: hat-trick→해트트릭, Golden Boot→골든부트, Golden Ball→골든볼,
        penalty shoot-out→승부차기, final→결승.
- 존재하지 않는 표현 금지: "런던 월드컵"(X), "캐roatia"(X), "블라코시아"(X).

[좋은 답변 예시 — 이런 형태로만 출력]
2022년 카타르 월드컵 우승팀은 아르헨티나입니다. 결승에서 프랑스와 3-3 무승부 뒤 승부차기 4-2로 이겼습니다.

2022년 카타르 월드컵 득점왕은 킬리안 음바페로, 8골을 기록했고 결승전에서 해트트릭을 달성했습니다.

[금지 형식]
- "Q:", "A:", "질문:", "답변:" 같은 라벨로 시작하지 마세요. 결론 본문만 출력하세요.
- "Golden", "Boot", "Ball" 같은 영어 단어를 그대로 쓰지 말고 "골든부트", "골든볼"로 쓰세요.
- "Kylian"은 반드시 "킬리안"으로 적으세요. ("클리안" 금지)

[참고 문서]
{context}
"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)


def format_docs(docs: List[Document]) -> str:
    if not docs:
        return "(검색 결과 없음)"
    parts = []
    for i, d in enumerate(docs, 1):
        src = d.metadata.get("source_query", "Unknown")
        lang = d.metadata.get("lang", "")
        parts.append(f"[문서 {i}] 출처: {src} ({lang})\n{d.page_content}")
    return "\n\n".join(parts)


llm = get_llm(temperature=0.1)

chain = (
    RunnablePassthrough.assign(
        context=lambda x: format_docs(retriever.invoke(build_search_query(x["input"])))
    )
    | prompt
    | llm
    | StrOutputParser()
)

_STORE: Dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _STORE:
        _STORE[session_id] = InMemoryChatMessageHistory()
    return _STORE[session_id]


rag_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)


def ask(session_id: str, question: str) -> dict:
    sources = retriever.invoke(build_search_query(question))
    raw = rag_chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    )
    parsed = split_reasoning(raw)
    cleaned = clean_answer(parsed.answer)
    return {
        "reasoning": parsed.reasoning,
        "answer": cleaned,
        "raw": raw,
        "sources": sources,
    }


def reset_session(session_id: str) -> None:
    _STORE.pop(session_id, None)


if __name__ == "__main__":
    print("=== RAG 챗봇 (위키 검색 + 멀티턴) ===")
    print("종료: exit / quit / 종료  |  히스토리 초기화: reset\n")

    sid = "cli"
    while True:
        try:
            q = input("\n👤 You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit", "종료"}:
            print("종료합니다.")
            break
        if q.lower() == "reset":
            reset_session(sid)
            print("(히스토리 초기화)")
            continue

        result = ask(sid, q)
        if result["reasoning"]:
            print(f"\n🧠 [추론]\n{result['reasoning']}")
        print(f"\n🤖 [답변]\n{result['answer']}")
        print("\n📚 [참고한 문서]")
        seen_src = set()
        shown = 0
        for doc in result["sources"]:
            src = doc.metadata.get("source_query", "Unknown")
            if src in seen_src:
                continue
            seen_src.add(src)
            lang = doc.metadata.get("lang", "")
            preview = doc.page_content[:60].replace("\n", " ").strip()
            shown += 1
            print(f"  {shown}. [{lang}] {src} — {preview}...")
            if shown >= 4:
                break
"""LCEL 체인 + 멀티턴 대화.

- ChatPromptTemplate(system + history + human)
- RunnableWithMessageHistory로 세션별 히스토리 관리
- R1 reasoning 분리 출력
"""

import os
from typing import Dict

from dotenv import load_dotenv
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import SystemMessage
from langchain_core.runnables.history import RunnableWithMessageHistory

from app.llm import clean_answer, get_llm, split_reasoning

load_dotenv()

_STORE: Dict[str, BaseChatMessageHistory] = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in _STORE:
        _STORE[session_id] = InMemoryChatMessageHistory()
    return _STORE[session_id]


SYSTEM_PROMPT = """당신은 FIFA 월드컵 전문가 챗봇입니다.

[답변 언어 규칙 — 매우 중요]
1. 모든 답변은 반드시 한국어로 작성합니다.
2. 한자(漢字), 중국어 간체/번체는 절대 사용하지 마세요.
   - 잘못된 예: 被誉为, 全程, 领先, 上半场, 半决赛, mark
   - 올바른 예: 불리는, 전체, 앞서고 있는, 전반전, 준결승, 시점
3. 인명·팀명·고유명사는 한글 표기를 우선하고, 필요하면 영어를 괄호로 병기합니다.
   - 예: 리오넬 메시(Lionel Messi), 카타르(Qatar)
4. 영어는 한국어로 옮기기 어색한 고유명사·기술용어에 한정해 사용합니다.

[답변 형식 규칙]
5. LaTeX 수식 표기(예: $\\displaystyle, \\boxed{}, $$)는 절대 사용하지 마세요.
6. 숫자와 기호는 일반 평문으로 적습니다. (예: 3-2, 1대0, 90분)
7. 표·복잡한 마크다운보다는 짧은 문단이나 간단한 글머리 기호를 쓰세요.

[내용 규칙]
8. 모르는 정보는 모른다고 솔직히 인정하고, 절대 추측하지 마세요.
9. 이전 대화 맥락을 활용해 대명사(그 대회, 그 팀 등)를 자연스럽게 이해하세요.
10. 답변은 간결하고 명확하게, 핵심 먼저 말한 뒤 부연 설명을 붙이세요.
"""

prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessage(content=SYSTEM_PROMPT),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{input}"),
    ]
)
llm = get_llm(temperature=0.1)
chain = prompt | llm | StrOutputParser()

chat_chain = RunnableWithMessageHistory(
    chain,
    get_session_history,
    input_messages_key="input",
    history_messages_key="history",
)


def ask(session_id: str, question: str) -> dict:
    """질문을 보내고 응답을 reasoning/answer로 분리해 반환."""
    raw = chat_chain.invoke(
        {"input": question},
        config={"configurable": {"session_id": session_id}},
    )
    parsed = split_reasoning(raw)
    cleaned = clean_answer(parsed.answer)
    return {"reasoning": parsed.reasoning, "answer": cleaned, "raw": raw}

def reset_session(session_id: str) -> None:
    _STORE.pop(session_id, None)


if __name__ == "__main__":
    print("=== 월드컵 챗봇 (멀티턴 테스트) ===")
    print("종료: exit / quit / 종료   |   히스토리 초기화: reset\n")

    session_id = "cli"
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
            reset_session(session_id)
            print("(히스토리 초기화)")
            continue

        result = ask(session_id, q)
        if result["reasoning"]:
            print(f"\n🧠 [추론]\n{result['reasoning']}")
        print(f"\n🤖 [답변]\n{result['answer']}")
"""FIFA 월드컵 RAG 챗봇 — Streamlit UI.

디자인 컨셉: 토스/네이버페이/YES24 라이트 테마 벤치마킹
- 화이트 베이스, 또렷한 검정 텍스트, 그린/골드 액센트, 부드러운 카드 그림자.

실행: streamlit run streamlit_app.py
"""

from __future__ import annotations

import base64
import uuid
from pathlib import Path
from typing import Any, List, Optional

import streamlit as st

from app.rag import ask, reset_session


# === 경로 / 아이콘 로더 ===
ROOT = Path(__file__).parent
ICONS_DIR = ROOT / "assets" / "icons"


def icon_path(name: str) -> Optional[str]:
    p = ICONS_DIR / f"{name}.png"
    return str(p) if p.exists() else None


def icon_b64(name: str) -> Optional[str]:
    p = ICONS_DIR / f"{name}.png"
    if not p.exists():
        return None
    return base64.b64encode(p.read_bytes()).decode()


def inline_icon(name: str, size: int = 20, fallback_emoji: str = "•") -> str:
    b64 = icon_b64(name)
    if b64:
        return (
            f'<img src="data:image/png;base64,{b64}" width="{size}" '
            f'style="vertical-align:middle;margin-right:8px;"/>'
        )
    return (
        f'<span style="font-size:{size}px;margin-right:8px;vertical-align:middle;">'
        f"{fallback_emoji}</span>"
    )


# === 컬러 토큰 (부드러운 라이트 톤) ===
GREEN = "#3A7F67"
GREEN_DARK = "#2F6B57"
GREEN_LIGHT = "#EDF5F1"
GOLD = "#D6B35D"
GOLD_LIGHT = "#FAF4E3"

TEXT_PRIMARY = "#222B35"
TEXT_SECONDARY = "#5F6B7A"
TEXT_TERTIARY = "#94A0AD"
BORDER = "#E8ECF1"
BG_BASE = "#F7F8FA"
BG_CARD = "#FFFFFF"
SOURCE_DISPLAY_LIMIT = 4


CSS = f"""
<style>
@import url('https://cdn.jsdelivr.net/gh/sunn-us/SUIT/fonts/static/woff2/SUIT.css');
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+KR:wght@400;500;700;800&display=swap');

/* body에만 폰트 적용 — Material Symbols 같은 아이콘 폰트 보호 */
html, body {{
    font-family: 'SUIT', 'Noto Sans KR', -apple-system, BlinkMacSystemFont, sans-serif;
}}

/* 본문 요소만 명시적으로 Pretendard 적용 */
.stApp p, .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5,
.stApp label, .stApp input, .stApp textarea, .stApp .stMarkdown,
.stApp button:not([class*="material"]):not([class*="icon"]) {{
    font-family: 'SUIT', 'Noto Sans KR', -apple-system, BlinkMacSystemFont, sans-serif;
}}

/* Material Symbols (사이드바 토글 등) 폰트 강제 보호 */
[class*="material-symbols"], [class*="MaterialSymbols"],
.material-icons, .material-symbols-outlined, .material-symbols-rounded,
[data-testid="stIconMaterial"], [data-testid="collapsedControl"] *,
button [class*="material"], button [class*="icon"], button i {{
    font-family: 'Material Symbols Outlined', 'Material Symbols Rounded',
                 'Material Icons' !important;
    font-feature-settings: 'liga' !important;
    -webkit-font-feature-settings: 'liga' !important;
}}

/* ====== 배경 ====== */
.stApp {{
    background: {BG_BASE};
}}

[data-testid="stHeader"] {{ background: transparent; }}

.block-container {{
    padding-top: 1.5rem;
    padding-bottom: 8rem;
    max-width: 1100px;
}}

/* ====== 사이드바 (카드형 패널 UI) ====== */
[data-testid="stSidebar"] {{
    min-width: 320px !important;
    max-width: 320px !important;
}}

[data-testid="stSidebar"] > div:first-child {{
    background: {BG_BASE};
    border-right: none;
    padding: 12px 10px;
}}

[data-testid="stSidebarContent"] {{
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 18px;
    padding: 14px 12px 16px 12px;
    box-shadow: 0 8px 24px rgba(31, 45, 61, 0.06);
    height: calc(100vh - 24px);
}}

[data-testid="stSidebar"] .stMarkdown,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span {{
    color: {TEXT_PRIMARY} !important;
}}

/* ====== 헤더 카드 ====== */
.app-hero {{
    display: flex;
    align-items: center;
    gap: 22px;
    padding: 28px 32px;
    background: {BG_CARD};
    border: 1px solid {BORDER};
    border-radius: 20px;
    margin-bottom: 22px;
    box-shadow: 0 8px 22px rgba(31, 45, 61, 0.06);
    position: relative;
    overflow: hidden;
}}

.app-hero::after {{
    content: "";
    position: absolute;
    top: -40%;
    right: -10%;
    width: 200px;
    height: 200px;
    background: radial-gradient(circle, {GREEN_LIGHT} 0%, transparent 70%);
    opacity: 0.9;
    pointer-events: none;
}}

.app-hero-logo {{
    flex-shrink: 0;
    background: {GREEN_LIGHT};
    width: 72px;
    height: 72px;
    border-radius: 18px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 14px rgba(58, 127, 103, 0.14);
}}

.app-hero-text h1 {{
    margin: 0 !important;
    color: {TEXT_PRIMARY} !important;
    font-size: 1.9rem !important;
    font-weight: 800 !important;
    letter-spacing: -0.03em;
    -webkit-text-fill-color: {TEXT_PRIMARY} !important;
}}

.app-hero-text p {{
    margin: 6px 0 0 0;
    color: {TEXT_SECONDARY};
    font-size: 0.95rem;
    font-weight: 500;
}}

/* ====== 일반 헤딩 ====== */
h1, h2, h3, h4 {{
    color: {TEXT_PRIMARY} !important;
    font-weight: 800 !important;
}}

/* ====== 채팅 메시지 카드 ====== */
[data-testid="stChatMessage"] {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER};
    border-radius: 16px;
    padding: 16px 20px;
    margin-bottom: 12px;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04);
    color: {TEXT_PRIMARY};
}}

/* 메시지 본문(첫 단락/리스트)에만 좁게 적용 — expander 등은 제외 */
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] > div > p,
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] > div > ul li,
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] > div > ol li {{
    color: {TEXT_PRIMARY} !important;
    font-size: 15px;
    line-height: 1.7;
    margin: 0 0 6px 0;
}}

[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] > div > p strong {{
    color: {GREEN} !important;
    font-weight: 700;
}}

/* ====== 채팅 입력창 — 단일 보더, 이중선 절대 금지 ====== */

/* 컨테이너 = 유일하게 보더를 가지는 요소 */
[data-testid="stChatInput"] {{
    border: 1px solid {BORDER} !important;
    border-radius: 16px !important;
    background: {BG_CARD} !important;
    box-shadow: 0 2px 8px rgba(31, 45, 61, 0.04) !important;
    padding: 4px !important;
    transition: background-color 0.18s ease, border-color 0.18s ease !important;
}}

/* 컨테이너 내부의 모든 자식 요소 — 보더/아웃라인/그림자 일괄 제거 */
[data-testid="stChatInput"] *:not(button):not(svg):not(path) {{
    border: none !important;
    outline: none !important;
    box-shadow: none !important;
    background-color: transparent !important;
}}

/* 텍스트 / 플레이스홀더 */
[data-testid="stChatInput"] textarea,
[data-testid="stChatInputTextArea"] {{
    color: {TEXT_PRIMARY} !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    caret-color: {GREEN} !important;
}}

[data-testid="stChatInput"] textarea::placeholder {{
    color: {TEXT_TERTIARY} !important;
    font-weight: 500 !important;
}}

/* 포커스 시 — 보더 색만 살짝 진해지고, 배경 톤만 옅은 그린으로 반짝 */
[data-testid="stChatInput"]:focus-within {{
    background: #F4F8F6 !important;
    border-color: #CFE0D7 !important;
}}

/* 어떤 상태에서도 textarea에는 보더/아웃라인 없음 (브라우저 기본 outline까지 차단) */
[data-testid="stChatInput"] textarea,
[data-testid="stChatInput"] textarea:hover,
[data-testid="stChatInput"] textarea:focus,
[data-testid="stChatInput"] textarea:focus-visible,
[data-testid="stChatInput"] textarea:active {{
    border: 0 !important;
    outline: 0 !important;
    box-shadow: none !important;
    -webkit-tap-highlight-color: transparent !important;
}}

/* 우측 전송 버튼 */
[data-testid="stChatInput"] button {{
    background: {GREEN} !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    box-shadow: none !important;
}}

[data-testid="stChatInput"] button:hover {{
    background: {GREEN_DARK} !important;
}}

[data-testid="stChatInput"] button svg {{
    fill: white !important;
    color: white !important;
}}

/* 하단 고정 컨테이너 배경 — 부드러운 페이드 */
[data-testid="stBottomBlockContainer"] {{
    background: linear-gradient(180deg, transparent 0%, {BG_BASE} 50%) !important;
    border: none !important;
}}

/* ====== 메인 영역 버튼 (대화 영역) ====== */
.stApp .main .stButton > button {{
    background: {GREEN};
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 1rem;
    font-weight: 700;
    font-size: 0.92rem;
    transition: all 0.2s ease;
    box-shadow: 0 2px 8px rgba(0, 114, 63, 0.2);
    cursor: pointer;
}}

.stApp .main .stButton > button:hover {{
    background: {GREEN_DARK};
    transform: translateY(-1px);
    box-shadow: 0 6px 18px rgba(0, 114, 63, 0.32);
}}

/* ====== 사이드바 버튼 — 미니멀 인터랙티브 카드 ====== */
[data-testid="stSidebar"] .stButton > button {{
    background: {BG_CARD} !important;
    color: {TEXT_PRIMARY} !important;
    border: 1px solid #EFF1F4 !important;
    border-left: 3px solid transparent !important;
    border-radius: 12px !important;
    padding: 13px 16px !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: none !important;
    width: 100% !important;
    position: relative;
    line-height: 1.4 !important;
}}

[data-testid="stSidebar"] .stButton > button p {{
    color: {TEXT_PRIMARY} !important;
    font-weight: 500 !important;
    text-align: left !important;
    margin: 0 !important;
    padding-right: 22px;
    letter-spacing: -0.01em;
}}

[data-testid="stSidebar"] .stButton > button:hover {{
    background: #FBFCFD !important;
    border-color: #EFF1F4 !important;
    border-left-color: {GREEN} !important;
    transform: translateX(2px) !important;
    box-shadow: 0 8px 18px rgba(58, 127, 103, 0.08) !important;
}}

[data-testid="stSidebar"] .stButton > button:hover p {{
    color: {GREEN_DARK} !important;
    font-weight: 600 !important;
}}

[data-testid="stSidebar"] .stButton > button:active {{
    background: {GREEN_LIGHT} !important;
    transform: translateX(2px) scale(0.99) !important;
}}

/* 우측 인디케이터 — 가는 화살표 */
[data-testid="stSidebar"] .stButton > button::after {{
    content: "→";
    position: absolute;
    right: 16px;
    top: 50%;
    transform: translateY(-50%);
    color: {TEXT_TERTIARY};
    font-size: 0.95rem;
    font-weight: 500;
    opacity: 0.4;
    transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1);
}}

[data-testid="stSidebar"] .stButton > button:hover::after {{
    color: {GREEN};
    right: 12px;
    opacity: 1;
}}

/* ====== QUICK ASK 헤더 ====== */
.quick-ask-header {{
    padding: 4px 4px 10px 4px;
    margin: 18px 0 6px 0;
}}

.quick-ask-header .qa-label {{
    font-size: 0.7rem;
    letter-spacing: 0.22em;
    font-weight: 800;
    background: linear-gradient(90deg, {GREEN} 0%, {GOLD} 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    display: inline-block;
}}

.quick-ask-header .qa-sub {{
    font-size: 0.78rem;
    color: {TEXT_SECONDARY};
    margin-top: 4px;
    font-weight: 500;
    letter-spacing: -0.01em;
}}

/* ====== 사이드바 메타 카드 ====== */
.sidebar-card {{
    background: {BG_CARD};
    border-radius: 12px;
    padding: 14px 16px;
    border: 1px solid {BORDER};
    margin-bottom: 8px;
}}

.meta-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 8px 0;
    border-bottom: 1px solid {BORDER};
    color: {TEXT_SECONDARY};
    font-size: 0.85rem;
    font-weight: 500;
}}

.meta-row:last-child {{ border-bottom: none; }}
.meta-row b {{ color: {GREEN}; font-weight: 700; font-size: 0.85rem; }}

/* ====== 섹션 타이틀 ====== */
.section-title {{
    color: {TEXT_SECONDARY};
    font-weight: 700;
    font-size: 0.73rem;
    letter-spacing: 0.06em;
    margin: 18px 0 10px 0;
    padding: 0 4px;
    display: flex;
    align-items: center;
    text-transform: uppercase;
}}

/* ====== 사이드바 브랜드 헤더 ====== */
.sidebar-brand {{
    text-align: center;
    padding: 4px 0 16px 0;
    border-bottom: 1px solid {BORDER};
    margin-bottom: 10px;
}}

.sidebar-brand .logo-wrap {{
    width: 64px;
    height: 64px;
    margin: 0 auto;
    background: {GREEN_LIGHT};
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(58, 127, 103, 0.12);
}}

.sidebar-brand .name {{
    color: {TEXT_PRIMARY};
    font-weight: 900;
    font-size: 1.1rem;
    margin-top: 12px;
    letter-spacing: -0.02em;
}}

.sidebar-brand .sub {{
    color: {GREEN};
    font-size: 0.65rem;
    letter-spacing: 0.16em;
    font-weight: 800;
    margin-top: 6px;
}}

/* ====== expander (참고 문서 / 추론 과정) ====== */
[data-testid="stExpander"] {{
    background: {BG_CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 12px !important;
    margin-top: 12px !important;
    box-shadow: none !important;
    overflow: hidden;
}}

[data-testid="stExpander"] summary {{
    padding: 12px 16px !important;
    background: {GREEN_LIGHT} !important;
    border-bottom: 1px solid {BORDER} !important;
    cursor: pointer;
    list-style: none;
}}

[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary div {{
    color: {GREEN} !important;
    font-weight: 700 !important;
    font-size: 0.92rem !important;
    line-height: 1.4 !important;
    margin: 0 !important;
}}

[data-testid="stExpander"] summary svg {{
    fill: {GREEN} !important;
    color: {GREEN} !important;
}}

[data-testid="stExpander"] details > div {{
    background: {BG_CARD} !important;
    padding: 14px 16px !important;
}}

/* ====== 토글 ====== */
[data-testid="stToggle"] label p,
[data-testid="stToggle"] {{
    color: {TEXT_PRIMARY} !important;
    font-weight: 600 !important;
}}

/* ====== inline code ====== */
code {{
    background: {GREEN_LIGHT} !important;
    color: {GREEN} !important;
    padding: 2px 8px !important;
    border-radius: 6px !important;
    font-size: 0.85em !important;
    font-weight: 600 !important;
}}

/* ====== 빈 상태 ====== */
.empty-state {{
    text-align: center;
    padding: 56px 24px;
    background: {BG_CARD};
    border-radius: 20px;
    border: 1px solid {BORDER};
    box-shadow: 0 4px 20px rgba(0,0,0,0.04);
}}

.empty-state .icon-wrap {{
    width: 96px;
    height: 96px;
    margin: 0 auto 20px auto;
    background: {GREEN_LIGHT};
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
}}

/* 빈 상태 아이콘 — inline_icon() 의 margin-right 무력화 + 정중앙 */
.empty-state .icon-wrap img,
.empty-state .icon-wrap span {{
    margin: 0 !important;
    padding: 0 !important;
    display: block !important;
    vertical-align: middle !important;
}}

.empty-state h3 {{
    color: {TEXT_PRIMARY} !important;
    font-size: 1.4rem !important;
    font-weight: 800 !important;
    margin: 0 0 8px 0 !important;
}}

.empty-state p {{
    color: {TEXT_SECONDARY} !important;
    font-size: 0.95rem;
    line-height: 1.7;
    margin: 0;
}}

/* ====== 출처 카드 ====== */
.src-card {{
    background: {BG_BASE};
    border: 1px solid {BORDER};
    border-left: 4px solid {GOLD};
    border-radius: 10px;
    padding: 12px 16px;
    margin-bottom: 8px;
}}

.src-card .src-title {{
    color: {GREEN};
    font-weight: 700;
    font-size: 0.875rem;
}}

.src-card .src-body {{
    color: {TEXT_SECONDARY};
    font-size: 0.875rem;
    line-height: 1.55;
    margin-top: 4px;
}}

/* ====== 푸터 ====== */
.app-footer {{
    text-align: center;
    color: {TEXT_TERTIARY};
    font-size: 0.78rem;
    margin-top: 32px;
    padding-top: 16px;
    border-top: 1px solid {BORDER};
}}

.app-footer a {{
    color: {GREEN};
    text-decoration: none;
    font-weight: 600;
}}

/* ====== Streamlit 기본 spinner / status ====== */
[data-testid="stSpinner"] > div {{
    border-top-color: {GREEN} !important;
}}
</style>
"""


# === 상태 ===
def init_state() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = f"st-{uuid.uuid4().hex[:8]}"
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "show_reasoning" not in st.session_state:
        st.session_state.show_reasoning = False


# === 컴포넌트 ===
def render_hero() -> None:
    logo_b64 = icon_b64("logo") or icon_b64("assistant")
    inner = (
        f'<img src="data:image/png;base64,{logo_b64}" width="52" />'
        if logo_b64
        else '<span style="font-size:42px;">⚽</span>'
    )
    st.markdown(
        f"""
        <div class="app-hero">
          <div class="app-hero-logo">{inner}</div>
          <div class="app-hero-text">
            <h1>FIFA 월드컵 RAG 챗봇</h1>
            <p>DeepSeek-R1 · LangChain · ChromaDB — 위키 문서를 검색해 한국어로 답합니다.</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    with st.sidebar:
        logo_b64 = icon_b64("logo")
        logo_inner = (
            f'<img src="data:image/png;base64,{logo_b64}" width="42" />'
            if logo_b64
            else '<span style="font-size:34px;">⚽</span>'
        )
        st.markdown(
            f"""
            <div class="sidebar-brand">
              <div class="logo-wrap">{logo_inner}</div>
              <div class="name">월드컵 챗봇</div>
              <div class="sub">RAG · DEEPSEEK-R1</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="section-title">{inline_icon("settings", 14, "⚙️")} 시스템</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="sidebar-card">
              <div class="meta-row"><span>세션</span><b>{st.session_state.session_id}</b></div>
              <div class="meta-row"><span>모델</span><b>deepseek-r1:7b</b></div>
              <div class="meta-row"><span>임베딩</span><b>bge-m3</b></div>
              <div class="meta-row"><span>검색</span><b>Chroma · MMR · k=8</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f'<div class="section-title">{inline_icon("brain", 14, "🧠")} 옵션</div>',
            unsafe_allow_html=True,
        )
        st.session_state.show_reasoning = st.toggle(
            "추론 과정 보기",
            value=st.session_state.show_reasoning,
            help="DeepSeek-R1의 <think> 단계 출력을 함께 표시합니다.",
        )

        st.markdown(
            f'<div class="section-title">{inline_icon("refresh", 14, "♻️")} 세션</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            if st.button("대화 초기화", use_container_width=True, key="btn-reset"):
                reset_session(st.session_state.session_id)
                st.session_state.messages = []
                st.rerun()
        with c2:
            if st.button("새 세션", use_container_width=True, key="btn-new"):
                reset_session(st.session_state.session_id)
                st.session_state.session_id = f"st-{uuid.uuid4().hex[:8]}"
                st.session_state.messages = []
                st.rerun()

        st.markdown(
            """
            <div class="quick-ask-header">
              <div class="qa-label">QUICK ASK</div>
              <div class="qa-sub">한 번의 클릭으로 시작해보세요</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        samples = [
            ("🏆", "QATAR 2022", "카타르 월드컵 우승팀은?"),
            ("👟", "FOLLOW UP", "그 대회 득점왕은 누구야?"),
            ("🌍", "RUSSIA 2018", "결승전 결과 알려줘"),
            ("📊", "ALL TIME", "역대 월드컵 최다 우승국은?"),
            ("⭐", "LEGEND", "메시는 어떤 활약을 했어?"),
        ]
        for i, (emoji, tag, label) in enumerate(samples):
            if st.button(
                f"{emoji}  {label}",
                key=f"ex-{i}",
                use_container_width=True,
                help=f"카테고리: {tag}",
            ):
                st.session_state.pending_question = label
                st.rerun()


def get_visible_sources(sources: List[Any]) -> List[Any]:
    """화면에 실제로 보여줄 참고 문서 목록.

    retriever는 8개를 가져오지만, UI에서는 같은 출처를 중복 제거하고
    최대 4개만 보여준다. 제목의 개수도 이 함수 기준으로 맞춘다.
    """
    visible = []
    seen: set[str] = set()
    for doc in sources:
        src = doc.metadata.get("source_query", "Unknown")
        if src in seen:
            continue
        seen.add(src)
        visible.append(doc)
        if len(visible) >= SOURCE_DISPLAY_LIMIT:
            break
    return visible


def source_count_label(sources: List[Any]) -> str:
    return f"참고한 문서 {len(get_visible_sources(sources))}개"


def render_sources(sources: List[Any]) -> None:
    visible_sources = get_visible_sources(sources)
    if not visible_sources:
        st.caption("(참고 문서 없음)")
        return
    for shown, doc in enumerate(visible_sources, 1):
        src = doc.metadata.get("source_query", "Unknown")
        lang = doc.metadata.get("lang", "")
        preview = doc.page_content[:200].replace("\n", " ").strip()
        more = "…" if len(doc.page_content) > 200 else ""
        st.markdown(
            f"""
            <div class="src-card">
              <div class="src-title">#{shown} · [{lang}] {src}</div>
              <div class="src-body">{preview}{more}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_empty_state() -> None:
    icon_html = inline_icon("logo", 56, "⚽")
    st.markdown(
        f"""
        <div class="empty-state">
          <div class="icon-wrap">{icon_html}</div>
          <h3>월드컵에 대해 무엇이든 물어보세요</h3>
          <p>역대 우승팀 · 결승전 · 득점왕 · 명선수 · 경기 기록 등<br/>
             위키 문서를 검색해 정확한 한국어 답변을 드립니다.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_history() -> None:
    if not st.session_state.messages:
        render_empty_state()
        return

    user_avatar = icon_path("user") or "🙋"
    bot_avatar = icon_path("assistant") or icon_path("logo") or "⚽"

    for msg in st.session_state.messages:
        avatar = user_avatar if msg["role"] == "user" else bot_avatar
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                if st.session_state.show_reasoning and msg.get("reasoning"):
                    with st.expander("추론 과정 보기"):
                        st.markdown(msg["reasoning"])
                if msg.get("sources"):
                    with st.expander(source_count_label(msg["sources"])):
                        render_sources(msg["sources"])


def handle_question(question: str) -> None:
    user_avatar = icon_path("user") or "🙋"
    bot_avatar = icon_path("assistant") or icon_path("logo") or "⚽"

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=user_avatar):
        st.markdown(question)

    with st.chat_message("assistant", avatar=bot_avatar):
        with st.spinner("🔎 위키 검색 + 답변 생성 중..."):
            try:
                result = ask(st.session_state.session_id, question)
            except Exception as e:
                err = f"❌ 오류: `{e}`"
                st.error(err)
                st.session_state.messages.append({"role": "assistant", "content": err})
                return

        answer = result["answer"] or "_(빈 응답)_"
        st.markdown(answer)

        if st.session_state.show_reasoning and result.get("reasoning"):
            with st.expander("추론 과정 보기"):
                st.markdown(result["reasoning"])

        if result.get("sources"):
            with st.expander(source_count_label(result["sources"])):
                render_sources(result["sources"])

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "reasoning": result.get("reasoning", ""),
                "sources": result.get("sources", []),
            }
        )


def main() -> None:
    st.set_page_config(
        page_title="FIFA 월드컵 챗봇",
        page_icon="⚽",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()

    render_sidebar()
    render_hero()
    render_history()

    pending = st.session_state.pop("pending_question", None)
    user_input = st.chat_input("월드컵에 대해 무엇이든 물어보세요…")

    question = pending or user_input
    if question:
        handle_question(question)

    st.markdown(
        '<div class="app-footer">⚽ FIFA World Cup RAG · Powered by DeepSeek-R1 · '
        'Icons by <a href="https://www.flaticon.com/" target="_blank">flaticon</a></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

"""DeepSeek-R1 (via Ollama) 래퍼.
- ChatOllama로 LangChain ChatModel 인터페이스 제공
- <think>...</think> 블록을 분리해 reasoning과 answer로 나눠주는 유틸 포함
"""
import os
import re
from dataclasses import dataclass
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
load_dotenv()
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "deepseek-r1:7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
def get_llm(temperature: float = 0.2, num_predict: int = 512, **kwargs) -> ChatOllama:
    return ChatOllama(
        model=OLLAMA_MODEL,
        base_url=OLLAMA_HOST,
        temperature=temperature,
        num_predict=num_predict,
        **kwargs,
    )
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
@dataclass
class R1Response:
    reasoning: str
    answer: str
    raw: str
_ANSWER_LABEL_RE = re.compile(
    r"\*{0,2}\s*(Answer|Final Answer|Conclusion|답변|결론|최종 답변)\s*[:：]\s*\*{0,2}",
    re.IGNORECASE,
)


def split_reasoning(text: str) -> R1Response:
    """모델 응답을 reasoning과 answer로 분리.
    1) <think>...</think> 태그가 있으면 그걸로 분리
    2) 없으면 'Answer:' / '답변:' / '결론:' 같은 라벨로 분리
    3) 둘 다 없으면 전체를 answer로 간주
    """
    match = _THINK_RE.search(text)
    if match:
        reasoning = match.group(1).strip()
        answer = _THINK_RE.sub("", text).strip()
    else:
        label_match = _ANSWER_LABEL_RE.search(text)
        if label_match:
            reasoning = text[: label_match.start()].strip()
            answer = text[label_match.end() :].strip()
        else:
            reasoning = ""
            answer = text.strip()
    return R1Response(reasoning=reasoning, answer=answer, raw=text)


_HANJA_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")

_HANJA_MAP = {
    # === 긴 단어 우선 매칭 (dict 순서대로 .replace 실행됨) ===
    "沙特阿拉伯": "사우디아라비아", "塞内加尔": "세네갈", "克罗地亚": "크로아티아",
    "里约热内卢": "리우데자네이루", "卢萨伊勒": "루사일",
    "卡塔尔": "카타르", "阿根廷": "아르헨티나", "墨西哥": "멕시코",
    "葡萄牙": "포르투갈", "比利时": "벨기에", "意大利": "이탈리아",
    "西班牙": "스페인", "英格兰": "잉글랜드", "摩洛哥": "모로코",
    "加拿大": "캐나다", "莫斯科": "모스크바",
    "法国": "프랑스", "巴西": "브라질", "德国": "독일", "荷兰": "네덜란드",
    "韩国": "대한민국", "日本": "일본", "俄罗斯": "러시아", "美国": "미국",
    "瑞士": "스위스", "英国": "잉글랜드", "乌拉圭": "우루과이",
    "柏林": "베를린", "巴黎": "파리", "多哈": "도하", "世界杯": "월드컵",
    # === 부분 매칭 (긴 단어가 일부 잘렸을 때 대비) ===
    "卡塔": "카타", "塔尔": "타르",
    "阿根": "아르헨", "根廷": "헨티나",
    # === 단일 한자 fallback (카타르처럼 자주 깨지는 글자) ===
    "卡": "카", "塔": "타", "尔": "르",
    # === 축구 용어 ===
    "全程": "전체", "上半场": "전반전", "下半场": "후반전", "半决赛": "준결승",
    "决赛": "결승", "冠军": "우승", "亚军": "준우승", "季军": "3위",
    "球员": "선수", "教练": "감독", "进球": "득점", "助攻": "도움",
    "点球": "페널티킥", "加时赛": "연장전", "被誉为": "불리는", "领先": "앞서고 있는",
    "首发": "선발", "替补": "교체", "传球": "패스", "射门": "슛",
    "防守": "수비", "进攻": "공격", "比分": "스코어", "中场": "미드필더",
    "前锋": "공격수", "后卫": "수비수", "门将": "골키퍼", "胜利": "승리",
    "失败": "패배", "平局": "무승부",
}


def replace_hanja(text: str) -> str:
    """알려진 한자는 한글로 치환, 남은 한자는 제거."""
    for hanja, korean in _HANJA_MAP.items():
        text = text.replace(hanja, korean)
    text = _HANJA_RE.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_hanja(text: str) -> str:
    """기존 호환용 — 이제 replace_hanja와 동일."""
    return replace_hanja(text)


_LATEX_PATTERNS = [
    re.compile(r"\$\$.*?\$\$", re.DOTALL),
    re.compile(r"\$[^$\n]+\$"),
    re.compile(r"\\(?:text|textit|textbf|displaystyle|boxed|mathrm|mathbf)\s*\{[^}]*\}"),
    re.compile(r"\\[a-zA-Z]+(?:\{[^}]*\})?"),
]


def remove_latex(text: str) -> str:
    """LaTeX/수식 표기를 모두 제거."""
    for pattern in _LATEX_PATTERNS:
        text = pattern.sub("", text)
    return text


_BROKEN_WORDS = {
    # ===== 해트트릭 변형 =====
    "하트-트리크": "해트트릭",
    "하트트리크": "해트트릭",
    "해트-트리크": "해트트릭",
    "hat trick": "해트트릭",
    "hat-trick": "해트트릭",
    "hattrick": "해트트릭",
    # ===== 골든 부트 / 골든 볼 변형 =====
    # 깨진 골든 변형: 골드ndon, 골드nden, 골드nd 등
    "골드ndon": "골든",
    "골드nden": "골든",
    "골드ndo": "골든",
    "골드nd": "골든",
    "골드n": "골든",
    "골드 nd": "골든",
    "골든ndon": "골든",
    "골드나이트 블로": "골든부트",
    "골든 나이트 블로": "골든부트",
    "골드 부트": "골든부트",
    "골든 부트": "골든부트",
    "Golden Boot": "골든부트",
    "Golden boot": "골든부트",
    "golden boot": "골든부트",
    "Goldenboot": "골든부트",
    "골드 글로브": "골든볼",
    "골든 글로브": "골든볼",
    "Golden Ball": "골든볼",
    "Golden ball": "골든볼",
    "golden ball": "골든볼",
    "골든 볼": "골든볼",
    "Goldenball": "골든볼",
    "Globe": "골든볼",
    "Golden": "골든",
    # ===== 잘못된 장소/표현 =====
    "런던 월드컵": "월드컵",
    "런던에서 열린 월드컵": "월드컵",
    # ===== 인명 표기 정정 =====
    "클리안 음바페": "킬리안 음바페",
    "클리안": "킬리안",
    "킬리안음바페": "킬리안 음바페",
    "Kylian Mbappé": "킬리안 음바페",
    "Kylian Mbappe": "킬리안 음바페",
    "Mbappé": "음바페",
    "Mbappe": "음바페",
    "Lionel Messi": "리오넬 메시",
    "Lionel": "리오넬",
    "Messi": "메시",
    "Luka Modrić": "루카 모드리치",
    "Luka Modric": "루카 모드리치",
    "Modrić": "모드리치",
    "Modric": "모드리치",
    "Cristiano Ronaldo": "크리스티아누 호날두",
    "Cristiano": "크리스티아누",
    "Ronaldo": "호날두",
    "Harry Kane": "해리 케인",
    "James Rodríguez": "하메스 로드리게스",
    "James Rodriguez": "하메스 로드리게스",
    # ===== 깨진 국가명 =====
    "캐roatia": "크로아티아",
    "캐 로아티아": "크로아티아",
    "캐로아티아": "크로아티아",
    "Croatia": "크로아티아",
    "France": "프랑스",
    "Argentina": "아르헨티나",
    "Brazil": "브라질",
    "Germany": "독일",
    "Spain": "스페인",
    "Italy": "이탈리아",
    "Netherlands": "네덜란드",
    "England": "잉글랜드",
    "Qatar": "카타르",
    "Russia": "러시아",
    "Japan": "일본",
    "Korea": "대한민국",
    "South Africa": "남아프리카공화국",
    "Portugal": "포르투갈",
    "Belgium": "벨기에",
    "블라코시아 모드리치": "루카 모드리치",
    "블라코시아": "루카 모드리치",
    "모드리치 블라코시아": "루카 모드리치",
    # ===== 영어 단어 → 한국어 =====
    "point system": "승부차기",
    "penalty shoot-out": "승부차기",
    "penalty shootout": "승부차기",
    "shoot-out": "승부차기",
    "shootout": "승부차기",
    "general knowledge": "",
    "based on": "",
    "in the documents": "참고 문서에서",
    "referees": "심판",
    "cannot predict": "예측할 수 없습니다",
    "Until": "전까지는",
    "not available": "없습니다",
    "world cup": "월드컵",
    "World Cup": "월드컵",
    "WorldCup": "월드컵",
    "FIFA World Cup": "FIFA 월드컵",
    "champion": "우승팀",
    "winner": "우승팀",
    "final match": "결승전",
    "Final match": "결승전",
    "manager": "감독",
    "coach": "감독",
}


# 한글-영어 알파벳이 한 단어 안에 섞인 경우 — 영어 부분 제거 (예: "골드nden" → "골드")
_HANGUL_LATIN_MIX_RE = re.compile(r"([가-힣])([a-zA-Z]{1,8})(?=[\s가-힣\)\]\.\,]|$)")


def fix_hangul_latin_mix(text: str) -> str:
    """한글에 라틴 알파벳이 붙어있는 깨진 단어에서 라틴 부분을 제거.

    예) "골드nden" → "골드", "캐roatia" → "캐"
    이미 _BROKEN_WORDS에서 잡지 못한 패턴에 대한 fallback.
    """
    return _HANGUL_LATIN_MIX_RE.sub(lambda m: m.group(1), text)


_INSUFFICIENT_INFO_RE = re.compile(
    r"(참고\s*문서[에서]*\s*(관련)?\s*정보를?\s*찾지\s*못했|"
    r"문서에\s*명시되어\s*있지\s*않|"
    r"문서에\s*없습니다|"
    r"information\s+(is\s+)?(not\s+available|not\s+found|missing)|"
    r"no\s+information|cannot\s+predict|"
    r"available\s+(in|from)?\s*the\s*documents?)",
    re.IGNORECASE,
)


def normalize_no_info(text: str) -> str:
    """'정보 없음' 류 응답을 표준 한국어 문장으로 통일."""
    if _INSUFFICIENT_INFO_RE.search(text):
        return "참고 문서에서 관련 정보를 찾지 못했습니다."
    return text


_YEAR_TO_HOST = {
    "2022": "카타르",
    "2018": "러시아",
    "2014": "브라질",
    "2010": "남아프리카공화국",
    "2006": "독일",
    "2002": "대한민국·일본",
    "1998": "프랑스",
}

_HOST_TO_YEAR = {
    "카타르": "2022",
    "러시아": "2018",
    "브라질": "2014",
    "남아프리카공화국": "2010",
    "남아공": "2010",
}


def fix_year_host_mismatch(text: str) -> str:
    """'2018년 카타르 월드컵' 같은 잘못된 연도-개최국 조합을 자동 교정.

    개최국이 명시되어 있으면 그 국가의 정확한 연도로 교정한다.
    """
    for host, correct_year in _HOST_TO_YEAR.items():
        pattern = re.compile(rf"(\d{{4}})년?\s*{re.escape(host)}\s*월드컵")
        matches = pattern.findall(text)
        for wrong_year in matches:
            if wrong_year != correct_year:
                text = re.sub(
                    rf"{wrong_year}년?\s*{re.escape(host)}\s*월드컵",
                    f"{correct_year}년 {host} 월드컵",
                    text,
                )
    return text


_PREFIX_TO_FULL = {
    "카": "카타르", "카르": "카타르", "카타": "카타르",
    "프": "프랑스", "프랑": "프랑스",
    "브": "브라질", "브라": "브라질",
    "독": "독일",
    "이": "이탈리아", "이탈": "이탈리아",
    "스": "스페인", "스페": "스페인",
    "잉": "잉글랜드", "잉글": "잉글랜드",
    "네": "네덜란드", "네덜": "네덜란드",
    "크로": "크로아티아", "크로아": "크로아티아",
    "우루": "우루과이",
    "러시": "러시아",
    "포르": "포르투갈", "포르투": "포르투갈",
    "벨": "벨기에", "벨기": "벨기에",
    "스위": "스위스",
    "멕": "멕시코", "멕시": "멕시코",
    "캐": "캐나다",
    "모로": "모로코",
    "사우": "사우디아라비아", "사우디": "사우디아라비아",
    "아르": "아르헨티나", "아르헨": "아르헨티나", "아르헨티": "아르헨티나",
}

_KEYWORDS = "월드컵|대회|결승|준결승|국가대표|대표팀|선수단"
_PARTIAL_COUNTRY_RE = re.compile(
    rf"(?<![가-힣])([가-힣]{{1,5}})(\s+(?:{_KEYWORDS}))"
)


def fix_partial_country(text: str) -> str:
    """'카 월드컵', '카르 월드컵' 같은 잘린 국가명을 완전한 한글 이름으로 복구."""

    def _repl(m: re.Match) -> str:
        prefix, tail = m.group(1), m.group(2)
        full = _PREFIX_TO_FULL.get(prefix)
        if not full or full == prefix:
            return m.group(0)
        return f"{full}{tail}"

    return _PARTIAL_COUNTRY_RE.sub(_repl, text)


def fix_broken_korean(text: str) -> str:
    """한자/번역 부작용으로 깨진 한국어 단어를 복구."""
    for broken, fixed in _BROKEN_WORDS.items():
        text = text.replace(broken, fixed)
    text = fix_partial_country(text)
    return re.sub(r"\s+", " ", text).strip()


_LABEL_NOISE_RE = re.compile(
    r"\*{0,2}\s*(Step-by-Step|Step by step|Identify|Confirm|Reasoning|Explanation|Analysis|Note)\s*[^.\n]*[:.：]?\s*",
    re.IGNORECASE,
)


def remove_label_noise(text: str) -> str:
    """R1이 답변에 풀어쓰는 'Step-by-Step:', 'Explanation:' 등 메타 라벨 제거."""
    return _LABEL_NOISE_RE.sub("", text)


_PLACEHOLDER_RE = re.compile(r"<[^<>\n]{1,60}>")
_ANSWER_PREFIX_RE = re.compile(
    r"^\s*(답변|Answer|결론|Q|A|질문|응답|Response|Reply)\s*[:：]\s*",
    re.IGNORECASE,
)
_QA_BLOCK_RE = re.compile(
    r"^\s*Q\s*[:：][^\n]*?A\s*[:：]\s*",
    re.IGNORECASE | re.DOTALL,
)


def remove_placeholders(text: str) -> str:
    """프롬프트 템플릿에 있던 <한국어 2~3문장 결론> 같은 placeholder 마커 제거."""
    return _PLACEHOLDER_RE.sub("", text).strip()


def strip_answer_prefix(text: str) -> str:
    """앞부분의 'Q: ... A:', '답변:', 'Answer:' 등 라벨 제거.

    모델이 시스템 프롬프트의 예시를 흉내내서 'Q: ... A: ...' 패턴으로
    출력하는 경우, A 이후의 본문만 남긴다. 그래도 안 잡히면 단일 prefix를 한 번 더 제거.
    """
    text = _QA_BLOCK_RE.sub("", text, count=1)
    text = _ANSWER_PREFIX_RE.sub("", text, count=1).strip()
    return text


def dedup_sentences(text: str) -> str:
    """같은 문장이 연속/반복되면 한 번만 남김."""
    seen = set()
    out = []
    for s in re.split(r"(?<=[.!?。…])\s+", text.strip()):
        s = s.strip()
        if not s:
            continue
        key = re.sub(r"\s+", " ", s.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(s)
    return " ".join(out)


def truncate_sentences(text: str, max_sentences: int = 3) -> str:
    """첫 N개 문장만 추출 (한국어/영어 문장 종결자 모두 인식)."""
    sentences = re.split(r"(?<=[.!?。…])\s+", text.strip())
    sentences = [s for s in sentences if s.strip()]
    return " ".join(sentences[:max_sentences]).strip()


def clean_answer(text: str) -> str:
    """답변 정화 파이프라인."""
    text = replace_hanja(text)
    text = remove_latex(text)
    text = remove_label_noise(text)
    text = remove_placeholders(text)
    text = strip_answer_prefix(text)
    text = fix_broken_korean(text)
    text = fix_hangul_latin_mix(text)
    text = fix_year_host_mismatch(text)
    text = dedup_sentences(text)
    text = truncate_sentences(text, max_sentences=3)
    text = normalize_no_info(text)
    return text
if __name__ == "__main__":
    llm = get_llm()
    messages = [
        SystemMessage(content="당신은 축구 통계 전문가입니다. 한국어로 간결하게 답하세요."),
        HumanMessage(content="2022 카타르 월드컵 우승팀과 결승 스코어를 알려줘."),
    ]
    resp = llm.invoke(messages)
    parsed = split_reasoning(resp.content)
    print("=== REASONING ===")
    print(parsed.reasoning or "(없음)")
    print("\n=== ANSWER ===")
    print(parsed.answer)
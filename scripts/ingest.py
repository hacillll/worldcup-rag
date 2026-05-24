"""Wikipedia → 청킹 → 임베딩 → ChromaDB 적재 (한 방에).

실행:
    python -m scripts.ingest

옵션:
    --reset    기존 Chroma DB 삭제 후 새로 만듦
"""

import argparse
import os
import shutil
import sys

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import WikipediaLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

CHROMA_PATH = os.getenv("CHROMA_PATH", "./data/chroma")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")

PAGES = [
    ("FIFA World Cup", "en"),
    ("2022 FIFA World Cup", "en"),
    ("2018 FIFA World Cup", "en"),
    ("2014 FIFA World Cup", "en"),
    ("2010 FIFA World Cup", "en"),
    ("List of FIFA World Cup finals", "en"),
    ("List of FIFA World Cup top goalscorers", "en"),
    ("List of FIFA World Cup-winning managers", "en"),
    ("FIFA 월드컵", "ko"),
    ("2022년 FIFA 월드컵", "ko"),
    ("2018년 FIFA 월드컵", "ko"),
]


def fetch_wikipedia(pages):
    docs = []
    for query, lang in pages:
        print(f"  [{lang}] {query} ...", end=" ", flush=True)
        try:
            loader = WikipediaLoader(
                query=query,
                lang=lang,
                load_max_docs=1,
                doc_content_chars_max=200000,
            )
            page_docs = loader.load()
            if page_docs:
                doc = page_docs[0]
                doc.metadata["source_query"] = query
                doc.metadata["lang"] = lang
                docs.append(doc)
                print(f"OK ({len(doc.page_content):,} chars)")
            else:
                print("(빈 결과)")
        except Exception as e:
            print(f"FAIL: {e}")
    return docs


def chunk(docs, chunk_size=400, chunk_overlap=80):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(docs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reset", action="store_true", help="기존 Chroma DB 삭제 후 재생성")
    args = parser.parse_args()

    if args.reset and os.path.isdir(CHROMA_PATH):
        print(f"⚠ 기존 Chroma DB 삭제: {CHROMA_PATH}")
        shutil.rmtree(CHROMA_PATH)

    print("\n=== [1/4] Wikipedia 다운로드 ===")
    docs = fetch_wikipedia(PAGES)
    print(f"→ {len(docs)}개 페이지 수집")
    if not docs:
        print("수집된 페이지가 없습니다."); sys.exit(1)

    print("\n=== [2/4] 청킹 ===")
    chunks = chunk(docs)
    print(f"→ {len(chunks)}개 청크 생성")

    print(f"\n=== [3/4] 임베딩 모델 로드: {EMBEDDING_MODEL} ===")
    print("(첫 실행 시 모델 다운로드로 몇 분 걸립니다)")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"\n=== [4/4] ChromaDB 적재 → {CHROMA_PATH} ===")
    vs = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH,
    )
    count = vs._collection.count()
    print(f"✓ 완료. 저장된 벡터: {count}개")


if __name__ == "__main__":
    main()
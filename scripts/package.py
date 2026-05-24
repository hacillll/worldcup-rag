"""제출용 ZIP 패키징.

가상환경, 벡터 DB, 캐시 등 무거운/생성 가능한 항목을 제외하고
프로젝트 루트를 깔끔하게 ZIP으로 묶는다.

실행:
    python -m scripts.package
    python -m scripts.package --out C:/Users/me/Desktop/worldcup-rag.zip
"""

from __future__ import annotations

import argparse
import os
import sys
import zipfile
from datetime import datetime
from pathlib import Path

# Windows 콘솔에서 UTF-8 출력 강제 (이모지/한글 깨짐 방지)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# === 제외 규칙 ===
EXCLUDE_DIRS = {
    ".venv", "venv", "env", "ENV",
    "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".git", ".idea", ".vscode",
    "data",            # ChromaDB 영구 저장소 (재인덱싱 가능)
    ".cache", "huggingface",
    "node_modules", "build", "dist",
}

EXCLUDE_FILE_NAMES = {
    ".DS_Store", "Thumbs.db", "desktop.ini",
    ".env",                              # 비밀 환경 변수 보호
    "credentials.toml", "stats.toml",    # Streamlit 사용자 자격증명
}

EXCLUDE_SUFFIXES = {".pyc", ".pyo", ".pyd", ".log"}


def should_skip(path: Path, root: Path) -> bool:
    rel_parts = path.relative_to(root).parts
    for part in rel_parts:
        if part in EXCLUDE_DIRS:
            return True
    if path.is_file():
        if path.name in EXCLUDE_FILE_NAMES:
            return True
        if path.suffix.lower() in EXCLUDE_SUFFIXES:
            return True
    return False


def collect_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for current, dirs, filenames in os.walk(root):
        current_path = Path(current)
        # 디렉토리 가지치기 (효율을 위해 EXCLUDE_DIRS는 walk 단계에서 제거)
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for name in filenames:
            file_path = current_path / name
            if should_skip(file_path, root):
                continue
            files.append(file_path)
    return files


def make_zip(root: Path, out_path: Path, files: list[Path]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    archive_base = root.name  # ZIP 내 최상위 폴더명
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED, compresslevel=8) as zf:
        for f in files:
            rel = f.relative_to(root)
            arcname = Path(archive_base) / rel
            zf.write(f, arcname.as_posix())


def human_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} TB"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="ZIP 출력 경로 (기본: 프로젝트 부모 폴더에 worldcup-rag_YYYYMMDD-HHMM.zip)",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    project_name = root.name

    if args.out:
        out_path = Path(args.out).resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M")
        out_path = root.parent / f"{project_name}_{stamp}.zip"

    print(f"\n📦 패키징 시작")
    print(f"  • 프로젝트 루트: {root}")
    print(f"  • 출력 ZIP:      {out_path}")

    files = collect_files(root)
    total = sum(f.stat().st_size for f in files)
    print(f"  • 파일 수:       {len(files):,}개")
    print(f"  • 원본 크기:     {human_size(total)}")

    make_zip(root, out_path, files)

    zip_size = out_path.stat().st_size
    print(f"\n✅ 완료!")
    print(f"  • ZIP 크기:      {human_size(zip_size)}")
    print(f"  • 위치:          {out_path}\n")


if __name__ == "__main__":
    main()

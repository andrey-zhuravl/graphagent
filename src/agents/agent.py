# agent.py
import hashlib
import sys
from pathlib import Path
from typing import List

import requests
from pgvector.sqlalchemy import Vector
from sqlalchemy import create_engine, text, Column, Integer, String, Text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from tqdm import tqdm

DB_URL = "postgresql+psycopg2://agent:agent123@localhost:5422/agentdb"
TABLE_NAME = "code_chunks"
MODEL_NAME = "nomic-ai/nomic-embed-text-v1.5"
CHUNK_SIZE = 1000      # символов
CHUNK_OVERLAP = 200    # символов
IGNORE_DIRS = {".git", "__pycache__", "node_modules", "build", "dist", ".idea", ".venv", "chroma_db"}
IGNORE_EXT = {".png", ".jpg", ".jpeg", ".gif", ".pdf", ".zip", ".lock", ".log"}
# Адрес твоей запущенной Nomic-embed-text-v1.5
# LM Studio по умолчанию: http://localhost:1234/v1/embeddings
# ollama:                 http://localhost:11434/api/embeddings
EMBEDDING_URL = "http://192.168.1.12:1234/v1/embeddings"

# Заголовки и тело запроса для LM Studio
HEADERS = {"Content-Type": "application/json"}

Base = declarative_base()

class Chunk(Base):
    __tablename__ = TABLE_NAME
    id          = Column(Integer, primary_key=True)
    file_path   = Column(String, index=True)
    source      = Column(String, index=True)   # относительный путь
    chunk_index = Column(Integer)
    content     = Column(Text, nullable=False)
    embedding   = Column(Vector(768))          # nomic-embed-text-v1.5

engine = create_engine(DB_URL, future=True, echo=False)
Session = sessionmaker(bind=engine)

def init_db():
    Base.metadata.create_all(engine)
    with engine.connect() as conn:
        conn.execute(text(f"""
            CREATE INDEX IF NOT EXISTS ix_{TABLE_NAME}_embedding 
            ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 200);
        """))
        conn.commit()


# --------------------------------------------------------------
# Функция получения эмбеддинга через твою запущенную модель
# --------------------------------------------------------------
def get_embedding(text: str) -> List[float]:
    payload = {
        "model": "nomic-ai/nomic-embed-text-v1.5",   # имя может быть любым, главное совпадает с тем, что в LM Studio
        "input": text
    }
    try:
        r = requests.post(EMBEDDING_URL, headers=HEADERS, json=payload, timeout=60)
        r.raise_for_status()
        return r.json()["data"][0]["embedding"]
    except Exception as e:
        print(f"Ошибка эмбеддинга: {e}")
        return None

# --------------------------------------------------------------
# Утилиты
# --------------------------------------------------------------
def should_ignore(path: Path) -> bool:
    return any(part.startswith('.') for part in path.parts) or \
           path.suffix.lower() in IGNORE_EXT or \
           any(ignored in path.parts for ignored in IGNORE_DIRS)

def text_to_chunk(text: str):
    chunks = []
    i = 0
    while i < len(text):
        j = i + CHUNK_SIZE
        chunks.append(text[i:j])
        i = j - CHUNK_OVERLAP
        if j >= len(text): break
    return chunks

def file_id(filepath: str) -> str:
    """Детерминированный ID по содержимому + пути (чтобы не дублировать)"""
    hasher = hashlib.md5()
    hasher.update(filepath.encode('utf-8'))
    with open(filepath, 'rb') as f:
        while chunk := f.read(8192):
            hasher.update(chunk)
    return hasher.hexdigest()

# --------------------------------------------------------------
# Основная функция сканирования
# --------------------------------------------------------------
# --------------------------------------------------------------
def scan_directory(root_path: str):
    init_db()
    root = Path(root_path).resolve()
    if not root.is_dir():
        print("Путь не папка")
        return

    session = Session()
    added = files = 0

    for file_path in tqdm(list(root.rglob("*")), desc="Сканирование"):
        if not file_path.is_file() or should_ignore(file_path):
            continue

        try:
            content = file_path.read_text(encoding="utf-8", errors="ignore")
        except:
            continue

        for idx, chunk_text in enumerate(text_to_chunk(content)):
            if len(chunk_text.strip()) < 50:
                continue
            emb = get_embedding(chunk_text)
            if not emb:
                continue

            session.merge(Chunk(                 # merge = upsert, чтобы можно было пересканировать
                file_path=str(file_path),
                source=str(file_path.relative_to(root)),
                chunk_index=idx,
                content=chunk_text,
                embedding=emb
            ))
            added += 1
            if added % 30 == 0:
                session.commit()

        files += 1

    session.commit()
    session.close()
    print(f"\nГотово! Файлов обработано: {files}, чанков добавлено/обновлено: {added}")

# --------------------------------------------------------------
# CLI
# --------------------------------------------------------------
def print_help():
    print("Использование:")
    print("  python agent.py scan <путь_к_репозиторию>   — просканировать и добавить в Chroma")
    print("  python agent.py count                        — показать количество документов")

if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "scan":
        print("Использование: python agent_pg.py scan ./путь_к_репозиторию")
        sys.exit(1)
    scan_directory(sys.argv[2])
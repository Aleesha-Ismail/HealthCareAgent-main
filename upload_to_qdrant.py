import argparse
import os
import uuid

import pandas as pd
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from services import require_env

load_dotenv()

DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "medquad")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
DEFAULT_BATCH_SIZE = 256
REQUIRED_COLUMNS = {"question", "answer", "source", "focus_area"}


def point_id(row) -> str:
    """Deterministic ID so re-running the upload updates rows instead of duplicating them."""
    key = f"{row.question}\n{row.source}\n{row.focus_area}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed the MedQuAD CSV and upload it to a Qdrant collection."
    )
    parser.add_argument("--csv", default="medquad.csv", help="Path to the MedQuAD CSV.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Delete the collection before uploading (recommended after changing the embedding model).",
    )
    return parser.parse_args()


def ensure_collection(client: QdrantClient, name: str, vector_size: int, recreate: bool) -> None:
    existing = {collection.name for collection in client.get_collections().collections}

    if recreate and name in existing:
        client.delete_collection(name)
        existing.discard(name)
        print(f"Deleted collection: {name}")

    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )
        print(f"Created collection: {name}")
    else:
        print(f"Collection '{name}' already exists; upserting with deterministic IDs.")


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.csv):
        raise SystemExit(
            f"Dataset not found: {args.csv}\n"
            "Place the MedQuAD CSV next to this script or pass --csv /path/to/medquad.csv."
        )

    client = QdrantClient(
        url=require_env("qdrant_cluster_endpoint"),
        api_key=require_env("qdrant_cluster_api_key"),
    )

    model = SentenceTransformer(EMBEDDING_MODEL)
    vector_size = model.get_sentence_embedding_dimension()

    ensure_collection(client, args.collection, vector_size, args.recreate)

    dataframe = pd.read_csv(args.csv).fillna("")

    missing = REQUIRED_COLUMNS - set(dataframe.columns)
    if missing:
        raise SystemExit(f"CSV is missing required columns: {', '.join(sorted(missing))}")

    print(f"Loaded {len(dataframe)} rows from {args.csv}")

    for start in tqdm(range(0, len(dataframe), args.batch_size)):
        batch = dataframe.iloc[start : start + args.batch_size]
        rows = list(batch.itertuples(index=False))

        texts = [
            f"Question: {row.question}\nAnswer: {row.answer}"
            for row in rows
        ]

        embeddings = model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        points = [
            PointStruct(
                id=point_id(row),
                vector=embedding.tolist(),
                payload={
                    "question": row.question,
                    "answer": row.answer,
                    "source": row.source,
                    "focus_area": row.focus_area,
                },
            )
            for row, embedding in zip(rows, embeddings)
        ]

        client.upsert(collection_name=args.collection, points=points, wait=True)

    info = client.get_collection(args.collection)

    print("\nUpload completed successfully!")
    print("Collection Information")
    print("----------------------")
    print(f"Collection : {args.collection}")
    print(f"Vectors    : {info.points_count}")
    print(f"Dimension  : {vector_size}")


if __name__ == "__main__":
    main()

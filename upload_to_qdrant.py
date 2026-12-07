import os
import uuid

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from sentence_transformers import SentenceTransformer

from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Distance,
    VectorParams,
    PointStruct,
)


# ----------------------------
# Load Environment Variables
# ----------------------------
load_dotenv()

QDRANT_API_KEY = os.getenv("qdrant_cluster_api_key")
QDRANT_ENDPOINT = os.getenv("qdrant_cluster_endpoint")
QDRANT_CLUSTER_ID = os.getenv("qdrant_cluster_id")  # optional

COLLECTION_NAME = "medquad"


# ----------------------------
# Initialize Qdrant Client
# ----------------------------
client = QdrantClient(
    url=QDRANT_ENDPOINT,
    api_key=QDRANT_API_KEY,
)


# ----------------------------
# Embedding Model
# ----------------------------
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

VECTOR_SIZE = model.get_sentence_embedding_dimension()


# ----------------------------
# Create Collection
# ----------------------------
collections = client.get_collections().collections
existing = [c.name for c in collections]

if COLLECTION_NAME not in existing:
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=VECTOR_SIZE,
            distance=Distance.COSINE,
        ),
    )
    print(f"Created collection: {COLLECTION_NAME}")
else:
    print(f"Collection '{COLLECTION_NAME}' already exists.")


# ----------------------------
# Load Dataset
# ----------------------------
df = pd.read_csv("medquad.csv")

print(f"Loaded {len(df)} rows")


# Fill missing values
df = df.fillna("")


# ----------------------------
# Upload in Batches
# ----------------------------
BATCH_SIZE = 256

for start in tqdm(range(0, len(df), BATCH_SIZE)):

    batch = df.iloc[start:start + BATCH_SIZE]

    texts = [
        f"Question: {row.question}\nAnswer: {row.answer}"
        for row in batch.itertuples(index=False)
    ]

    embeddings = model.encode(
        texts,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    points = []

    for row, embedding in zip(batch.itertuples(index=False), embeddings):

        payload = {
            "question": row.question,
            "answer": row.answer,
            "source": row.source,
            "focus_area": row.focus_area,
        }

        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector=embedding.tolist(),
                payload=payload,
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True,
    )

print("\nUpload completed successfully!")

info = client.get_collection(COLLECTION_NAME)

print("\nCollection Information")
print("----------------------")
print(f"Collection : {COLLECTION_NAME}")
print(f"Vectors    : {info.points_count}")
print(f"Dimension  : {VECTOR_SIZE}")
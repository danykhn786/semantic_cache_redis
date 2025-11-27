# redis_semantic_cache_poc.py
import json
import numpy as np
from sentence_transformers import SentenceTransformer
import redis
from redis.commands.search.field import VectorField, TextField
# from redis.commands.search.indexDefinition import IndexDefinition, IndexType
from redis.commands.search.index_definition import IndexDefinition, IndexType
from redis.commands.search.query import Query

# ---------- CONFIG ----------
REDIS_HOST = "localhost"
REDIS_PORT = 6379
INDEX_NAME = "idx:prompts"
DOC_PREFIX = "prompt:"
VECTOR_FIELD = "content_embedding"
EMBEDDING_DIM = 384   # all-MiniLM-L6-v2 -> 384
DISTANCE_METRIC = "COSINE"  # or "IP" or "L2" depending on index type
KNN = 5
SIMILARITY_THRESHOLD = 0.82  # tune this for POC
# ----------------------------

# Connect and model
r = redis.Redis(host=REDIS_HOST, port=REDIS_PORT, decode_responses=False)
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

def create_index():
    """Create RediSearch index with a vector field and some text fields."""
    try:
        # Define schema fields
        schema = (
            TextField("prompt_text"),
            TextField("intent_json"),
            VectorField(
                VECTOR_FIELD,
                "FLAT",  # or "HNSW" depending on redis version/config; FLAT simpler for POC
                {"TYPE": "FLOAT32", "DIM": EMBEDDING_DIM, "DISTANCE_METRIC": DISTANCE_METRIC},
            ),
        )
        # IndexDefinition: index HASH keys with prefix DOC_PREFIX
        definition = IndexDefinition(prefix=[DOC_PREFIX], index_type=IndexType.HASH)
        r.ft(INDEX_NAME).create_index(schema, definition=definition)
        print("Index created.")
    except Exception as e:
        # index may already exist
        print("Index creation exception (maybe exists):", e)

def embed_text(text: str) -> np.ndarray:
    emb = model.encode(text, normalize_embeddings=True)  # normalized helps with cosine
    arr = np.asarray(emb, dtype=np.float32)
    return arr

def upsert_document(doc_id: str, prompt_text: str, intent_dict: dict):
    """
    Store a doc in Redis HASH with a vector field containing raw bytes of float32.
    Key: f"{DOC_PREFIX}{doc_id}"
    Fields: prompt_text (TEXT), intent_json (TEXT), content_embedding (BLOB bytes)
    """
    key = f"{DOC_PREFIX}{doc_id}"
    emb = embed_text(prompt_text)
    emb_bytes = emb.tobytes()
    # store hash: note we store intent JSON as text
    r.hset(key, mapping={
        "prompt_text": prompt_text,
        "intent_json": json.dumps(intent_dict),
        VECTOR_FIELD: emb_bytes
    })
    # optional: set TTL if you want
    # r.expire(key, 60*60*24)  # e.g. 24 hours
    print(f"Upserted {key}")

def search_similar(prompt: str, top_k: int = KNN):
    q_emb = embed_text(prompt)
    q_bytes = q_emb.tobytes()
    # KNN query using param $BLOB
    base_query = f"*=>[KNN {top_k} @{VECTOR_FIELD} $BLOB]"
    q = Query(base_query).return_fields("prompt_text", "intent_json").dialect(2)
    params = {"BLOB": q_bytes}
    res = r.ft(INDEX_NAME).search(q, query_params=params)
    hits = []
    for doc in res.docs:
        # Calculate similarity using dot product (since embeddings normalized)
        stored_bytes = r.hget(doc.id, VECTOR_FIELD)
        vec = np.frombuffer(stored_bytes, dtype=np.float32)
        # If model normalized embeddings, cosine = dot
        score = float(np.dot(q_emb, vec))
        hits.append({
            "id": doc.id,
            "prompt_text": doc.prompt_text.decode() if isinstance(doc.prompt_text, bytes) else doc.prompt_text,
            "intent_json": (doc.intent_json.decode() if isinstance(doc.intent_json, bytes) else doc.intent_json),
            "score": score
        })
    # sort by score desc
    hits = sorted(hits, key=lambda x: x["score"], reverse=True)
    return hits

# ---------------- DEMO ----------------
if __name__ == "__main__":
    create_index()

    # Example: insert canonical prompt + intent
    doc_id = "coffee_shop_1"
    prompt1 = "Create a website for my coffee shop where it displays multiple products I offer and different pages"
    intent1 = {
        "intent": "create_website",
        "domain": "coffee_shop",
        "pages": ["home", "menu", "about", "contact"],
        "components": ["product_grid", "cart", "contact_form"]
    }
    upsert_document(doc_id, prompt1, intent1)

    # Now query with a semantically similar prompt
    # incoming = "I want a website for my coffee shop that lists all the drinks and several pages"
    incoming = "create a website for my coffee shop where it displays multiple products"
    hits = search_similar(incoming, top_k=3)
    print("Search hits:")
    for h in hits:
        print(h)

    # Decision: if top hit above threshold, return cached JSON
    if hits and hits[0]["score"] >= SIMILARITY_THRESHOLD:
        print("Returning cached intent:")
        print(json.loads(hits[0]["intent_json"]))
    else:
        # fallback: call your intent extraction pipeline (LLM) and then cache result
        print("No good cached match — call normal intent pipeline and cache result.")
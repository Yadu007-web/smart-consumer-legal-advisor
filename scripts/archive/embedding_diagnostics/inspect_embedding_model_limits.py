from sentence_transformers import SentenceTransformer
from transformers import AutoConfig, AutoTokenizer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("=" * 70)
print("EMBEDDING MODEL CONFIGURATION AUDIT")
print("=" * 70)

print("\n[1] Loading SentenceTransformer model...")

model = SentenceTransformer(MODEL_NAME)

print("Model:", MODEL_NAME)
print("SentenceTransformer max_seq_length:", model.max_seq_length)
print("Embedding dimension:", model.get_sentence_embedding_dimension())

print("\n[2] Inspecting underlying transformer configuration...")

config = AutoConfig.from_pretrained(MODEL_NAME)

print("Maximum position embeddings:", config.max_position_embeddings)
print("Hidden size:", config.hidden_size)
print("Number of attention heads:", config.num_attention_heads)

print("\n[3] Inspecting tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

print("Tokenizer model maximum:", tokenizer.model_max_length)

print("\n[4] Final assessment...")

effective_limit = min(
    model.max_seq_length,
    config.max_position_embeddings
)

print("Effective SentenceTransformer limit:", effective_limit)

if effective_limit >= 512:
    print("Assessment: All prepared chunks can fit.")
else:
    print(
        "Assessment: Some prepared chunks may be truncated."
    )
    print(
        "We must adjust chunk sizes before generating embeddings."
    )

print("\n" + "=" * 70)
print("MODEL INSPECTION COMPLETE")
print("=" * 70)
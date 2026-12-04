import argparse
import numpy as np
from sentence_transformers import SentenceTransformer

if __name__ == "__main__":
    p=argparse.ArgumentParser(description="Sanity-check query/document embedding similarity for the configured encoder")
    p.add_argument("--model",default="BAAI/bge-small-en-v1.5")
    p.add_argument("--instruction",default="Represent this sentence for searching relevant passages: ")
    a=p.parse_args()
    model=SentenceTransformer(a.model,device="cpu")
    model.max_seq_length=512
    text="The study found an association between exposure and disease risk."
    doc=model.encode([text],normalize_embeddings=True,convert_to_numpy=True)[0]
    query=model.encode([a.instruction+text],normalize_embeddings=True,convert_to_numpy=True)[0]
    cosine=float(np.dot(doc,query)/(np.linalg.norm(doc)*np.linalg.norm(query)))
    print({"encoder":a.model,"query_document_cosine_same_text":cosine})
    if cosine < 0.90:
        raise SystemExit("Unexpectedly low self-text query/document similarity; inspect encoder/prefix setup.")

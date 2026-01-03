import os, chromadb
from fastapi import FastAPI, Query
from llama_index.core import StorageContext, VectorStoreIndex, Settings, QueryBundle
from llama_index.llms.gemini import Gemini
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from app.utils import get_nodes_from_documents, get_optimal_context
from app.reranker import CustomReranker

app = FastAPI()

def configure_settings():
    Settings.llm = Gemini(model="gemini-2.5-flash", api_key=os.getenv("GOOGLE_API_KEY"))
    Settings.embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")

@app.post("/ingest")
async def ingest_docs(strategy: str = Query("sliding", enum=["sliding", "semantic"])):
    configure_settings()
    
    db = chromadb.PersistentClient(path="./chroma_db")
    
    # Task 3 Prep: Wipe old collection to ensure no 'Polluted' data (US House/McCarthy)
    try:
        db.delete_collection("policy_docs")
        print("--- DATABASE RESET: Old collections cleared ---")
    except:
        pass
        
    chroma_collection = db.get_or_create_collection("policy_docs")
    nodes = get_nodes_from_documents(strategy=strategy)
    
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    
    VectorStoreIndex(nodes, storage_context=storage_context)
    return {"message": f"Successfully ingested {len(nodes)} policy chunks locally."}

@app.get("/query")
async def query_index(text: str):
    configure_settings()
    db = chromadb.PersistentClient(path="./chroma_db")
    chroma_collection = db.get_or_create_collection("policy_docs")
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    index = VectorStoreIndex.from_vector_store(vector_store)

    # PART A: Retrieve top 20 candidates (Higher k for scanned docs)
    retriever = index.as_retriever(similarity_top_k=20)
    initial_nodes = retriever.retrieve(text)

    if not initial_nodes:
        return {"response": "No relevant policy documents found.", "total_nodes_found": 0}

    # PART B: Custom Re-Ranking logic
    reranker = CustomReranker()
    reranked_nodes = reranker.postprocess_nodes(initial_nodes, query_bundle=QueryBundle(query_str=text))

    # PART C: Context Window Management (4000 token limit)
    context_str = get_optimal_context(reranked_nodes, token_limit=4000)

    # Final Generation
    prompt = f"Policy Context:\n{context_str}\n\nUser Question: {text}\nAnswer accurately using the policy context."
    response = Settings.llm.complete(prompt)

    return {
        "query": text, 
        "response": str(response),
        "total_nodes_found": len(initial_nodes),
        "reranked_top_score": reranked_nodes[0].score if reranked_nodes else 0
    }
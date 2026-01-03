import os
from typing import List
from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter, SemanticSplitterNodeParser
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.core.schema import NodeWithScore
from llama_index.readers.file import PyMuPDFReader

def get_nodes_from_documents(strategy: str = "sliding"):
    """Task 2: Intelligent Document Chunking"""
    pdf_reader = PyMuPDFReader()
    data_dir = "/app/data" # Maps to C:\...\data\PDF via Docker
    
    # DEBUG: Verify file detection
    if os.path.exists(data_dir):
        files = os.listdir(data_dir)
        print(f"--- INGESTION DEBUG: Found {len(files)} files in {data_dir}: {files} ---")
    else:
        print(f"--- ERROR: {data_dir} NOT FOUND ---")

    reader = SimpleDirectoryReader(
        input_dir=data_dir,
        file_extractor={".pdf": pdf_reader},
        recursive=True
    )
    documents = reader.load_data()

    if strategy == "semantic":
        # Strategy B: Semantic boundary detection
        embed_model = FastEmbedEmbedding(model_name="BAAI/bge-small-en-v1.5")
        parser = SemanticSplitterNodeParser(
            buffer_size=1, 
            breakpoint_percentile_threshold=95, 
            embed_model=embed_model
        )
    else:
        # Strategy A: Sliding window with overlap
        # Solves Requirement 2: Sentences/Lists spanning across chunks
        parser = SentenceSplitter(
            chunk_size=768, 
            chunk_overlap=150,
            include_metadata=True
        )

    return parser.get_nodes_from_documents(documents)

def get_optimal_context(nodes: List[NodeWithScore], token_limit: int = 4000) -> str:
    """Task 3 Part C: Context Window Management"""
    total_tokens = 0
    selected_content = []
    
    # Ensure we take highest-ranked content first
    for node_with_score in nodes:
        content = node_with_score.node.get_content()
        node_tokens = len(content) // 4 
        
        if total_tokens + node_tokens <= token_limit:
            selected_content.append(content)
            total_tokens += node_tokens
        else:
            break 
            
    return "\n\n---\n\n".join(selected_content)
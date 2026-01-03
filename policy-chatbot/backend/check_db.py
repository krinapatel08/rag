import chromadb

# 1. Connect to the local folder we created
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("policy_documents")

# 2. Grab 1 sample chunk
sample = collection.get(limit=1)

print("--- Metadata Audit ---")
if sample['metadatas']:
    metadata = sample['metadatas'][0]
    print(f"File Source: {metadata.get('file_name')}")
    print(f"Page Number: {metadata.get('page_label')}")
    print(f"Document ID: {metadata.get('document_id')}")
else:
    print("❌ No metadata found!")
import chromadb
from sentence_transformers import SentenceTransformer
import os
import shutil
import requests
import json

DB_PATH = "./chroma_hr_policy_db"
COLLECTION_NAME = "hr_policy_collection"
OLLAMA_MODEL = "gemma3:1b"

POLICY_DOCUMENTS = [
    {
        "id": "leave_policy",
        "text": "Employees at InnoTech Solutions are entitled to 25 days of annual leave per calendar year. Sick leave is capped at 12 days and requires a medical certificate for absences exceeding two days. Up to 5 days of unused annual leave can be carried forward to the next year.",
        "metadata": {"category": "Leave", "source": "Internal_Wiki_v2"}
    },
    {
        "id": "wfh_policy",
        "text": "Our Work From Home (WFH) policy allows eligible employees to work remotely up to 2 days per week. Eligibility is based on role requirements and manager approval. All WFH requests must be logged in the HR portal at least 24 hours in advance.",
        "metadata": {"category": "WFH", "source": "HR_Policy_Manual_2024"}
    },
    {
        "id": "appraisal_policy",
        "text": "The annual appraisal cycle is conducted every April. Employee performance is rated on a scale of 1 to 5. Salary increments and performance bonuses are directly linked to these ratings and the company's overall financial health.",
        "metadata": {"category": "Appraisal", "source": "Performance_Framework"}
    },
    {
        "id": "conduct_policy",
        "text": "InnoTech maintains a high standard of workplace behavior, prohibiting any form of harassment or discrimination. Employees must strictly adhere to data privacy rules and disclose any potential conflicts of interest to their department heads immediately.",
        "metadata": {"category": "Conduct", "source": "Ethics_Handbook"}
    }
]

print("Loading embedding model...")
embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

def create_embeddings(texts):
    return embedding_model.encode(texts).tolist()

def setup_vector_database():
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.create_collection(
        name=COLLECTION_NAME, 
        metadata={"hnsw:space": "cosine"}
    )
    return collection

def index_hr_documents(collection):
    ids = [doc["id"] for doc in POLICY_DOCUMENTS]
    texts = [doc["text"] for doc in POLICY_DOCUMENTS]
    metadatas = [doc["metadata"] for doc in POLICY_DOCUMENTS]
    embeddings = create_embeddings(texts)
    
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings
    )
    print(f"Indexed {len(ids)} documents into {COLLECTION_NAME}.")

def retrieve_hr_content(collection, query, top_k=3):
    query_embedding = create_embeddings([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    
    chunks = []
    for i in range(len(results['ids'][0])):
        chunks.append({
            "id": results['ids'][0][i],
            "text": results['documents'][0][i],
            "metadata": results['metadatas'][0][i],
            "distance": results['distances'][0][i]
        })
    return chunks

def build_grounded_prompt(query, chunks):
    context_text = "\n\n".join([f"Source: {c['id']}\nContent: {c['text']}" for c in chunks])
    prompt = f"""
You are the InnoTech Solutions HR Assistant. Answer the employee's question strictly using the provided policy context below.
If the context does not contain enough information to answer the question, clearly state: "I am sorry, but I do not have enough information in the current policies to answer this."

CONTEXT:
{context_text}

QUESTION:
{query}

ANSWER:
"""
    return prompt

def generate_answer(query, chunks):
    prompt = build_grounded_prompt(query, chunks)
    url = "http://localhost:11434/api/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }
    try:
        response = requests.post(url, json=payload)
        return response.json().get("response", "Error generating response.")
    except Exception as e:
        return f"Error calling Ollama: {str(e)}"

def generate_answer_without_retrieval(query):
    url = "http://localhost:11434/api/generate"
    prompt = f"You are an HR Assistant. Answer this employee question based on your general knowledge: {query}"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False
    }
    try:
        response = requests.post(url, json=payload)
        return response.json().get("response", "Error generating response.")
    except Exception as e:
        return f"Error calling Ollama: {str(e)}"

def answer_with_rag(collection, query, top_k=3):
    print(f"\n--- PROCESSING QUERY: {query} ---")
    chunks = retrieve_hr_content(collection, query, top_k)
    
    print("\n[RETRIEVED CHUNKS]")
    for i, chunk in enumerate(chunks):
        print(f"{i+1}. ID: {chunk['id']}, Distance: {chunk['distance']:.4f}")
        print(f"   Snippet: {chunk['text'][:100]}...")
    
    answer = generate_answer(query, chunks)
    print("\n[FINAL RAG ANSWER]")
    print(answer)
    return answer

if __name__ == "__main__":
    col = setup_vector_database()
    index_hr_documents(col)
    
    test_queries = [
        "How many days of annual leave am I entitled to per year?",
        "Do I need manager approval before working from home?",
        "When is the appraisal cycle conducted and how is the increment decided?"
    ]
    
    for q in test_queries:
        answer_with_rag(col, q)
        
    print("\n" + "="*50)
    print("STEP 4: SIDE-BY-SIDE COMPARISON")
    comparison_query = "What is the policy for carrying forward unused leaves?"
    
    print(f"\nQUERY: {comparison_query}")
    
    print("\n--- OUTPUT WITHOUT RAG ---")
    print(generate_answer_without_retrieval(comparison_query))
    
    print("\n--- OUTPUT WITH RAG ---")
    answer_with_rag(col, comparison_query)

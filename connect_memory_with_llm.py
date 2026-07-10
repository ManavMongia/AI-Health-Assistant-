import os
from dotenv import load_dotenv

load_dotenv(override=True)

print("HF_TOKEN =", os.environ.get("HF_TOKEN"))

from langchain_huggingface import HuggingFaceEndpoint, ChatHuggingFace
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


HF_TOKEN = os.environ.get("HF_TOKEN")
HUGGINGFACE_REPO_ID = "Qwen/Qwen2.5-7B-Instruct"

def load_llm(huggingface_repo_id):
    endpoint = HuggingFaceEndpoint(
        repo_id=huggingface_repo_id,
        huggingfacehub_api_token=HF_TOKEN,
        temperature=0.5,
        max_new_tokens=512
    )
    return ChatHuggingFace(llm=endpoint)


DB_FAISS_PATH = "vectorstore/db_faiss"

CUSTOM_PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", """Use the pieces of information provided in the context to answer user's question.
If you dont know the answer, just say that you dont know, dont try to make up an answer.
Dont provide anything out of the given context.

Context: {context}"""),
    ("human", "{input}"),
])

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    DB_FAISS_PATH,
    embedding_model,
    allow_dangerous_deserialization=True
)

# Create QA Chain using modern LCEL approach
llm = load_llm(HUGGINGFACE_REPO_ID)
document_chain = create_stuff_documents_chain(llm, CUSTOM_PROMPT_TEMPLATE)
retrieval_chain = create_retrieval_chain(
    db.as_retriever(search_kwargs={"k": 3}),
    document_chain
)

while True:
    user_query = input("\nWrite Query Here (or type 'exit' to quit): ").strip()
    if user_query.lower() in ["exit", "quit", ""]:
        print("Goodbye!")
        break

    response = retrieval_chain.invoke({"input": user_query})

    print("\nRESULT:", response["answer"])
    print("\nSOURCE DOCUMENTS:")
    for i, doc in enumerate(response.get("context", []), 1):
        print(f"  [{i}] Page {doc.metadata.get('page', 'N/A')} — {doc.metadata.get('source', 'N/A')}")
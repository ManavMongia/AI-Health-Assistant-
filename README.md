#  MediBot - AI Health Assistant-

Project Overview - MediBot is an AI-powered medical chatbot that utilizes Retrieval-Augmented Generation (RAG) to provide reliable and context-aware responses to users' medical queries. Instead of relying solely on a Large Language Model (LLM), the system retrieves relevant information from a curated medical knowledge base before generating an answer.

The application processes medical documents, converts them into vector embeddings, stores them in a FAISS vector database, and retrieves the most relevant information whenever a user asks a question. The retrieved context is then passed to the LLM, ensuring more accurate and trustworthy responses while significantly reducing hallucinations.

The project demonstrates how modern retrieval techniques combined with generative AI can be used to build intelligent healthcare assistants.

Features - Retrieval-Augmented Generation (RAG) architecture
           Semantic document search using vector embeddings
           Context-aware responses using Mistral LLM
           PDF document ingestion and processing
           Fast similarity search with FAISS 
           Interactive Streamlit web interface
           Grounded responses based on trusted medical documents
           
Technologies Used - 
 Category               | Technology             

 Programming Language   | Python                 
 Framework              | LangChain              
 Large Language Model   | Mistral-7B-Instruct    
 Embedding Model        | HuggingFace Embeddings 
 Vector Database        | FAISS                  
 Frontend               | Streamlit              
 PDF Processing         | PyPDF                  
 Environment Management | Pipenv                 

Future Work -
Voice-based interaction
 Multilingual support
 Mobile application deployment
Medical image analysis integration
Integration with Electronic Health Records (EHR)
User authentication and chat history management

import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

# -----------------------------------------
# ENV
# -----------------------------------------
load_dotenv()

DATA_FOLDER = "Regulations1"
# Deliberately use a new location.  A Gemini-generated FAISS index cannot be
# mixed with OpenAI vectors because the vector dimensions and representations
# differ.  The existing "regulations_faiss_index" remains untouched.
VECTOR_DB_PATH = "regulations_faiss_openai_index"

# OpenAI permits batched embedding requests.  This controls the number of
# document chunks passed to FAISS at once; no Gemini free-tier sleep is needed.
BATCH_SIZE = 100

# -----------------------------------------
# LOAD PDFs
# -----------------------------------------
documents = []

for file in os.listdir(DATA_FOLDER):
    if file.lower().endswith(".pdf"):
        loader = PyPDFLoader(os.path.join(DATA_FOLDER, file))
        documents.extend(loader.load())

print(f"Loaded {len(documents)} pages from PDFs")

# -----------------------------------------
# SPLIT TEXT
# -----------------------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=150
)

chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} text chunks")

if not chunks:
    raise ValueError(f"No PDF text chunks were found in '{DATA_FOLDER}'. Check the folder and PDF files.")

# -----------------------------------------
# OPENAI EMBEDDINGS
# -----------------------------------------
openai_api_key = os.getenv("OPENAI_API_KEY")
if not openai_api_key:
    raise EnvironmentError(
        "OPENAI_API_KEY is missing. Add it to your .env file before running ingestion."
    )

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small",
    api_key=openai_api_key,
    chunk_size=BATCH_SIZE,
    max_retries=2,
    timeout=30,
)

# -----------------------------------------
# STORE IN A NEW OPENAI-EMBEDDED FAISS INDEX
# -----------------------------------------
vectorstore = None

for start in range(0, len(chunks), BATCH_SIZE):
    batch = chunks[start:start + BATCH_SIZE]

    if vectorstore is None:
        vectorstore = FAISS.from_documents(batch, embeddings)
    else:
        vectorstore.add_documents(batch)

    completed = min(start + len(batch), len(chunks))
    print(f"Embedded {completed} / {len(chunks)} chunks")

vectorstore.save_local(VECTOR_DB_PATH)

print(f"Federal regulation files successfully indexed at '{VECTOR_DB_PATH}'")

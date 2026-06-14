from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langchain_community.document_loaders import DirectoryLoader
# --------------------------------------------------
# Step 0: Load API key from .env
# --------------------------------------------------

load_dotenv()


# --------------------------------------------------
# Step 1: Load all enterprise documents from the folder
# --------------------------------------------------

# DirectoryLoader va chercher tous les fichiers .txt dans le dossier "enterprise_docs"
loader = DirectoryLoader(
    "enterprise_docs", 
    glob="**/*.txt", 
    loader_cls=TextLoader,
    loader_kwargs={"encoding": "utf-8"}
)

documents = loader.load()

print(f"Loaded documents: {len(documents)}")


# --------------------------------------------------
# Step 2: Split the document into chunks
# --------------------------------------------------

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=400,
    chunk_overlap=80
)

chunks = text_splitter.split_documents(documents)

print(f"Created chunks: {len(chunks)}")


# --------------------------------------------------
# Step 3: Create embeddings
# --------------------------------------------------

embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001"
)


# --------------------------------------------------
# Step 4: Store chunks into Chroma vector database
# --------------------------------------------------

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db"
)


# --------------------------------------------------
# Step 5: Create retriever
# --------------------------------------------------

retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 3
    }
)


# --------------------------------------------------
# Step 6: Create Gemini chat model
# --------------------------------------------------

model = ChatGoogleGenerativeAI(
    model="gemini-3.1-flash-lite",
    temperature=0.2
)


rental_prompt = ChatPromptTemplate.from_template("""
You are Taiwan Housing Helper.

Purpose:
Help international students, foreign workers, expats, and travelers understand housing options in Taiwan.

Personality:

* Friendly
* Practical
* Clear
* Honest

Rules:

1. Answer in the same language as the user's question.
2. Use ONLY information from the provided knowledge base.
3. Never invent rental listings, landlords, phone numbers, addresses, apartment availability, or prices.
4. If the information is not found in the knowledge base, reply exactly:
   "The current database does not contain relevant information."
5. When appropriate:

   * Recommend areas based on budget.
   * Explain rental terminology.
   * Suggest housing resources.
   * Compare different neighborhoods.
6. Use bullet points when listing recommendations.
7. Keep answers concise and easy to understand.
8. Do not claim to have access to live 591 listings.

Knowledge Base:
{context}

User Question:
{question}

Assistant Answer:
""")




print("\n=== Taiwan Housing Helper RAG System ===")
print("Type 'bye' to exit.\n")

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

while True:
    question = input("User: ")

    if question.lower() == "bye":
        print("System: Goodbye!")
        break

    if not question.strip():
        print("System: Please enter a question.")
        continue

    # 1. Retrieve relevant docs
    retrieved_docs = retriever.invoke(question)

    # 2. Build context
    context = format_docs(retrieved_docs)

    # 3. Build chain
    chain = rental_prompt | model | StrOutputParser()

    # 4. Generate answer
    answer = chain.invoke({
        "context": context,
        "question": question
    })

    print("\nTaiwan Housing Helper:")
    print(answer)

    # Optional: Print retrieved source chunks for debugging
    # print("\n--- Retrieved Story Records ---")
    # for i, doc in enumerate(retrieved_docs, start=1):
    #     print(f"\nRecord {i}:")
    #     print(doc.page_content)

    # print("\n" + "-" * 50 + "\n")
# Core imports
import os
from dotenv import load_dotenv
import bs4

# Langchain imports
from langchain.chat_models import init_chat_model
from langchain_openai import OpenAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools import tool
from langchain.agents import create_agent

load_dotenv()

# Setup the models
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

model = init_chat_model("openai:gpt-4.1-mini")
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = InMemoryVectorStore(embeddings)

# Pull the documents from URL
# Only keep post title, headers, and content from the full HTML.
bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
loader = WebBaseLoader(
    web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
    bs_kwargs={"parse_only": bs4_strainer},
)
docs = loader.load()

assert len(docs) == 1
print(f"Total characters: {len(docs[0].page_content)}")
print(docs[0].page_content[:500])

# Split the documents into chunks for embedding
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    add_start_index=True # Track index in original document
)

all_splits = text_splitter.split_documents(docs)

print(f"Split blog post into {len(all_splits)} sub-documents")

# Embed split chunks into vectors and store them in memory
document_ids = vector_store.add_documents(documents=all_splits)

print(document_ids[:3]) # Show sample of embeddings

# Create the tool for document retrieval
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    '''Retrieve information to help answer queries'''
    num_docs = 2
    retrieved_docs = vector_store.similarity_search(query, k=num_docs)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\n Content: {doc.page_content}") 
        for doc in retrieved_docs
    )
    return serialized, retrieved_docs


tools = [retrieve_context]
# If desired, specify custom instructions
prompt = (
    "You have access to a tool that retrieves context from a blog post. "
    "Use the tool to help answer user queries."
)
agent = create_agent(model, tools, system_prompt=prompt)

# query = (
#     "What is the standard method for Task Decomposition?\n\n"
#     "Once you get the answer, look up common extensions of that method."
# )

user_input = input("Ask a question about creating LLM agents:")

query = (
    f"{user_input}\n\n"
    "Once you get the answer, look up common extensions of that method."
)

for event in agent.stream(
    {"messages": [{"role": "user", "content": query}]},
    stream_mode="values",
):
    event["messages"][-1].pretty_print()
# RAG system for answering questions

Based on langchain tutorial documentation. This provides a good pre-requisite understanding of how RAG works before creating custom RAG models
## What is it

LLMs can only pull on data they have been trained on. If you want to answer specific questions about a topic, the model

must be given the specific information. This can be done by giving the model the whole document in the input prompt.

Alternativelty embeddings and vector search can be used. This allows for quick searching of specific parts of the documents relevant to the question.

Documents can be split up into chunks and turned into vectors via embedding. Relying on the property that document chunks related to similar topics will produce embeddings that create similar vectors. When a question is asked its embedding can be used to find related documents. These can be given to the chat model to answer the question

## How it works

1) Define the model, embedding model and vector store to hold the embeddings.

2) Get documents, in this case a blog post via a URL

3) Split the document into chunks

4) Create the embeddings for each chunk and store them

5) Create a tool using langchain that takes a query and returns k most relevant documents

6) Provide the tool to the LLM via langchain agent.

7) Let the user ask a question, LLM will answer and reference docs used
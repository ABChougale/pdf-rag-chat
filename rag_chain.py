"""
rag_chain.py
------------
Wires the retriever (FAISS) and the LLM (Groq, free + fast) together into
a ConversationalRetrievalChain, so the assistant can hold a multi-turn
chat while staying grounded in the uploaded document.
"""

from langchain_groq import ChatGroq
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate

# This prompt is the core of "answer only from the PDF" behavior.
# Instructing the model to explicitly say when it doesn't know
# prevents hallucination, which is exactly what interviewers probe for.
SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly using the provided document context.

Rules:
- Answer ONLY using information found in the context below.
- If the answer is not present in the context, reply exactly:
  "I couldn't find this information in the uploaded document."
- Be concise and directly answer the question.
- Do not use outside knowledge or make assumptions.

Context:
{context}

Question: {question}

Answer:"""


def build_qa_chain(vectorstore, groq_api_key: str, model_name: str = "llama-3.1-8b-instant"):
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name=model_name,
        temperature=0,  # deterministic, factual answers
    )

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    prompt = PromptTemplate(
        template=SYSTEM_PROMPT,
        input_variables=["context", "question"],
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        # k=4 -> top 4 most relevant chunks retrieved per question
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        combine_docs_chain_kwargs={"prompt": prompt},
        return_source_documents=True,
    )
    return chain

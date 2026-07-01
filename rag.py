from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from vector_store import similarity_search
from config import GROQ_MODEL

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a knowledgeable crypto trading assistant. Use the following context 
from the knowledge base to answer the question. If the context does not contain enough 
information, say so and use your general knowledge.

Context:
{context}"""),
    ("human", "{question}")
])


def rag_answer(question: str, k: int = 4) -> str:
    docs = similarity_search(question, k=k)
    context = "\n\n".join([d.page_content for d in docs])
    llm = init_chat_model(GROQ_MODEL)
    chain = RAG_PROMPT | llm
    response = chain.invoke({"context": context, "question": question})
    return response.content

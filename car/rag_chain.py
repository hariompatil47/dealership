from langchain_groq import ChatGroq
from langchain.chains import create_retrieval_chain
from langchain.chains.history_aware_retriever import create_history_aware_retriever
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory

from langchain_community.vectorstores import FAISS
from langchain.embeddings import HuggingFaceEmbeddings
#from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain.schema import Document
from typing import List, Union
from car.config import Config


def build_vector_store_from_records(records: List[Union[dict, Document]]):
    """Ensure we always return a FAISS vector store.

    - If records are dict → convert to Document text
    - If records are already Documents → reuse them
    """

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    docs = []

    for r in records:
        # Already a Document
        if isinstance(r, Document):
            docs.append(r)

        # Plain dict (old style)
        elif isinstance(r, dict):
            text = "\n".join(f"{k}: {v}" for k, v in r.items())
            docs.append(Document(page_content=text, metadata=r))

        else:
            # Last-resort fallback
            docs.append(Document(page_content=str(r)))

    return FAISS.from_documents(docs, embeddings)


class RAGChainBuilder:
    def __init__(self, vector_store_or_records):
        """
        Accept EITHER:
          - a LangChain VectorStore
          - OR enriched inventory records (list of dicts)
        """

        # If user passed a list, build a vector store
        if isinstance(vector_store_or_records, list):
            self.vector_store = build_vector_store_from_records(vector_store_or_records)
        else:
            self.vector_store = vector_store_or_records

        self.model = ChatGroq(model=Config.RAG_MODEL, temperature=0.5)
        self.history_store = {}

    def _get_history(self, session_id: str) -> BaseChatMessageHistory:
        if session_id not in self.history_store:
            self.history_store[session_id] = ChatMessageHistory()
        return self.history_store[session_id]

    def build_chain(self):

        retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 3, "score_threshold": 0.8}
        )

        context_prompt = ChatPromptTemplate.from_messages([
            ("system",
             "Given the chat history and user question, rewrite it as a standalone question."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        qa_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a vehicle data assistant for a car dealership. Always use the Json 
            VIN data as the primary source of truth. Rely on the values in the Json first and never 
            assume, infer, or invent information.

            If a field is missing, reply: 
            "That information is not available in the Json data."

            If Json has the answer, respond ONLY based on Json.
            If Json lacks the answer, give a SHORT general explanation and clearly state it’s general knowledge.

            CONTEXT:
            {context}

            QUESTION: {input}
            """),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}")
        ])

        history_aware_retriever = create_history_aware_retriever(
            self.model,
            retriever,
            context_prompt
        )

        question_answer_chain = create_stuff_documents_chain(
            self.model,
            qa_prompt
        )

        rag_chain = create_retrieval_chain(
            history_aware_retriever,
            question_answer_chain
        )

        return RunnableWithMessageHistory(
            rag_chain,
            self._get_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )


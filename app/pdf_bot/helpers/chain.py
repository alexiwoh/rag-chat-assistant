"""Modern LCEL-based Retrieval-Augmented Generation chain."""

from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever

from ..constants import PROMPT_TEMPLATE_PDF_QA


def format_documents_for_context(docs: List[Document]) -> str:
    """Format retrieved chunks with source/page headers for the LLM prompt."""
    sections: List[str] = []
    for doc in docs:
        source = doc.metadata.get("source", "unknown")
        page_num = doc.metadata.get("page_number")
        if page_num is None and doc.metadata.get("page") is not None:
            page_num = int(doc.metadata["page"]) + 1
        header = f"[Source: {source}, Page: {page_num}]" if page_num else f"[Source: {source}]"
        sections.append(f"{header}\n{doc.page_content}")
    return "\n\n---\n\n".join(sections)


class RAGChain:
    """
    Composable RAG chain built on LangChain Expression Language (LCEL).

    Retrieves relevant document chunks, formats them into the grounded QA prompt,
    invokes the LLM, and returns both the generated answer and source documents.
    """

    def __init__(
        self,
        llm: BaseLanguageModel,
        retriever: BaseRetriever,
        prompt: PromptTemplate = PROMPT_TEMPLATE_PDF_QA,
    ) -> None:
        self.retriever = retriever
        self.generation_chain = prompt | llm | StrOutputParser()

    def invoke(self, query: str) -> Dict[str, Any]:
        docs = self.retriever.invoke(query)
        context = format_documents_for_context(docs)
        answer = self.generation_chain.invoke({"context": context, "question": query})
        return {
            "result": answer.strip(),
            "source_documents": docs,
        }


def build_qa_chain(
    llm: BaseLanguageModel,
    retriever: BaseRetriever,
    prompt: PromptTemplate = PROMPT_TEMPLATE_PDF_QA,
) -> RAGChain:
    """Build a modern LCEL RAGChain using the provided LLM and retriever."""
    return RAGChain(llm=llm, retriever=retriever, prompt=prompt)

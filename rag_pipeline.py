import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain.agents import create_agent
from config import make_llm, make_embeddings, CHROMA_DIR


def build_index(pdf_path: str, api_key: str = None) -> Chroma:
    """Load a PDF, chunk it, embed it into ChromaDB."""
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True,
    )
    chunks = splitter.split_documents(docs)

    collection = "doc_" + os.path.basename(pdf_path).replace(".", "_").replace(" ", "_")
    store = Chroma(
        collection_name=collection,
        embedding_function=make_embeddings(api_key),
        persist_directory=CHROMA_DIR,
    )
    store.add_documents(chunks)
    return store


def rag_answer(question: str, pdf_path: str, api_key: str = None) -> str:
    """
    Agentic RAG:
    1. Build index from PDF.
    2. Give the agent a retrieve tool and a web fallback tool.
    3. Agent decides which to call.
    4. Return cited answer.
    """
    store = build_index(pdf_path, api_key)
    llm = make_llm(api_key)

    @tool
    def retrieve_from_pdf(query: str) -> str:
        """Retrieve relevant passages from the uploaded PDF document."""
        hits = store.similarity_search(query, k=4)
        if not hits:
            return "No relevant content found in the document."
        out = ""
        for doc in hits:
            page = doc.metadata.get("page", "?")
            out += f"[PDF page {page + 1}]: {doc.page_content}\n\n"
        return out.strip()

    @tool
    def web_search(query: str) -> str:
        """Search the web for information not found in the uploaded document."""
        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=os.environ.get("TAVILY_API_KEY", ""))
            res = client.search(query=query, max_results=3)
            results = res.get("results", [])
            if not results:
                return "No web results found."
            out = ""
            for r in results:
                out += f"[Web: {r['url']}]: {r.get('content', '')[:600]}\n\n"
            return out.strip()
        except Exception as e:
            return f"Web search failed: {e}"

    system_prompt = (
        "You are a research assistant with two tools:\n"
        "1. retrieve_from_pdf: Search the uploaded PDF document.\n"
        "2. web_search: Search the web for recent or missing information.\n\n"
        "Rules:\n"
        "- Always try retrieve_from_pdf first.\n"
        "- If the document does not contain enough information, use web_search.\n"
        "- Cite page numbers for PDF content and URLs for web content.\n"
        "- Never guess. Say so if you cannot find the answer.\n"
        "- Do not add a disclaimer yourself; one is added automatically."
    )

    agent = create_agent(llm, [retrieve_from_pdf, web_search],
                         system_prompt=system_prompt)

    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    last = result["messages"][-1]
    content = last.content
    if isinstance(content, list):
        content = "".join(
            b.get("text", "") if isinstance(b, dict) else str(b)
            for b in content
        )
    return content
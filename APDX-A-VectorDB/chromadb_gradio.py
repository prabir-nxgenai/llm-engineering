import os
import uuid
import gradio as gr

from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.documents import Document

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =============================================================================
# 1) Vector DB + Embeddings Setup
# =============================================================================

# Embedding model served by Ollama locally.
# This object is used by LangChain to convert text chunks into vectors.
embedding = OllamaEmbeddings(model="nomic-embed-text")

# Directory where Chroma will persist its database files (vectors + metadata).
persist_dir = "/home/prabir/dgx-book/APDX-1-VectorDB/chroma_data"
os.makedirs(persist_dir, exist_ok=True)


# Instantiate Chroma with persist_directory. If the
# DB doesn't exist yet, Chroma will create it when you first add documents.

db = Chroma(
    persist_directory=persist_dir,
    embedding_function=embedding,  # "embedding_function" is the embedder used at query/add time
)

# Chunking strategy:
# - chunk_size=500 chars: reasonably small for embedding quality / retrieval
# - overlap=100 chars: keeps continuity so answers don't miss boundary context
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)


# =============================================================================
# 2) Helper: Safe conversion for page ranges
# =============================================================================
def _normalize_page_range(page_start, page_end, total_pages):
    """
    Convert page_start/page_end from Gradio Number inputs into safe integers.
    - Enforces 1-based pages from UI
    - Clamps to [1, total_pages]
    - Makes end inclusive in the UI, but slicing uses end-exclusive
    """
    # Gradio Number can come in as float; convert carefully.
    ps = int(page_start) if page_start is not None else 1
    pe = int(page_end) if page_end is not None else total_pages

    # Clamp
    ps = max(1, min(ps, total_pages))
    pe = max(1, min(pe, total_pages))

    # Ensure start <= end
    if ps > pe:
        ps, pe = pe, ps

    # Convert to Python slice indices:
    # - user sees pages [ps..pe] inclusive
    # - Python slice is [ps-1 : pe]
    return ps - 1, pe


# =============================================================================
# 3) Search
# =============================================================================
def search_chroma(query: str) -> str:
    """
    Semantic/vector search with relevance scores.
    Uses embeddings to find nearest neighbors in Chroma.
    """
    query = (query or "").strip()
    if not query:
        return "Please enter a query."

    # similarity_search_with_score returns: List[Tuple[Document, float]]
    # NOTE: score meaning depends on Chroma distance metric; lower is often "closer/better"
    results = db.similarity_search_with_score(query, k=3)

    if not results:
        return "No results found."

    blocks = []
    for doc, score in results:
        blocks.append(
            f"{doc.page_content}\n"
            f"(score: {score})\n"
            f"(metadata: {doc.metadata})"
        )

    return "\n\n---\n\n".join(blocks)


# =============================================================================
# 4) Add a manual text document (no temp file needed)
# =============================================================================
def add_text_document(text: str, metadata_tag: str) -> str:
    """
    Add user-provided text into the vector store:
      - Wrap text into a Document
      - Split into chunks
      - Add metadata (source/tag/id) to each chunk
      - Store chunks in Chroma
    """
    text = (text or "").strip()
    metadata_tag = (metadata_tag or "").strip()

    if not text:
        return "No text provided."

    # Create a LangChain Document directly (instead of writing to temp file).
    docs = [Document(page_content=text, metadata={"source": "manual_text"})]

    chunks = splitter.split_documents(docs)

    # A single UUID per "upload" lets you delete the whole logical doc later.
    uid = str(uuid.uuid4())
    for c in chunks:
        c.metadata.update({"tag": metadata_tag, "id": uid})

    db.add_documents(chunks)

    # Build a user-friendly summary.
    preview = "\n---\n".join(
        c.page_content[:300] + ("..." if len(c.page_content) > 300 else "")
        for c in chunks[:3]
    )

    return (
        f"Text added with ID: {uid}\n"
        f"Tag: {metadata_tag}\n"
        f"Chunks created: {len(chunks)}\n"
        f"Preview:\n{preview}"
    )


# =============================================================================
# 5) Add uploaded files (PDF/TXT)
# =============================================================================
def add_uploaded_files(files, page_start, page_end, metadata_tag: str) -> str:
    """
    For each uploaded file:
      - Load content
      - If PDF: slice selected pages
      - Split into chunks
      - Assign metadata (source file name + tag + shared id)
      - Add to Chroma
    """
    metadata_tag = (metadata_tag or "").strip()
    if not files:
        return "No files uploaded."

    messages = []

    for file in files:
        try:
            # Gradio File objects have .name pointing to the temp path on disk.
            path = file.name

            # Load PDF or TXT
            if path.lower().endswith(".pdf"):
                loader = PyPDFLoader(path)
                docs = loader.load()  # one Document per page (typically)

                if not docs:
                    messages.append(f"'{path}': PDF loaded but produced no pages.")
                    continue

                start_idx, end_idx = _normalize_page_range(page_start, page_end, total_pages=len(docs))
                docs = docs[start_idx:end_idx]

            else:
                loader = TextLoader(path)
                docs = loader.load()

            # Split into chunks
            chunks = splitter.split_documents(docs)

            # Tag chunks with a shared UUID so you can delete them as a group later
            uid = str(uuid.uuid4())
            for c in chunks:
                c.metadata.update({"source": path, "tag": metadata_tag, "id": uid})

            db.add_documents(chunks)

            preview = "\n---\n".join(
                c.page_content[:300] + ("..." if len(c.page_content) > 300 else "")
                for c in chunks[:3]
            )

            messages.append(
                f"File '{os.path.basename(path)}' added with ID: {uid}\n"
                f"Tag: {metadata_tag}\n"
                f"Chunks created: {len(chunks)}\n"
                f"Preview:\n{preview}"
            )

        except Exception as e:
            messages.append(f"Failed to process '{file.name}': {e}")

    return "\n\n".join(messages)


# =============================================================================
# 6) Delete operations
# =============================================================================
def delete_database(confirm_text: str) -> str:
    """
    Deletes ALL vectors + metadata, then recreates an empty collection.
    WARNING: irreversible unless you have backups.
    Requires the user to type DELETE to prevent accidental clicks.
    """
    if (confirm_text or "").strip() != "DELETE":
        return "Not deleted. Type DELETE in the confirmation box to confirm."

    try:
        # reset_collection() deletes and recreates the collection, so `db` stays usable.
        db.reset_collection()
        return "All documents deleted. The database is now empty."
    except Exception as e:
        return f"Error deleting database: {e}"


def delete_by_id(doc_id: str) -> str:
    """
    Delete all chunks where metadata['id'] == doc_id.
    This removes the entire logical document (all chunks) that were added together.
    """
    doc_id = (doc_id or "").strip()
    if not doc_id:
        return "Please provide a document ID."

    try:
        db._collection.delete(where={"id": doc_id})
        return f"Deleted document(s) with ID '{doc_id}'."
    except Exception as e:
        return f"Error deleting by ID: {e}"


def delete_by_tag(tag: str) -> str:
    """
    Delete all chunks where metadata['tag'] == tag.
    Useful for bulk cleanup by category.
    """
    tag = (tag or "").strip()
    if not tag:
        return "Please provide a tag."

    try:
        db._collection.delete(where={"tag": tag})
        return f"Deleted document(s) with tag '{tag}'."
    except Exception as e:
        return f"Error deleting by tag: {e}"


# =============================================================================
# 7) Listing operations (search)
# =============================================================================
def list_all_documents() -> str:
    """
    Retrieve stored documents directly from Chroma.

    WARNING:
    - Chroma stores chunks, so you're listing chunks, not original whole files.
    - Use `limit` carefully if your DB is large.
    """
    try:
        data = db._collection.get(include=["documents", "metadatas"], limit=200)

        docs = data.get("documents", [])
        metas = data.get("metadatas", [])

        if not docs:
            return "No documents found."

        lines = []
        for text, meta in zip(docs, metas):
            lines.append(f"{text}\n(metadata: {meta})")

        return "\n\n".join(lines)

    except Exception as e:
        return f"Error listing documents: {e}"


def list_by_tag(tag: str) -> str:
    """
    List chunks that match a given metadata tag.
    Uses Chroma's metadata filtering, not similarity search.
    """
    tag = (tag or "").strip()
    if not tag:
        return "Please provide a tag."

    try:
        data = db._collection.get(
            where={"tag": tag},
            include=["documents", "metadatas"],
            limit=200,
        )

        docs = data.get("documents", [])
        metas = data.get("metadatas", [])

        if not docs:
            return f"No documents found with tag '{tag}'."

        return "\n\n".join(f"{t}\n(metadata: {m})" for t, m in zip(docs, metas))

    except Exception as e:
        return f"Error listing by tag: {e}"


# =============================================================================
# 8) Gradio UI
# =============================================================================
with gr.Blocks(title="ChromaDB UI") as demo:
    gr.Markdown(
        
        "# ChromaDB UI\n"
    )
    with gr.Tab("Search"):
        query_input = gr.Textbox(label="Enter your query")
        search_output = gr.Textbox(label="Search Results", lines=10)
        gr.Button("Search").click(search_chroma, inputs=query_input, outputs=search_output)

    with gr.Tab("Add Text"):
        add_input = gr.Textbox(label="Type text to add ......", lines=6)
        add_meta = gr.Textbox(label="Metadata tag")
        add_output = gr.Textbox(label="Status", lines=10)
        gr.Button("Add Text to Database").click(add_text_document, inputs=[add_input, add_meta], outputs=add_output)

    with gr.Tab("Upload Files (PDF or TXT)"):
        file_input = gr.File(file_types=[".pdf", ".txt"], label="Upload one or more files", file_count="multiple")
        range_start = gr.Number(label="Start Page (PDF)", value=1)
        range_end = gr.Number(label="End Page (PDF)", value=5)
        file_meta = gr.Textbox(label="Metadata tag for all files")
        file_output = gr.Textbox(label="Upload Status", lines=12)
        gr.Button("Add Files to Database").click(
            add_uploaded_files,
            inputs=[file_input, range_start, range_end, file_meta],
            outputs=file_output
        )

    with gr.Tab("Delete by ID"):
        delete_id_input = gr.Textbox(label="Enter Document ID to Delete")
        delete_id_output = gr.Textbox(label="Status")
        gr.Button("Delete by ID").click(delete_by_id, inputs=delete_id_input, outputs=delete_id_output)

    with gr.Tab("List All"):
        list_output = gr.Textbox(label="All Stored Chunks with Metadata", lines=20)
        gr.Button("List All Documents").click(list_all_documents, outputs=list_output)

    with gr.Tab("List by Tag"):
        tag_input = gr.Textbox(label="Enter Tag to List Documents")
        tag_output = gr.Textbox(label="Documents Matching Tag", lines=15)
        gr.Button("List Documents by Tag").click(list_by_tag, inputs=tag_input, outputs=tag_output)

    with gr.Tab("Delete by Tag"):
        del_tag_input = gr.Textbox(label="Enter Tag to Delete Documents")
        del_tag_output = gr.Textbox(label="Delete Status")
        gr.Button("Delete Documents by Tag").click(delete_by_tag, inputs=del_tag_input, outputs=del_tag_output)

    with gr.Tab("Delete Database"):
        gr.Markdown("**Warning:** this permanently deletes ALL stored documents.")
        confirm_input = gr.Textbox(label="Type DELETE to confirm")
        db_output = gr.Textbox(label="Status")
        gr.Button("Delete Entire Database", variant="stop").click(
            delete_database, inputs=confirm_input, outputs=db_output
        )

demo.launch(share=True)

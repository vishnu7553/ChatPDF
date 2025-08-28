import streamlit as st
import os
import tempfile
import json
from rag_library import Embedder # Assuming rag_library.py is in the same directory
import ollama # For the generative LLM part

# --- Configuration ---
EMBEDDINGS_DIR = "EMBEDDINGS" # Directory to store embedding files
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_GENERATIVE_MODEL = "llama3.2:1b" # Using llama3 as it's typically more stable.
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K = 3

# Ensure the embeddings directory exists
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)

# --- Initialize Embedder in Session State ---
# Embedder is initialized without loading files; loading is now explicit.
if 'embedder' not in st.session_state:
    try:
        st.session_state.embedder = Embedder(
            ollama_embedding_model=DEFAULT_EMBEDDING_MODEL,
            chunk_size=DEFAULT_CHUNK_SIZE,
            chunk_overlap=DEFAULT_CHUNK_OVERLAP,
            knowledge_base_directory=EMBEDDINGS_DIR
        )
        # Initialize an empty list for currently loaded files
        st.session_state.current_loaded_files = []
        st.info("Embedder initialized. Please load files from the sidebar to query.")
    except Exception as e:
        st.error(f"Failed to initialize Embedder: {e}")
        st.session_state.embedder = None

# --- Streamlit UI ---
st.set_page_config(page_title="Ollama RAG Chatbot", layout="wide")
st.title("📚 Ollama RAG Chatbot")

st.markdown("""
Chat with your PDF's. Upload documents, then select which ones you want to query from the sidebar.
""")

# --- Helper function to refresh available files ---
def refresh_available_files():
    if st.session_state.embedder:
        st.session_state.available_files = st.session_state.embedder.get_available_embedding_files()
    else:
        st.session_state.available_files = []
    return st.session_state.available_files

# Ensure available_files list is in session state
if 'available_files' not in st.session_state:
    refresh_available_files()

# Sidebar for configuration and knowledge base management
with st.sidebar:
    st.header("⚙️ Configuration")
    embedding_model = st.text_input("Embedding Model", DEFAULT_EMBEDDING_MODEL, help="Model used to convert text to vectors (e.g., nomic-embed-text)")
    generative_model = st.text_input("Generative LLM", DEFAULT_GENERATIVE_MODEL, help="Model used to generate answers (e.g., llama3, mistral)")
    
    st.subheader("Chunking Settings")
    chunk_size = st.number_input("Chunk Size (characters)", min_value=100, max_value=2000, value=DEFAULT_CHUNK_SIZE, step=50, help="Max length of text segments for embedding.")
    chunk_overlap = st.number_input("Chunk Overlap (characters)", min_value=0, max_value=chunk_size - 1, value=DEFAULT_CHUNK_OVERLAP, step=10, help="Shared characters between consecutive chunks for context.")

    st.subheader("Retrieval Settings")
    top_k = st.slider("Top K Retrieved Chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K, help="Number of most relevant chunks to retrieve for context.")

    # Re-initialize embedder if settings change
    if (st.session_state.embedder and
        (st.session_state.embedder.ollama_embedding_model != embedding_model or
         st.session_state.embedder.chunk_size != chunk_size or
         st.session_state.embedder.chunk_overlap != chunk_overlap)):
        try:
            st.session_state.embedder = Embedder(
                ollama_embedding_model=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                knowledge_base_directory=EMBEDDINGS_DIR
            )
            # Re-load currently selected files if settings change and embedder re-initializes
            if st.session_state.current_loaded_files:
                st.session_state.embedder.load_selected_embeddings(st.session_state.current_loaded_files)
                st.warning("Embedder re-initialized with new settings and reloaded currently selected files.")
            else:
                st.warning("Embedder re-initialized with new settings.")
            
            # Refresh available files list as well
            refresh_available_files()

        except Exception as e:
            st.error(f"Failed to re-initialize Embedder: {e}")
            st.session_state.embedder = None

    st.markdown("---")
    st.header("🗂️ Manage Knowledge Base")

    # Display available files and allow selection
    selected_files = st.multiselect(
        "Select files to load:",
        options=st.session_state.available_files,
        default=st.session_state.current_loaded_files, # Default to currently loaded ones
        key="file_selector", # Added a key to ensure consistent behavior
        help="Choose which embedding files to include in your active knowledge base."
    )

    # Use a unique key for the button to avoid re-running multiselect logic
    if st.button("Load Selected Files", key="load_button"):
        if st.session_state.embedder:
            with st.spinner("Loading selected embedding files..."):
                try:
                    st.session_state.embedder.load_selected_embeddings(selected_files)
                    st.session_state.current_loaded_files = selected_files # Update state
                    st.success(f"Loaded {len(st.session_state.embedder.documents)} chunks from {len(selected_files)} files.")
                except Exception as e:
                    st.error(f"Error loading files: {e}")
        else:
            st.error("Embedder not initialized. Please fix configuration errors.")
    
    # Logic to automatically clear if all files are deselected without pressing button
    # This ensures an empty knowledge base if user deselects everything
    if not selected_files and st.session_state.current_loaded_files:
        if st.session_state.embedder:
            st.session_state.embedder.load_selected_embeddings([]) # Load empty list
            st.session_state.current_loaded_files = []
            st.info("Knowledge base cleared as no files are selected.")


st.divider()

# --- PDF Upload Section ---
st.header("Upload New PDFs")
uploaded_file = st.file_uploader("Choose a PDF file to process", type="pdf", key="pdf_uploader")

if uploaded_file and st.session_state.embedder:
    if st.button("Process & Add to Files", key="process_pdf_button"):
        with st.spinner(f"Processing '{uploaded_file.name}' and generating embeddings..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name

                output_json_filename = os.path.basename(uploaded_file.name).replace('.pdf', '.json')
                
                st.session_state.embedder.process_pdf_embed_and_save(
                    pdf_path=tmp_file_path,
                    output_json_filename=output_json_filename
                )
                st.success(f"Successfully processed '{uploaded_file.name}'! Embeddings saved to '{EMBEDDINGS_DIR}/{output_json_filename}'.")
                os.remove(tmp_file_path) # Clean up temporary file
                
                # IMPORTANT: Refresh the available files list in the sidebar after adding a new file
                refresh_available_files()
                st.rerun() # Trigger a rerun to update the multiselect options immediately
                

            except Exception as e:
                st.error(f"Error processing PDF: {e}")
                if 'tmp_file_path' in locals() and os.path.exists(tmp_file_path):
                    os.remove(tmp_file_path)

st.divider()

# --- RAG Query Section ---
st.header("Ask a Question to Your Loaded Knowledge Base")

# Only enable query if documents are loaded
if st.session_state.embedder and st.session_state.embedder.documents:
    user_query = st.text_area("Your Question:", placeholder="e.g., What is Retrieval Augmented Generation?", key="user_query_input")

    if st.button("Get Answer", key="get_answer_button"):
        if not user_query.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Retrieving relevant information and generating answer..."):
                try:
                    # 1. Retrieve relevant chunks
                    retrieved_chunks = st.session_state.embedder.retrieve_top_k(user_query, k=top_k)

                    if not retrieved_chunks:
                        st.warning("No relevant information found in your currently loaded knowledge base.")
                        st.stop()

                    # 2. Prepare context for the Generative LLM
                    context = "\n\n".join([chunk['text'] for chunk in retrieved_chunks])
                    
                    # 3. Formulate the prompt for the Generative LLM
                    llm_prompt = f"""
You are an expert AI assistant dedicated to providing comprehensive and complete answers based *only* on the provided context.
Always start your answer with the phrase: "According to the information available in the give PDF file(s)..."
Elaborate sufficiently to fully address the user's question, drawing all relevant details from the context.
Do not invent information or use external knowledge.
If the answer cannot be found comprehensively within the context, state clearly: "According to the information that I found from the provided PDF file(s), I cannot provide a complete answer to this question."

Context:
{context}

User Question:
{user_query}

Complete Answer:
"""

                    # 4. Generate answer using Ollama's generative model
                    try:
                        # Unload generative model immediately after use as well, to free VRAM
                        ollama_response = ollama.generate(model=generative_model, prompt=llm_prompt, stream=False, options={'keep_alive': '0s'})
                        generated_answer = ollama_response['response'].strip()

                        st.subheader("💡 Generated Answer:")
                        st.write(generated_answer)

                        st.subheader("Relevant Sources:")
                        for i, chunk in enumerate(retrieved_chunks):
                            st.markdown(f"**Chunk {i+1}** (Similarity: {chunk['similarity_score']:.3f})")
                            st.markdown(f"**Source:** {chunk['metadata']['source_file']}, **Page:** {chunk['metadata']['page_number']}")
                            with st.expander("View Retrieved Text"):
                                st.text(chunk['text'])
                            st.markdown("---")

                    except ollama.ResponseError:
                        st.error(f"Generative LLM '{generative_model}' failed to load or respond. Please check Ollama server and ensure model is pulled and you have enough VRAM/RAM: `ollama pull {generative_model}`. (Error loading model)")
                        st.stop()
                    except Exception as e:
                        st.error(f"An unexpected error occurred during LLM generation: {e}")

                except ollama.ResponseError as e:
                    st.error(f"Ollama Generative LLM error: {e}. Ensure '{generative_model}' is running and available.")
                except Exception as e:
                    st.error(f"An unexpected error occurred during RAG process: {e}")
else:
    st.info("No documents are currently loaded. Please upload new PDFs or select existing embedding files from the sidebar to begin querying.")

st.divider()
st.caption(f"Knowledge Base Directory: `{EMBEDDINGS_DIR}` | Loaded Chunks: {len(st.session_state.embedder.documents) if st.session_state.embedder else 0}")

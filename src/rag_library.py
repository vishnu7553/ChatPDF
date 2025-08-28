import fitz # PyMuPDF for PDF handling
import ollama
import json
import os
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List, Dict, Optional, Tuple

class Embedder:
    """
    A class to manage document processing, embedding generation using Ollama,
    and retrieval for Retrieval Augmented Generation (RAG) systems.
    It now supports managing a knowledge base composed of multiple embedding files,
    with explicit control over which files are loaded.
    """

    def __init__(
        self,
        ollama_embedding_model: str = "nomic-embed-text",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        separators: Optional[List[str]] = None,
        knowledge_base_directory: Optional[str] = None
    ):
        """
        Initializes the Embedder with an Ollama embedding model and text splitting configuration.
        Does NOT automatically load embeddings; this is now done explicitly via UI selection.

        Args:
            ollama_embedding_model (str): The name of the Ollama model to use for embeddings.
            chunk_size (int): The target maximum number of characters for each chunk.
            chunk_overlap (int): The number of characters to overlap between consecutive chunks.
            separators (List[str], optional): A list of delimiters for RecursiveCharacterTextSplitter.
                                              Defaults to common paragraph, line, and sentence breaks.
            knowledge_base_directory (str, optional): The directory where embedding JSON files are stored.
        """
        self.ollama_embedding_model = ollama_embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize Ollama client
        try:
            self.client = ollama.Client()
            self._check_ollama_model()
            print(f"Ollama client initialized with model: '{self.ollama_embedding_model}'")
        except Exception as e:
            print(f"Error initializing Ollama client or checking model: {e}")
            print("Please ensure Ollama is running and the specified model is pulled.")
            self.client = None

        # Initialize RecursiveCharacterTextSplitter
        if separators is None:
            separators = ["\n\n", "\n", ". ", "? ", "! ", " "]
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=separators
        )
        print(f"Text splitter initialized with chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}")

        self.documents: List[Dict] = []  # Stores ALL currently loaded chunks
        self.next_id = 0 # To assign unique IDs for newly processed chunks

        self.knowledge_base_directory = knowledge_base_directory
        if self.knowledge_base_directory and not os.path.exists(self.knowledge_base_directory):
            os.makedirs(self.knowledge_base_directory, exist_ok=True)
            print(f"Created knowledge base directory: {self.knowledge_base_directory}")


    def _check_ollama_model(self):
        """Internal method to verify if the specified Ollama model is available."""
        if not self.client:
            raise ConnectionError("Ollama client not initialized. Cannot check model.")
        try:
            self.client.list()
            model_info = self.client.show(self.ollama_embedding_model)
            if not model_info:
                raise ValueError(f"Ollama model '{self.ollama_embedding_model}' not found. Please pull it first.")
        except ollama.ResponseError as e:
            raise ConnectionError(f"Ollama server error when checking model: {e}. Is Ollama running?")
        except Exception as e:
            raise Exception(f"An unexpected error occurred while checking Ollama model: {e}")

    def _get_embedding(self, text: str) -> List[float]:
        """
        Helper method to generate a vector embedding for a given text using Ollama.
        The embedding model is unloaded immediately after use (keep_alive=0).
        """
        if not self.client:
            raise ConnectionError("Ollama client not initialized. Cannot generate embeddings.")
        if not text.strip():
            return [0.0] * 768

        try:
            # Added options={'keep_alive': '0s'} to unload immediately
            response = self.client.embeddings(model=self.ollama_embedding_model, prompt=text, options={'keep_alive': '0s'})
            return response['embedding']
        except ollama.ResponseError as e:
            raise ollama.ResponseError(f"Ollama embedding error: {e}. "
                                        "Is Ollama server running and model '{self.ollama_embedding_model}' pulled?")
        except Exception as e:
            raise Exception(f"An unexpected error occurred during embedding generation: {e}")

    def get_available_embedding_files(self) -> List[str]:
        """
        Scans the knowledge base directory and returns a list of available embedding JSON filenames.
        """
        if not self.knowledge_base_directory or not os.path.exists(self.knowledge_base_directory):
            return []
        
        files = [f for f in os.listdir(self.knowledge_base_directory) if f.endswith(".json")]
        return sorted(files)

    def load_selected_embeddings(self, selected_filenames: List[str]) -> None:
        """
        Loads only the specified embedding JSON files from the knowledge base directory
        into the in-memory self.documents list.
        Clears existing in-memory documents before loading new ones.
        """
        self.documents = []
        self.next_id = 0    
        
        if not self.knowledge_base_directory or not os.path.exists(self.knowledge_base_directory):
            print(f"Knowledge base directory '{self.knowledge_base_directory}' not found. Cannot load files.")
            return

        print(f"Loading {len(selected_filenames)} selected files from '{self.knowledge_base_directory}'...")
        loaded_count = 0
        max_id_seen = -1

        for filename in selected_filenames:
            file_path = os.path.join(self.knowledge_base_directory, filename)
            try:
                chunks_from_file = self._load_single_embedding_file(file_path)
                for chunk in chunks_from_file:
                    if "id" in chunk and isinstance(chunk["id"], int):
                        max_id_seen = max(max_id_seen, chunk["id"])
                    self.documents.append(chunk)
                loaded_count += len(chunks_from_file)
            except Exception as e:
                print(f"Warning: Could not load embeddings from '{file_path}': {e}. Skipping this file.")
        
        if self.documents:
            self.next_id = max_id_seen + 1
        else:
            self.next_id = 0

        print(f"Loaded {loaded_count} chunks into memory.")

    def _load_single_embedding_file(self, file_path: str) -> List[Dict]:
        """
        Loads embedded documents from a single JSON file and returns the list.
        Does NOT update self.documents directly.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Embedding file not found at '{file_path}'")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                loaded_data = json.load(f)
            return loaded_data
        except json.JSONDecodeError as e:
            raise ValueError(f"Error decoding JSON from '{file_path}': {e}. File might be corrupted.")
        except Exception as e:
            raise Exception(f"An unexpected error occurred while loading embeddings from '{file_path}': {e}")

    def _save_specific_chunks_to_file(self, file_path: str, chunks_to_save: List[Dict]) -> None:
        """
        Saves a given list of embedded documents to a specified JSON file.
        """
        try:
            os.makedirs(os.path.dirname(file_path), exist_ok=True)
            with open(file_path, 'w', encoding='utf-8') as f:
                serializable_chunks = []
                for doc_entry in chunks_to_save:
                    entry_copy = doc_entry.copy()
                    if isinstance(entry_copy.get("embedding"), np.ndarray):
                        entry_copy["embedding"] = entry_copy["embedding"].tolist()
                    serializable_chunks.append(entry_copy)
                json.dump(serializable_chunks, f, indent=4, ensure_ascii=False)
            print(f"Specific chunks successfully saved to '{file_path}'.")
        except Exception as e:
            raise Exception(f"Error saving chunks to '{file_path}': {e}")

    def process_pdf_embed_and_save(
        self,
        pdf_path: str,
        output_json_filename: str
    ) -> None:
        """
        Takes a PDF, extracts text, chunks it using RecursiveCharacterTextSplitter,
        generates embeddings for each chunk, and saves them to a unique JSON file
        in the knowledge base directory.
        This function no longer reloads the entire knowledge base; that's handled by the UI.

        Args:
            pdf_path (str): The path to the input PDF file.
            output_json_filename (str): The name of the JSON file to save the chunks for this PDF (e.g., "my_doc.json").
        """
        if not self.client:
            print("Error: Ollama client not initialized. Cannot proceed.")
            return
        if not self.knowledge_base_directory:
            print("Error: Knowledge base directory not set during Embedder initialization. Cannot save files.")
            return
        
        target_output_path = os.path.join(self.knowledge_base_directory, output_json_filename)

        print(f"\n--- Starting processing for PDF: '{pdf_path}' ---")
        if not os.path.exists(pdf_path):
            print(f"Error: PDF file not found at '{pdf_path}'")
            return

        page_documents: List[Document] = []
        chunks_for_this_pdf: List[Dict] = []

        try:
            print(f"Extracting text from '{pdf_path}' and preparing page-level documents...")
            document = fitz.open(pdf_path)
            for page_num in range(len(document)):
                page = document.load_page(page_num)
                page_text = page.get_text()
                if page_text.strip():
                    page_documents.append(
                        Document(
                            page_content=page_text,
                            metadata={
                                "page_number": page_num + 1,
                                "source_file": os.path.basename(pdf_path)
                            }
                        )
                    )
            document.close()
            print(f"Extracted {len(page_documents)} pages with content.")

            if not page_documents:
                print(f"Warning: No readable content found in '{pdf_path}'. No embeddings will be generated.")
                return

            print("Chunking page documents using RecursiveCharacterTextSplitter...")
            chunked_documents: List[Document] = self.text_splitter.split_documents(page_documents)
            print(f"Generated {len(chunked_documents)} intelligent chunks.")

            print(f"Generating embeddings for {len(chunked_documents)} chunks for this PDF...")
            newly_embedded_chunks_count = 0
            
            current_pdf_chunk_id = 0 
            for chunk_doc in chunked_documents:
                try:
                    embedding = self._get_embedding(chunk_doc.page_content)
                    
                    chunks_for_this_pdf.append({
                        "id": current_pdf_chunk_id,
                        "text": chunk_doc.page_content,
                        "embedding": embedding,
                        "metadata": chunk_doc.metadata
                    })
                    current_pdf_chunk_id += 1
                    newly_embedded_chunks_count += 1
                    if newly_embedded_chunks_count % 20 == 0:
                        print(f"  Embedded {newly_embedded_chunks_count}/{len(chunked_documents)} chunks.")

                except Exception as e:
                    print(f"Error embedding chunk (Page: {chunk_doc.metadata.get('page_number', 'N/A')}, Source: {chunk_doc.metadata.get('source_file', 'N/A')}): {e}. Skipping.")
            
            print(f"Successfully embedded {newly_embedded_chunks_count} new chunks for '{os.path.basename(pdf_path)}'.")

            print(f"Saving {len(chunks_for_this_pdf)} chunks to '{target_output_path}'...")
            self._save_specific_chunks_to_file(target_output_path, chunks_for_this_pdf)
            
            # No automatic full reload here. Streamlit app will handle refreshing selection.

            print(f"--- Finished processing '{pdf_path}'. ---")

        except fitz.FileDataError as e:
            print(f"Error: Could not open or read PDF file '{pdf_path}'. It might be corrupted or encrypted: {e}")
        except Exception as e:
            print(f"An unexpected error occurred during PDF processing for '{pdf_path}': {e}")
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        Calculates the cosine similarity between two vectors.
        """
        a = np.array(vec1)
        b = np.array(vec2)
        dot_product = np.dot(a, b)
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)

        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot_product / (norm_a * norm_b)

    def retrieve_top_k(self, query: str, k: int = 5) -> List[Dict]:
        """
        Retrieves the top-k most semantically similar document chunks for a given query.
        """
        if not self.documents:
            print("No documents loaded for retrieval. Please process a PDF or load embeddings first.")
            return []
        if not self.client:
            print("Ollama client not initialized. Cannot retrieve.")
            return []

        try:
            query_embedding = self._get_embedding(query)
        except Exception as e:
            print(f"Error generating embedding for query: {e}. Cannot perform retrieval.")
            return []

        similarities: List[Tuple[float, Dict]] = []

        for doc_chunk in self.documents:
            if "embedding" in doc_chunk and doc_chunk["embedding"]:
                if isinstance(doc_chunk["embedding"], (list, np.ndarray)):
                    similarity = self._cosine_similarity(query_embedding, doc_chunk["embedding"])
                    similarities.append((similarity, doc_chunk))
                else:
                    print(f"Warning: Embedding for chunk ID {doc_chunk.get('id', 'unknown')} is not a list/array. Skipping.")
            else:
                print(f"Warning: Document chunk ID {doc_chunk.get('id', 'unknown')} has no embedding. Skipping.")

        similarities.sort(key=lambda x: x[0], reverse=True)

        results = []
        for score, doc_chunk in similarities[:k]:
            result_chunk = doc_chunk.copy()
            result_chunk["similarity_score"] = score
            result_chunk.pop("embedding", None)
            results.append(result_chunk)

        return results

.PHONY: all setup run clean install-ollama-models create-embeddings-dir

# Define variables
VENV_DIR := .venv
PYTHON := $(VENV_DIR)/bin/python3
PIP := $(VENV_DIR)/bin/pip
REQUIREMENTS_FILE := requirements.txt
EMBEDDING_MODEL := nomic-embed-text
GENERATIVE_MODEL := llama3 # Using llama3 for general stability
EMBEDDINGS_DIR := EMBEDDINGS

all: run

setup: $(VENV_DIR) install-deps install-ollama-models create-embeddings-dir
	@echo "✨ Project setup complete! Use 'make run' to start the application."

$(VENV_DIR):
	@echo "Creating virtual environment..."
	python3 -m venv $(VENV_DIR)
	@echo "Virtual environment created at $(VENV_DIR)"

install-deps: $(VENV_DIR)
	@echo "Installing Python dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r $(REQUIREMENTS_FILE)
	@echo "Python dependencies installed."

install-ollama-models:
	@echo "Pulling Ollama models: $(EMBEDDING_MODEL) and $(GENERATIVE_MODEL)..."
	@echo "This might take a while if models are not already downloaded."
	ollama pull $(EMBEDDING_MODEL) || true # Use || true to prevent make from failing if pull command errors
	ollama pull $(GENERATIVE_MODEL) || true # Use || true to prevent make from failing if pull command errors
	@echo "Ollama models pulled."

create-embeddings-dir:
	@echo "Ensuring EMBEDDINGS directory exists..."
	mkdir -p $(EMBEDDINGS_DIR)
	@echo "Directory $(EMBEDDINGS_DIR) ensured."

run: $(VENV_DIR) install-deps install-ollama-models create-embeddings-dir
	@echo "Starting Streamlit application..."
	$(PYTHON) -m streamlit run streamlit_app.py

clean:
	@echo "Cleaning up virtual environment and __pycache__ files..."
	rm -rf $(VENV_DIR)
	find . -type d -name "__pycache__" -exec rm -rf {} +
	@echo "Cleanup complete. Does NOT remove $(EMBEDDINGS_DIR) or its contents."
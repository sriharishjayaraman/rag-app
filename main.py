import os
import sys
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_community.vectorstores import Chroma
from langchain.chains import RetrievalQA

# Global vector store
vectorstore = None
qa_chain = None

MODEL_NAME = "mistral"  # Change this if you have a different model


def load_document(file_path: str):
    """Load a document (PDF or TXT) and add to vector store."""
    global vectorstore, qa_chain

    if not os.path.exists(file_path):
        print(f"Error: File '{file_path}' not found.")
        return False

    # Load based on file type
    if file_path.endswith('.pdf'):
        loader = PyPDFLoader(file_path)
    elif file_path.endswith('.txt'):
        loader = TextLoader(file_path)
    else:
        print("Error: Only .pdf and .txt files are supported.")
        return False

    print(f"Loading '{file_path}'...")
    documents = loader.load()

    # Split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks.")

    # Create/update vector store with Ollama embeddings
    embeddings = OllamaEmbeddings(model=MODEL_NAME)

    if vectorstore is None:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory="./chroma_db"
        )
    else:
        vectorstore.add_documents(chunks)

    # Create QA chain with Ollama LLM
    llm = Ollama(model=MODEL_NAME, temperature=0)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
    )

    print(f"Successfully loaded '{os.path.basename(file_path)}'!")
    return True


def ask_question(question: str):
    """Ask a question about the loaded documents."""
    if qa_chain is None:
        print("No documents loaded. Use 'load <file_path>' first.")
        return

    print("\nThinking...")
    response = qa_chain.invoke({"query": question})
    print(f"\nAnswer: {response['result']}\n")


def main():
    global vectorstore, qa_chain

    print("=" * 50)
    print("Simple RAG App - Terminal Version (Ollama)")
    print("=" * 50)
    print(f"Using model: {MODEL_NAME}")

    # Try to load existing vector store
    if os.path.exists("./chroma_db"):
        print("Loading existing vector store...")
        embeddings = OllamaEmbeddings(model=MODEL_NAME)
        vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embeddings
        )
        llm = Ollama(model=MODEL_NAME, temperature=0)
        qa_chain = RetrievalQA.from_chain_type(
            llm=llm,
            chain_type="stuff",
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3})
        )
        print("Ready! Previous documents are available.")

    print("\nCommands:")
    print("  load <file_path>  - Load a PDF or TXT file")
    print("  ask <question>    - Ask a question")
    print("  clear             - Clear all loaded documents")
    print("  quit              - Exit the app")
    print("-" * 50)

    while True:
        try:
            user_input = input("\n> ").strip()

            if not user_input:
                continue

            if user_input.lower() == 'quit':
                print("Goodbye!")
                break

            elif user_input.lower() == 'clear':
                if os.path.exists("./chroma_db"):
                    import shutil
                    shutil.rmtree("./chroma_db")
                vectorstore = None
                qa_chain = None
                print("Cleared all documents.")

            elif user_input.lower().startswith('load '):
                file_path = user_input[5:].strip()
                load_document(file_path)

            elif user_input.lower().startswith('ask '):
                question = user_input[4:].strip()
                ask_question(question)

            else:
                # Treat as a question if documents are loaded
                if qa_chain:
                    ask_question(user_input)
                else:
                    print("Unknown command. Use 'load', 'ask', 'clear', or 'quit'.")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


if __name__ == "__main__":
    main()

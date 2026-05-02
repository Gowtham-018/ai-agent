import os
from pathlib import Path
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from config.settings import GOOGLE_API_KEY

class FAISSRetriever:
    """
    FAISS-based retriever for PDF documents with persistent storage.
    """

    def __init__(self, pdf_directory: str = "data/pdfs", persist_directory: str = "data/faiss_index"):
        """
        Initialize the FAISS retriever.

        Args:
            pdf_directory: Directory containing PDF files
            persist_directory: Directory to store/load FAISS index
        """
        self.pdf_directory = Path(pdf_directory)
        self.persist_directory = Path(persist_directory)
        self.embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=GOOGLE_API_KEY
        )
        self.vectorstore = None
        self.retriever = None

    def load_documents(self):
        """
        Load PDF documents from the specified directory.

        Returns:
            List of loaded documents
        """
        if not self.pdf_directory.exists():
            print(f"PDF directory {self.pdf_directory} does not exist")
            return []

        try:
            loader = PyPDFDirectoryLoader(str(self.pdf_directory))
            documents = loader.load()
            print(f"Loaded {len(documents)} documents from {self.pdf_directory}")
            return documents
        except Exception as e:
            print(f"Error loading documents: {e}")
            return []

    def split_documents(self, documents, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Split documents into chunks.

        Args:
            documents: List of documents to split
            chunk_size: Size of each chunk
            chunk_overlap: Overlap between chunks

        Returns:
            List of document chunks
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", " ", ""]
        )

        splits = text_splitter.split_documents(documents)
        print(f"Split into {len(splits)} chunks")
        return splits

    def create_vectorstore(self, documents):
        """
        Create FAISS vectorstore from documents.

        Args:
            documents: List of document chunks

        Returns:
            FAISS vectorstore
        """
        if not documents:
            raise ValueError("No documents provided for vectorstore creation")

        vectorstore = FAISS.from_documents(documents, self.embeddings)
        print("Created FAISS vectorstore")
        return vectorstore

    def save_vectorstore(self):
        """Save the vectorstore to disk."""
        if self.vectorstore:
            self.persist_directory.mkdir(parents=True, exist_ok=True)
            self.vectorstore.save_local(str(self.persist_directory))
            print(f"Saved vectorstore to {self.persist_directory}")
        else:
            print("No vectorstore to save")

    def load_vectorstore(self):
        """
        Load existing vectorstore from disk.

        Returns:
            True if loaded successfully, False otherwise
        """
        if self.persist_directory.exists():
            try:
                self.vectorstore = FAISS.load_local(
                    str(self.persist_directory),
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                print(f"Loaded existing vectorstore from {self.persist_directory}")
                return True
            except Exception as e:
                print(f"Error loading vectorstore: {e}")
                return False
        return False

    def initialize_retriever(self):
        """
        Initialize or load the retriever with improved error handling.

        Returns:
            Retriever object or None if initialization fails
        """
        try:
            # Try to load existing vectorstore
            if not self.load_vectorstore():
                # Create new vectorstore if loading failed
                print("Creating new vectorstore...")
                documents = self.load_documents()

                if not documents:
                    print("No documents found. Creating minimal vectorstore for testing.")
                    # Create minimal vectorstore with a placeholder document
                    placeholder_text = "This is a placeholder document. No PDF documents were found in the data/pdfs directory. Please add PDF files to enable RAG functionality."
                    from langchain_core.documents import Document
                    documents = [Document(page_content=placeholder_text, metadata={"source": "placeholder"})]

                splits = self.split_documents(documents)
                self.vectorstore = self.create_vectorstore(splits)
                self.save_vectorstore()

            # Create retriever with error handling
            if self.vectorstore:
                self.retriever = self.vectorstore.as_retriever(
                    search_kwargs={"k": 3}  # Return top 3 similar documents
                )
                print("Retriever initialized successfully")
                return self.retriever
            else:
                print("Failed to create vectorstore")
                return None

        except Exception as e:
            print(f"Error initializing retriever: {e}")
            # Try to create a minimal fallback retriever
            try:
                print("Attempting to create fallback retriever...")
                placeholder_text = f"RAG system error: {str(e)}. Please check your configuration and document files."
                from langchain_core.documents import Document
                fallback_docs = [Document(page_content=placeholder_text, metadata={"source": "error_fallback"})]
                self.vectorstore = FAISS.from_documents(fallback_docs, self.embeddings)
                self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 1})
                return self.retriever
            except Exception as fallback_error:
                print(f"Fallback retriever creation also failed: {fallback_error}")
                return None

    def invoke(self, query: str):
        """
        Invoke the retriever with error handling.

        Args:
            query: Search query

        Returns:
            List of relevant documents or empty list on error
        """
        if not self.retriever:
            print("Retriever not initialized")
            return []

        try:
            results = self.retriever.invoke(query)
            return results if results else []
        except Exception as e:
            print(f"Error invoking retriever: {e}")
            return []

    def invoke(self, query: str):
        """
        Retrieve relevant documents for a query.

        Args:
            query: Search query

        Returns:
            List of relevant documents
        """
        if not self.retriever:
            self.initialize_retriever()

        return self.retriever.invoke(query)

    def update_index(self):
        """
        Update the index with new documents.

        This will reload all PDFs and recreate the index.
        """
        print("Updating index...")
        documents = self.load_documents()
        if documents:
            splits = self.split_documents(documents)
            self.vectorstore = self.create_vectorstore(splits)
            self.save_vectorstore()
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": 3})
            print("Index updated successfully")
        else:
            print("No documents found for index update")

# Global retriever instance
retriever_instance = None

def get_retriever():
    """
    Get or create the global retriever instance.

    Returns:
        FAISSRetriever instance
    """
    global retriever_instance
    if retriever_instance is None:
        retriever_instance = FAISSRetriever()
    return retriever_instance

def initialize_retriever():
    """
    Initialize the retriever and return it.

    Returns:
        Retriever object ready for use
    """
    retriever = get_retriever()
    return retriever.initialize_retriever()

# For direct use
if __name__ == "__main__":
    # Test the retriever
    try:
        retriever = initialize_retriever()
        print("Retriever initialized successfully")

        # Test search
        test_query = "What is machine learning?"
        results = retriever.invoke(test_query)
        print(f"Search results for '{test_query}':")
        for i, doc in enumerate(results, 1):
            print(f"\n--- Document {i} ---")
            print(doc.page_content[:200] + "...")

    except Exception as e:
        print(f"Error: {e}")
        print("Make sure you have PDFs in the data/pdfs directory and GOOGLE_API_KEY is set")
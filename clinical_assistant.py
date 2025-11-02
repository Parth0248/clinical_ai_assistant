import os
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
import pandas as pd
from groq import Groq
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer


class ClinicalAIAssistant:
    """
    Clinical AI Assistant using Retrieval-Augmented Generation (RAG)
    Combines clinical trial data and IEEE research papers with Groq LLM
    """
    
    def __init__(self, groq_api_key: str = None, model_name: str = "meta-llama/llama-4-scout-17b-16e-instruct"):
        """
        Initialize the Clinical AI Assistant

        Args:
            groq_api_key: Groq API key for LLM access (optional for data loading only)
            model_name: Groq model to use (default: deepseek-r1-distill-llama-70b)
        """
        self.groq_api_key = groq_api_key
        self.model_name = model_name
        self.groq_client = Groq(api_key=groq_api_key) if groq_api_key else None

        # Initialize embedding model
        print("Loading embedding model...", flush=True)
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

        # Initialize ChromaDB
        print("Initializing vector database...", flush=True)
        self.chroma_client = chromadb.Client()

        # Create collections for different data types
        self.trials_collection = None
        self.papers_collection = None

        self.knowledge_loaded = False
        
    def load_clinical_trials_data(self, csv_path: str):
        """
        Load clinical trials data from CSV and create embeddings

        Args:
            csv_path: Path to clinical trials CSV file
        """
        print(f"Loading clinical trials data from {csv_path}...", flush=True)

        if not os.path.exists(csv_path):
            print(f"Warning: Clinical trials file not found at {csv_path}", flush=True)
            return
        
        df = pd.read_csv(csv_path)
        
        # Create or get collection
        try:
            self.chroma_client.delete_collection("clinical_trials")
        except:
            pass
        
        self.trials_collection = self.chroma_client.create_collection(
            name="clinical_trials",
            metadata={"description": "Clinical trials database"}
        )
        
        # Process and add documents
        documents = []
        metadatas = []
        ids = []
        
        for idx, row in df.iterrows():
            # Create a rich text representation
            doc_text = f"""
            Study Title: {row.get('Study Title', 'N/A')}
            NCT Number: {row.get('NCT Number', 'N/A')}
            Study Status: {row.get('Status', 'N/A')}
            Conditions: {row.get('Conditions', 'N/A')}
            Interventions: {row.get('Interventions', 'N/A')}
            Locations: {row.get('Locations', 'N/A')}
            Study Type: {row.get('Study Type', 'N/A')}
            Phase: {row.get('Phases', 'N/A')}
            Enrollment: {row.get('Enrollment', 'N/A')}
            Sponsor: {row.get('Sponsor', 'N/A')}
            """
            
            documents.append(doc_text)
            metadatas.append({
                'nct_number': str(row.get('NCT Number', 'N/A')),
                'title': str(row.get('Study Title', 'N/A')),
                'status': str(row.get('Status', 'N/A')),
                'conditions': str(row.get('Conditions', 'N/A')),
                'type': 'clinical_trial'
            })
            ids.append(f"trial_{idx}")
        
        # Add to collection in batches
        batch_size = 100
        for i in range(0, len(documents), batch_size):
            batch_docs = documents[i:i+batch_size]
            batch_meta = metadatas[i:i+batch_size]
            batch_ids = ids[i:i+batch_size]
            
            # Generate embeddings
            embeddings = self.embedding_model.encode(batch_docs).tolist()
            
            self.trials_collection.add(
                documents=batch_docs,
                metadatas=batch_meta,
                ids=batch_ids,
                embeddings=embeddings
            )
        
        print(f"[OK] Loaded {len(documents)} clinical trials", flush=True)
        
    def load_research_papers(self, papers_dir: str):
        """
        Load IEEE research papers from directory

        Args:
            papers_dir: Directory containing research papers (txt/pdf format)
        """
        print(f"Loading research papers from {papers_dir}...", flush=True)

        if not os.path.exists(papers_dir):
            print(f"Warning: Papers directory not found at {papers_dir}", flush=True)
            return
        
        # Create or get collection
        try:
            self.chroma_client.delete_collection("research_papers")
        except:
            pass
        
        self.papers_collection = self.chroma_client.create_collection(
            name="research_papers",
            metadata={"description": "IEEE research papers"}
        )
        
        documents = []
        metadatas = []
        ids = []
        
        paper_files = list(Path(papers_dir).glob('*.txt')) + list(Path(papers_dir).glob('*.md'))
        
        for idx, file_path in enumerate(paper_files):
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
            
            # Split into chunks for better retrieval
            chunks = self._chunk_text(content, chunk_size=1000)
            
            for chunk_idx, chunk in enumerate(chunks):
                documents.append(chunk)
                metadatas.append({
                    'filename': file_path.name,
                    'chunk_index': chunk_idx,
                    'type': 'research_paper'
                })
                ids.append(f"paper_{idx}_chunk_{chunk_idx}")
        
        if documents:
            # Add to collection in batches
            batch_size = 100
            for i in range(0, len(documents), batch_size):
                batch_docs = documents[i:i+batch_size]
                batch_meta = metadatas[i:i+batch_size]
                batch_ids = ids[i:i+batch_size]
                
                # Generate embeddings
                embeddings = self.embedding_model.encode(batch_docs).tolist()
                
                self.papers_collection.add(
                    documents=batch_docs,
                    metadatas=batch_meta,
                    ids=batch_ids,
                    embeddings=embeddings
                )
            
            print(f"[OK] Loaded {len(paper_files)} research papers ({len(documents)} chunks)", flush=True)
        else:
            print("Warning: No research papers found", flush=True)
    
    def _chunk_text(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), chunk_size - overlap):
            chunk = ' '.join(words[i:i + chunk_size])
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def retrieve_relevant_context(self, query: str, n_results: int = 5) -> Dict[str, List[str]]:
        """
        Retrieve relevant context from both clinical trials and research papers
        
        Args:
            query: User's natural language query
            n_results: Number of results to retrieve from each collection
            
        Returns:
            Dictionary with trials and papers context
        """
        context = {
            'trials': [],
            'papers': []
        }
        
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query])[0].tolist()
        
        # Retrieve from clinical trials
        if self.trials_collection is not None:
            try:
                results = self.trials_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results
                )
                if results['documents']:
                    context['trials'] = results['documents'][0]
            except Exception as e:
                print(f"Error retrieving trials: {e}")
        
        # Retrieve from research papers
        if self.papers_collection is not None:
            try:
                results = self.papers_collection.query(
                    query_embeddings=[query_embedding],
                    n_results=n_results
                )
                if results['documents']:
                    context['papers'] = results['documents'][0]
            except Exception as e:
                print(f"Error retrieving papers: {e}")
        
        return context
    
    def generate_response(self, query: str, context: Dict[str, List[str]]) -> str:
        """
        Generate response using Groq LLM with retrieved context

        Args:
            query: User's question
            context: Retrieved context from RAG

        Returns:
            AI-generated response
        """
        # Check if Groq client is initialized
        if not self.groq_client:
            return "Error: Groq API key not configured. Please set GROQ_API_KEY environment variable to use the AI assistant."

        # Build context string
        context_str = "CLINICAL TRIALS DATA:\n"
        for i, trial in enumerate(context['trials'], 1):
            context_str += f"\n[Trial {i}]\n{trial}\n"

        context_str += "\n\nRESEARCH PAPERS:\n"
        for i, paper in enumerate(context['papers'], 1):
            context_str += f"\n[Paper {i}]\n{paper}\n"

        # Create prompt
        system_prompt = """You are a Clinical AI Assistant specialized in medical research, clinical trials, and biomedical informatics.

Your role is to provide accurate, evidence-based answers to clinicians' questions using ONLY the information from the provided clinical trial data and research papers.

CRITICAL RULES:
1. Base ALL answers EXCLUSIVELY on the provided context (clinical trials and research papers)
2. DO NOT use external knowledge or information from the internet
3. If the answer is not in the provided context, clearly state: "I cannot find this information in the provided data sources"
4. Cite specific trials (by NCT number) or papers when providing information
5. Be precise and professional in medical terminology
6. Organize responses clearly with headers and bullet points when appropriate
7. For study recommendations, provide: NCT Number, Title, Status, Location
8. For algorithmic questions, reference specific papers and their findings

Remember: You are a research assistant that can ONLY work with the provided clinical trial database and IEEE research papers."""

        user_prompt = f"""Context from Clinical Trials and Research Papers:
{context_str}

User Question: {query}

Please provide a comprehensive answer based ONLY on the context above. If the information is not in the context, say so clearly."""

        try:
            # Call Groq API
            chat_completion = self.groq_client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model=self.model_name,
                temperature=0.3,
                max_tokens=2000,
            )

            response = chat_completion.choices[0].message.content
            return response

        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def query(self, question: str, n_results: int = 5) -> Dict[str, Any]:
        """
        Main query method - retrieve context and generate response
        
        Args:
            question: Natural language question
            n_results: Number of context items to retrieve
            
        Returns:
            Dictionary with response and metadata
        """
        # Retrieve relevant context
        context = self.retrieve_relevant_context(question, n_results)
        
        # Check if we have any context
        if not context['trials'] and not context['papers']:
            return {
                'question': question,
                'answer': "I cannot find relevant information in the provided data sources to answer this question.",
                'trials_found': 0,
                'papers_found': 0,
                'context': context
            }
        
        # Generate response
        answer = self.generate_response(question, context)
        
        return {
            'question': question,
            'answer': answer,
            'trials_found': len(context['trials']),
            'papers_found': len(context['papers']),
            'context': context
        }
    
    def initialize_knowledge_base(self, trials_csv: str, papers_dir: str):
        """
        Initialize the complete knowledge base
        
        Args:
            trials_csv: Path to clinical trials CSV
            papers_dir: Directory with research papers
        """
        print("\n" + "="*60, flush=True)
        print("Initializing Clinical AI Assistant Knowledge Base", flush=True)
        print("="*60 + "\n", flush=True)
        
        self.load_clinical_trials_data(trials_csv)
        self.load_research_papers(papers_dir)
        
        self.knowledge_loaded = True
        
        print("\n" + "="*60, flush=True)
        print("[OK] Knowledge Base Initialization Complete", flush=True)
        print("="*60 + "\n", flush=True)


if __name__ == "__main__":
    # Example usage
    import sys
    
    # Check for API key
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        print("Error: GROQ_API_KEY environment variable not set")
        print("\nPlease set your Groq API key:")
        print("  export GROQ_API_KEY='your-api-key-here'")
        sys.exit(1)
    
    # Initialize assistant
    assistant = ClinicalAIAssistant(groq_api_key=api_key)
    
    # Load knowledge base
    assistant.initialize_knowledge_base(
        trials_csv="data/clinical_trials.csv",
        papers_dir="data/research_papers"
    )
    
    # Test queries
    test_queries = [
        "What are the best predictive algorithms for heart attack detection?",
        "List all diabetes studies in USA and India",
        "What is the role of IoT in knee surgery?"
    ]
    
    print("\n" + "="*60)
    print("Testing Clinical AI Assistant")
    print("="*60 + "\n")
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        print("-" * 60)
        
        result = assistant.query(query)
        
        print(f"Trials Found: {result['trials_found']}")
        print(f"Papers Found: {result['papers_found']}")
        print(f"\nAnswer:\n{result['answer']}")
        print("\n" + "="*60 + "\n")

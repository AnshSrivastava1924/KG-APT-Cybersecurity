from typing import List, Dict, Any, Set, Tuple
import requests
from pinecone import Pinecone
import json
import time
from sentence_transformers import SentenceTransformer
from collections import defaultdict
import spacy
from spacy.tokens import Doc
from spacy.language import Language

class EnhancedRAGQuerySystem:
    def __init__(self, pinecone_api_key: str, index_name: str, ollama_url: str = "http://localhost:11434"):
        self.pc = Pinecone(api_key=pinecone_api_key)
        self.index = self.pc.Index(index_name)
        self.embedding_model = SentenceTransformer('all-mpnet-base-v2')
        self.ollama_url = ollama_url.rstrip('/')
        
        # Load spaCy model for NLP tasks
        self.nlp = spacy.load("en_core_web_sm")
        
        # Constants
        self.SIMILARITY_CUTOFF = 0.6
        self.WORD_SIMILARITY_CUTOFF = 0.4
        self.MAX_MATCHES = 5
        self.WORD_MATCH_BONUS = 20
        
        # Important POS tags to keep
        self.IMPORTANT_POS = {'NOUN', 'PROPN', 'VERB', 'ADJ'}
        
        # Important NER labels for cybersecurity
        self.IMPORTANT_NER = {'ORG', 'PRODUCT', 'GPE', 'PERSON'}
        
        # Load custom cybersecurity terms
        self.cyber_terms = self.load_cyber_terms()

    def load_cyber_terms(self) -> Set[str]:
        """Load cybersecurity-specific terms"""
        # This could be expanded to load from a file
        return {
            'malware', 'ransomware', 'phishing', 'exploit', 'vulnerability',
            'backdoor', 'botnet', 'trojan', 'worm', 'payload', 'ddos',
            'apt', 'threat', 'attack', 'compromise', 'breach', 'lateral',
            'movement', 'exfiltration', 'c2', 'command', 'control', 'tactics', 'pegasus', 'NSO', 'implements', 'uses'
        }

    def process_text(self, text: str) -> Tuple[List[str], Dict[str, Any]]:
        """
        Process text using spaCy for POS tagging and NER
        Returns important words and their metadata
        """
        doc: Doc = self.nlp(text.lower())
        
        important_words = []
        word_metadata = {}
        
        for token in doc:
            # Skip stop words and punctuation
            if token.is_stop or token.is_punct:
                continue
                
            # Check if word is important based on multiple criteria
            is_important = (
                token.pos_ in self.IMPORTANT_POS or
                token.ent_type_ in self.IMPORTANT_NER or
                token.text in self.cyber_terms or
                len(token.text) > 2  # Avoid very short words
            )
            
            if is_important:
                important_words.append(token.text)
                word_metadata[token.text] = {
                    'pos': token.pos_,
                    'ent_type': token.ent_type_ if token.ent_type_ else None,
                    'is_cyber_term': token.text in self.cyber_terms
                }
        
        return important_words, word_metadata

    def generate_embedding(self, text: str) -> List[float]:
        try:
            text = ' '.join(text.split())
            embedding = self.embedding_model.encode(text)
            return embedding.tolist()
        except Exception as e:
            print(f"Error generating embeddings: {e}")
            return []

    def query_pinecone(self, query_embedding: List[float], original_query: str) -> List[Dict[str, Any]]:
        try:
            # Process query using NLP
            important_words, word_metadata = self.process_text(original_query)
            
            # Generate word-level queries only for important words
            word_queries = []
            for word in important_words:
                word_embedding = self.generate_embedding(word)
                word_queries.append({
                    'vector': word_embedding,
                    'filter': {
                        'embedding_type': {'$eq': 'word'},
                        'word': {'$eq': word.lower()}
                    },
                    'metadata': word_metadata[word]  # Store NLP metadata
                })
            
            # Query for full text match
            full_results = self.index.query(
                vector=query_embedding,
                top_k=self.MAX_MATCHES,
                include_metadata=True
            )
            
            # Query for each important word separately
            word_matches = []
            for query in word_queries:
                word_result = self.index.query(
                    vector=query['vector'],
                    filter=query['filter'],
                    top_k=self.WORD_MATCH_BONUS,
                    include_metadata=True
                )
                # Add NLP metadata to matches
                for match in word_result.matches:
                    match.metadata['nlp_info'] = query['metadata']
                word_matches.extend(word_result.matches)
            
            # Combine and process matches
            all_matches = full_results.matches + word_matches
            
            # Group by node_id to combine full and word matches
            matches_by_node = defaultdict(lambda: {'full_match': None, 'word_matches': []})
            
            for match in all_matches:
                node_id = match.metadata.get('node_id')
                if not node_id:
                    continue
                    
                if match.metadata.get('embedding_type') == 'word':
                    if match.score >= self.WORD_SIMILARITY_CUTOFF:
                        matches_by_node[node_id]['word_matches'].append(match)
                else:
                    if match.score >= self.SIMILARITY_CUTOFF:
                        if (matches_by_node[node_id]['full_match'] is None or
                            match.score > matches_by_node[node_id]['full_match'].score):
                            matches_by_node[node_id]['full_match'] = match

            # Prepare final matches with enhanced scoring
            final_matches = []
            for node_id, matches in matches_by_node.items():
                if matches['full_match'] or matches['word_matches']:
                    base_match = matches['full_match'] or matches['word_matches'][0]
                    
                    # Enhanced metadata with NLP information
                    combined_metadata = base_match.metadata.copy()
                    word_matches_info = []
                    
                    for word_match in matches['word_matches']:
                        word_info = {
                            'word': word_match.metadata.get('word', ''),
                            'position': word_match.metadata.get('word_position', 0),
                            'score': word_match.score,
                            'nlp_info': word_match.metadata.get('nlp_info', {})
                        }
                        word_matches_info.append(word_info)
                    
                    combined_metadata['matching_words'] = word_matches_info
                    
                    # Enhanced scoring based on NLP features
                    base_score = matches['full_match'].score if matches['full_match'] else 0
                    word_match_scores = []
                    
                    for word_match in matches['word_matches']:
                        word_score = word_match.score
                        nlp_info = word_match.metadata.get('nlp_info', {})
                        
                        # Boost scores based on NLP features
                        if nlp_info.get('is_cyber_term'):
                            word_score *= 1.2  # 20% boost for cyber terms
                        if nlp_info.get('ent_type') in self.IMPORTANT_NER:
                            word_score *= 1.15  # 15% boost for important entities
                        if nlp_info.get('pos') in {'PROPN', 'NOUN'}:
                            word_score *= 1.1  # 10% boost for nouns
                            
                        word_match_scores.append(word_score)
                    
                    word_match_bonus = (sum(word_match_scores) / len(word_match_scores)) if word_match_scores else 0
                    combined_score = base_score + (word_match_bonus * 0.5)
                    
                    base_match.metadata = combined_metadata
                    base_match.score = combined_score
                    final_matches.append(base_match)
            
            # Sort by combined score and return top matches
            final_matches.sort(key=lambda x: x.score, reverse=True)
            return final_matches[:self.MAX_MATCHES]
            
        except Exception as e:
            print(f"Error querying Pinecone: {e}")
            return []

    def format_context(self, matches: List[Dict[str, Any]]) -> str:
        context_parts = []
        
        for i, match in enumerate(matches, 1):
            metadata = match.metadata
            if not metadata:
                continue

            context_part = f"Document {i} (Similarity: {match.score:.4f}):\n"
            
            # Primary node information
            if metadata.get('name'):
                context_part += f"Name: {metadata['name']}\n"
            if metadata.get('custom_id'):
                context_part += f"ID: {metadata['custom_id']}\n"
            if metadata.get('labels'):
                context_part += f"Type: {', '.join(metadata['labels'])}\n"
            if metadata.get('description'):
                context_part += f"Description: {metadata['description']}\n"
                
            # Enhanced word-level match information with NLP context
            if metadata.get('matching_words'):
                # Group matches by their NLP characteristics
                grouped_matches = defaultdict(list)
                for word_info in metadata['matching_words']:
                    nlp_info = word_info.get('nlp_info', {})
                    if nlp_info.get('is_cyber_term'):
                        grouped_matches['cyber_terms'].append(word_info)
                    elif nlp_info.get('ent_type') in self.IMPORTANT_NER:
                        grouped_matches['entities'].append(word_info)
                    else:
                        grouped_matches['other'].append(word_info)
                
                # Display grouped matches
                if grouped_matches['cyber_terms']:
                    terms = [f"{w['word']} ({w['score']:.4f})" for w in grouped_matches['cyber_terms']]
                    context_part += f"Matching cyber terms: {', '.join(terms)}\n"
                
                if grouped_matches['entities']:
                    entities = [f"{w['word']} ({w['score']:.4f})" for w in grouped_matches['entities']]
                    context_part += f"Matching entities: {', '.join(entities)}\n"
                
                if grouped_matches['other']:
                    others = [f"{w['word']} ({w['score']:.4f})" for w in grouped_matches['other']]
                    context_part += f"Other matches: {', '.join(others)}\n"

            # Relationship information
            if metadata.get('relationship_types'):
                context_part += f"Relationships: {', '.join(metadata['relationship_types'])}\n"
            if metadata.get('connected_node_names'):
                context_part += f"Connected to: {', '.join(metadata['connected_node_names'])}\n"

            # Tactical context
            if metadata.get('tactic_names'):
                context_part += f"Related Tactics: {', '.join(metadata['tactic_names'])}\n"
            if metadata.get('tactic_ids'):
                context_part += f"Tactic IDs: {', '.join(metadata['tactic_ids'])}\n"

            context_parts.append(context_part)
            
        return "\n\n".join(context_parts)

    def query_llama(self, prompt: str, context: str) -> str:
        try:
            # Enhanced system prompt with NLP context awareness
            system_prompt = """You are a cybersecurity threat intelligence analyst specializing in APT groups and their tactics. 
            Analyze the provided context carefully and answer questions accurately. 
            Pay special attention to:
            - Matched cybersecurity terms and their relevance
            - Identified entities (organizations, tools, locations)
            - Specific technical terms and their relationships
            Focus on the relationships between entities and their tactical significance.
            If you find exact matches between query terms and words/phrases in the context, prioritize that information.
            If the context doesn't contain enough information to answer confidently, acknowledge the limitations."""
            
            full_prompt = f"""System: {system_prompt}

Context:
{context}

Question: {prompt}

Please provide a detailed analysis based on the above context, taking into account the identified technical terms, entities, and their relationships."""

            response = requests.post(
                f"{self.ollama_url}/api/generate",
                headers={'Content-Type': 'application/json'},
                json={
                    "model": "llama3.1:latest",
                    "prompt": full_prompt,
                    "temperature": 0.7,
                    "stream": False
                },
                timeout=60
            )
            
            if response.status_code != 200:
                return f"Error: Ollama API returned {response.status_code}"
            
            return response.json().get("response", "No response generated")
            
        except Exception as e:
            return f"Error: {str(e)}"

    def process_query(self, user_query: str) -> Dict[str, Any]:
        # Process query with NLP
        important_words, word_metadata = self.process_text(user_query)
        
        # Generate embedding for processed query
        processed_query = " ".join(important_words)
        query_embedding = self.generate_embedding(processed_query)
        
        if not query_embedding:
            return {"error": "Failed to generate query embedding"}
            
        matches = self.query_pinecone(query_embedding, user_query)
        if not matches:
            return {"error": "No relevant matches found"}
            
        context = self.format_context(matches)
        response = self.query_llama(user_query, context)
        
        return {
            "answer": response,
            "context": context,
            "num_matches": len(matches),
            "processed_query": {
                "original": user_query,
                "processed": processed_query,
                "important_words": important_words,
                "word_metadata": word_metadata
            }
        }

def main():
    # Test Ollama connection
    try:
        test_response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if test_response.status_code != 200:
            print("Error: Unable to connect to local Ollama instance.")
            return
    except Exception as e:
        print(f"Connection Error: {e}\nPlease ensure Ollama is running locally.")
        return

    # Test spaCy model availability
    try:
        import spacy
        if not spacy.util.is_package("en_core_web_sm"):
            print("Installing required spaCy model...")
            spacy.cli.download("en_core_web_sm")
    except Exception as e:
        print(f"Error loading spaCy model: {e}")
        print("Please install spaCy and the English model:")
        print("pip install spacy")
        print("python -m spacy download en_core_web_sm")
        return

    # Initialize RAG system
    try:
        rag = EnhancedRAGQuerySystem(
            pinecone_api_key="pcsk_2eE4Yy_PdMNB8mS6wWLGY8R4ajsS8ADyB8scMiJRUQcjsMHhkFi7Zaio3Phdh2mi5FNU8m",  # Replace with your actual API key
            index_name="perword",      # Replace with your index name
            ollama_url="http://localhost:11434"
        )
    except Exception as e:
        print(f"Failed to initialize RAG system: {e}")
        return
    
    print("\nEnhanced Cyber Threat Intelligence RAG System")
    print("============================================")
    print("Features:")
    print("- Natural Language Processing (NLP) enabled")
    print("- Cybersecurity term recognition")
    print("- Entity and key term detection")
    print("- Enhanced semantic matching")
    
    while True:
        try:
            query = input("\nYour question (or 'exit' to quit): ").strip()
            
            if query.lower() in ['exit', 'quit', 'q']:
                break
                
            if not query:
                continue
                
            print("\nProcessing query...")
            start_time = time.time()
            result = rag.process_query(query)
            
            if "error" in result:
                print(f"\nError: {result['error']}")
                continue
            
            # Show query processing details
            print("\nQuery Analysis:")
            print("---------------")
            print(f"Original query: {result['processed_query']['original']}")
            print(f"Processed query: {result['processed_query']['processed']}")
            print("\nImportant terms detected:")
            for word, metadata in result['processed_query']['word_metadata'].items():
                term_type = []
                if metadata.get('is_cyber_term'):
                    term_type.append("Cyber Term")
                if metadata.get('ent_type'):
                    term_type.append(f"Entity ({metadata['ent_type']})")
                if metadata.get('pos'):
                    term_type.append(f"POS ({metadata['pos']})")
                print(f"- {word}: {', '.join(term_type)}")
                
            print("\nAnswer:")
            print("-------")
            print(result["answer"])
            
            print(f"\nFound {result['num_matches']} relevant documents")
            print(f"Processing time: {time.time() - start_time:.2f}s")
            
            if input("\nShow supporting context? (y/n): ").lower() == 'y':
                print("\nSupporting Context:")
                print("-----------------")
                print(result["context"])
                
            # Option to analyze another query
            if input("\nWould you like to ask another question? (y/n): ").lower() != 'y':
                break
                
        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"\nError: {e}")
            print("Please try again or type 'exit' to quit.")

if __name__ == "__main__":
    main()

if __name__ == "__main__":
    main()

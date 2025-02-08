from neo4j import GraphDatabase
from pinecone import Pinecone, ServerlessSpec
import numpy as np
from sentence_transformers import SentenceTransformer

# Configuration
NEO4J_URI = "neo4j+s://ed2798c1.databases.neo4j.io"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "jMbuz4vu-mnhWOwJRSQ5VhPVRenzdDWSKwbOHPPGPCs"

PINECONE_API_KEY = "pcsk_2eE4Yy_PdMNB8mS6wWLGY8R4ajsS8ADyB8scMiJRUQcjsMHhkFi7Zaio3Phdh2mi5FNU8m"
PINECONE_ENVIRONMENT = "us-east-1"
INDEX_NAME = "newline"

EMBEDDING_MODEL = 'all-mpnet-base-v2'
EMBEDDING_DIMENSION = 768

# Initialize Neo4j Driver
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

def fetch_enhanced_graph():
    # Original query remains unchanged
    with driver.session() as session:
        query = """
        MATCH (n)
        WITH n, elementId(n) as node_id, labels(n) as labels
        
        OPTIONAL MATCH (n)-[r1]-(n1)
        OPTIONAL MATCH (n1)-[r2]-(n2)
        OPTIONAL MATCH (t:Tactic)-[rt]-(n)
        
        RETURN DISTINCT
            node_id,
            labels,
            n.name as name,
            n.description as description,
            n.id as custom_id,
            collect(DISTINCT {
                type: type(r1),
                direction: CASE WHEN startNode(r1) = n THEN 'outgoing' ELSE 'incoming' END,
                node: {
                    id: elementId(n1),
                    labels: labels(n1),
                    name: n1.name,
                    description: n1.description,
                    custom_id: n1.id
                },
                relationship_description: r1.description
            }) as direct_relationships,
            collect(DISTINCT {
                path: type(r1) + '->' + type(r2),
                end_node: {
                    id: elementId(n2),
                    labels: labels(n2),
                    name: n2.name,
                    custom_id: n2.id
                }
            }) as extended_context,
            collect(DISTINCT {
                tactic_name: t.name,
                tactic_id: t.id,
                relationship_type: type(rt)
            }) as tactical_context
        """
        return session.run(query).data()

def generate_text_representations(node):
    """Generate different text representations for a single node with proper null checks"""
    try:
        # Safely get label type with fallback
        label_type = node.get('labels', ['Unknown'])[0] if node.get('labels') else 'Unknown'
        name = node.get('name') or 'Unnamed'
        custom_id = node.get('custom_id') or 'Unknown'
        
        # Generate main text (name-focused)
        main_text = f"{name} (ID: {custom_id}) is a {label_type}. "
        
        # Generate description-focused text with null check
        desc_text = (node.get('description') or '').strip() if node.get('description') is not None else ''
        
        # Generate relationship text
        relationship_texts = []
        for rel in node.get('direct_relationships', []):
            try:
                if not rel:  # Skip if relationship is None
                    continue
                    
                direction = rel.get('direction', '')
                rel_node = rel.get('node', {})
                rel_type = rel.get('type', '')
                rel_desc = rel.get('relationship_description', '')
                
                # Skip if missing critical data
                if not all([direction, rel_node, rel_type]):
                    continue
                
                # Safely get node details with fallbacks
                node_name = rel_node.get('name') or 'Unnamed'
                node_id = rel_node.get('custom_id') or 'Unknown'
                node_label = rel_node.get('labels', ['Unknown'])[0] if rel_node.get('labels') else 'Unknown'
                
                if direction == 'outgoing':
                    rel_text = f"It {rel_type.lower() if rel_type else ''} {node_name} ({node_id}, a {node_label})"
                else:
                    rel_text = f"It is {rel_type.lower() if rel_type else ''} by {node_name} ({node_id}, a {node_label})"
                
                if rel_desc:
                    rel_text += f" with details: {rel_desc}"
                    
                relationship_texts.append(rel_text)
                
            except Exception as e:
                print(f"Warning: Error processing relationship: {e}")
                continue
        
        relationship_text = " ".join(relationship_texts)
        
        # Only return non-empty texts
        result = {}
        if main_text.strip():
            result['main'] = main_text
        if desc_text:
            result['description'] = desc_text
        if relationship_text.strip():
            result['relationships'] = relationship_text
            
        return result if result else {'main': main_text}  # Ensure at least main text is returned
        
    except Exception as e:
        print(f"Warning: Error generating text representations for node {node.get('name', 'Unknown')}: {e}")
        # Return minimal representation rather than empty dict
        return {'main': f"Unknown node (ID: {node.get('custom_id', 'Unknown')})"}

def initialize_pinecone():
    try:
        pinecone_client = Pinecone(api_key=PINECONE_API_KEY)
        
        if INDEX_NAME not in pinecone_client.list_indexes().names():
            pinecone_client.create_index(
                name=INDEX_NAME,
                dimension=EMBEDDING_DIMENSION,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region=PINECONE_ENVIRONMENT
                )
            )
        return pinecone_client.Index(INDEX_NAME)
    except Exception as e:
        print(f"Error initializing Pinecone: {e}")
        return None

def store_enhanced_embeddings(index, nodes, model):
    batch_size = 100
    upsert_requests = []
    
    for node in nodes:
        try:
            if not node:  # Skip if node is None
                continue
                
            # Generate different text representations
            texts = generate_text_representations(node)
            
            # Skip if no texts were generated
            if not texts:
                continue
            
            # Create simplified metadata that Pinecone can handle
            base_metadata = {
                "node_id": str(node.get('node_id', 'unknown')),
                "custom_id": str(node.get('custom_id', '')),
                "type": "node",
                "labels": [str(label) for label in node.get('labels', []) if label],
                "name": str(node.get('name', '')),
                "description": str(node.get('description', '')),
                
                # Convert relationships to list of strings with null checks
                "relationship_types": [str(rel.get('type', '')) for rel in node.get('direct_relationships', []) if rel and rel.get('type')],
                "connected_node_names": [str(rel.get('node', {}).get('name', '')) for rel in node.get('direct_relationships', []) if rel and rel.get('node') and rel['node'].get('name')],
                "connected_node_ids": [str(rel.get('node', {}).get('custom_id', '')) for rel in node.get('direct_relationships', []) if rel and rel.get('node') and rel['node'].get('custom_id')],
                
                # Convert tactical context to strings with null checks
                "tactic_names": [str(t.get('tactic_name', '')) for t in node.get('tactical_context', []) if t and t.get('tactic_name')],
                "tactic_ids": [str(t.get('tactic_id', '')) for t in node.get('tactical_context', []) if t and t.get('tactic_id')],
                
                # Convert extended context to strings with null checks
                "extended_paths": [str(ctx.get('path', '')) for ctx in node.get('extended_context', []) if ctx and ctx.get('path')],
                "extended_node_names": [str(ctx.get('end_node', {}).get('name', '')) for ctx in node.get('extended_context', []) if ctx and ctx.get('end_node') and ctx['end_node'].get('name')]
            }
            
            # Clean metadata by removing empty lists and None values
            base_metadata = {k: v for k, v in base_metadata.items() if v or v == 0}
            
            # Generate embeddings only for non-empty texts
            for text_type, text_content in texts.items():
                if text_content and text_content.strip():
                    try:
                        embedding = model.encode(text_content)
                        upsert_requests.append((
                            f"node-{base_metadata['node_id']}-{text_type}",
                            embedding.tolist(),
                            {**base_metadata, "embedding_type": text_type}
                        ))
                    except Exception as e:
                        print(f"Warning: Failed to create {text_type} embedding: {e}")
            
            # Batch upsert when reaching batch size
            if len(upsert_requests) >= batch_size:
                try:
                    index.upsert(upsert_requests)
                    print(f"Upserted batch of {len(upsert_requests)} embeddings")
                    upsert_requests = []
                except Exception as e:
                    print(f"Failed to upsert batch: {e}")
                    upsert_requests = []  # Clear failed batch
                    
        except Exception as e:
            print(f"Warning: Failed to process node {node.get('name', 'Unknown')}: {e}")
            continue
    
    # Upsert any remaining requests
    if upsert_requests:
        try:
            index.upsert(upsert_requests)
            print(f"Upserted final batch of {len(upsert_requests)} embeddings")
        except Exception as e:
            print(f"Failed to upsert final batch: {e}")

def main():
    try:
        print("Fetching enhanced graph data from Neo4j...")
        nodes = fetch_enhanced_graph()
        print(f"Fetched {len(nodes)} nodes with enhanced context")
        
        print("Initializing sentence transformer model...")
        model = SentenceTransformer(EMBEDDING_MODEL)
        
        print("Initializing Pinecone...")
        index = initialize_pinecone()
        if not index:
            print("Failed to initialize Pinecone index. Exiting...")
            return
        
        print("Storing enhanced embeddings in Pinecone...")
        store_enhanced_embeddings(index, nodes, model)
        
        print("Successfully uploaded enhanced graph to Pinecone")
        
    except Exception as e:
        print(f"An error occurred: {e}")
        import traceback
        traceback.print_exc()
    finally:
        driver.close()

if __name__ == "__main__":
    main()

import streamlit as st
from version1 import EnhancedRAGQuerySystem
import time
import spacy

# Initialize RAG system
@st.cache_resource
def initialize_rag():
    # Check spaCy model
    if not spacy.util.is_package("en_core_web_sm"):
        st.info("Installing required spaCy model...")
        spacy.cli.download("en_core_web_sm")
        
    return EnhancedRAGQuerySystem(
        pinecone_api_key="pcsk_2eE4Yy_PdMNB8mS6wWLGY8R4ajsS8ADyB8scMiJRUQcjsMHhkFi7Zaio3Phdh2mi5FNU8m",
        index_name="perword",
        ollama_url="http://localhost:11434"
    )

# Page configuration
st.set_page_config(
    page_title="Enhanced Cyber Threat Intelligence Chatbot",
    page_icon="🔒",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_context" not in st.session_state:
    st.session_state.show_context = False

if "show_nlp" not in st.session_state:
    st.session_state.show_nlp = False

# Enhanced Custom CSS with new NLP section styling
st.markdown("""
    <style>
    /* Previous CSS styles remain the same */
    
    /* NLP Analysis box styling */
    .nlp-box {
        background-color: #F8F9FA;
        padding: 15px;
        border-radius: 10px;
        border: 1px solid #E0E0E0;
        margin-top: 15px;
    }
    
    .term-category {
        background-color: #FFFFFF;
        padding: 8px 12px;
        border-radius: 6px;
        margin: 5px 0;
        border-left: 3px solid #4A90E2;
    }
    
    .cyber-term {
        color: #2E86C1;
        font-weight: 600;
    }
    
    .entity-term {
        color: #8E44AD;
        font-weight: 600;
    }
    
    .pos-term {
        color: #27AE60;
        font-weight: 600;
    }
    
    /* Query processing box */
    .query-box {
        background-color: #F5F5F5;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border: 1px solid #DDDDDD;
    }
    
    .processed-query {
        font-family: monospace;
        background-color: #FFFFFF;
        padding: 8px;
        border-radius: 5px;
        margin: 5px 0;
    }
    </style>
    """, unsafe_allow_html=True)

def format_message(role, content, nlp_info=None):
    """Enhanced helper function to format messages with HTML including NLP information"""
    css_class = "user-message" if role == "user" else "assistant-message"
    name = "You" if role == "user" else "Assistant"
    
    message_html = f'''
        <div class="{css_class}">
            <div class="name-label">{name}</div>
            {content}
        </div>
    '''
    
    if role == "user" and nlp_info:
        query_analysis = f'''
            <div class="nlp-box">
                <h4>Query Analysis:</h4>
                <div class="query-box">
                    <div>Original: {nlp_info['original']}</div>
                    <div>Processed: <span class="processed-query">{nlp_info['processed']}</span></div>
                </div>
                <h4>Term Analysis:</h4>
        '''
        
        # Group terms by type
        cyber_terms = []
        entities = []
        pos_terms = []
        
        for word, metadata in nlp_info['word_metadata'].items():
            if metadata.get('is_cyber_term'):
                cyber_terms.append(f'<span class="cyber-term">{word}</span>')
            if metadata.get('ent_type'):
                entities.append(f'<span class="entity-term">{word}</span> ({metadata["ent_type"]})')
            if metadata.get('pos'):
                pos_terms.append(f'<span class="pos-term">{word}</span> ({metadata["pos"]})')
        
        if cyber_terms:
            query_analysis += f'<div class="term-category">Cybersecurity Terms: {", ".join(cyber_terms)}</div>'
        if entities:
            query_analysis += f'<div class="term-category">Named Entities: {", ".join(entities)}</div>'
        if pos_terms:
            query_analysis += f'<div class="term-category">Key Parts of Speech: {", ".join(pos_terms)}</div>'
            
        query_analysis += '</div>'
        message_html += query_analysis
    
    return message_html

# Header
st.markdown('<h1 class="stTitle">🔒 Enhanced Cyber Threat Intelligence Chatbot</h1>', unsafe_allow_html=True)
st.markdown("---")

# Initialize RAG system
try:
    rag = initialize_rag()
    
    # Chat interface
    for message in st.session_state.messages:
        if message["role"] == "user":
            nlp_info = message.get("nlp_info") if st.session_state.show_nlp else None
            st.markdown(format_message("user", message["content"], nlp_info), unsafe_allow_html=True)
        else:
            st.markdown(format_message("assistant", message["response"]["answer"]), unsafe_allow_html=True)
            
            # Show context if enabled
            if st.session_state.show_context and message["response"].get("context"):
                with st.expander("📚 View Supporting Context", expanded=False):
                    context_html = message["response"]["context"].replace("\n", "<br>")
                    st.markdown(f'<div class="context-box">{context_html}</div>', unsafe_allow_html=True)
    
    # Callback for handling user input
    def handle_input():
        if st.session_state.user_input:
            user_query = st.session_state.user_input
            
            # Process query
            start_time = time.time()
            response = rag.process_query(user_query)
            processing_time = time.time() - start_time
            
            # Add messages to chat history
            st.session_state.messages.append({
                "role": "user",
                "content": user_query,
                "nlp_info": response["processed_query"]
            })
            
            st.session_state.messages.append({
                "role": "assistant",
                "response": response
            })
            
            st.session_state.processing_time = processing_time
            st.session_state.user_input = ""
    
    # User input
    st.text_input(
        "Ask your question:",
        key="user_input",
        placeholder="Type your question here and press Enter...",
        on_change=handle_input
    )
    
    # Settings in columns
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        st.session_state.show_context = st.checkbox("📋 Show Context", value=st.session_state.show_context)
    with col2:
        st.session_state.show_nlp = st.checkbox("🔍 Show NLP Analysis", value=st.session_state.show_nlp)
    
    # Show processing time if available
    if "processing_time" in st.session_state:
        st.caption(f"⚡ Processing time: {st.session_state.processing_time:.2f} seconds")

except Exception as e:
    st.error(f"Error initializing the chatbot: {str(e)}")
    st.info("Please make sure the Ollama service is running and all required dependencies are installed.")

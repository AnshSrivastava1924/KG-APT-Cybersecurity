import streamlit as st
from version1 import EnhancedRAGQuerySystem
import time
import spacy

# Initialize RAG system
@st.cache_resource
def initialize_rag():
    if not spacy.util.is_package("en_core_web_sm"):
        st.info("Installing required spaCy model...")
        spacy.cli.download("en_core_web_sm")
        
    return EnhancedRAGQuerySystem(
        pinecone_api_key="pcsk_2eE4Yy_PdMNB8mS6wWLGY8R4ajsS8ADyB8scMiJRUQcjsMHhkFi7Zaio3Phdh2mi5FNU8m",
        index_name="perword",
        ollama_url="http://localhost:11434",
          # Updated model specification
    )

# Page configuration
st.set_page_config(
    page_title="APT Intelligence Bot",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "show_context" not in st.session_state:
    st.session_state.show_context = False

if "show_nlp" not in st.session_state:
    st.session_state.show_nlp = False

# Custom CSS for chat-like interface
st.markdown("""
    <style>
    /* Previous styles remain the same */
    .main {
        max-width: 800px;
        margin: 0 auto;
    }
    
    .chat-container {
        padding: 20px;
        background-color: #f5f7fb;
        border-radius: 10px;
        margin-bottom: 20px;
    }
    
    .message {
        display: flex;
        margin-bottom: 20px;
    }
    
    .avatar {
        width: 40px;
        height: 40px;
        border-radius: 50%;
        margin-right: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
    }
    
    .bot-avatar {
        background-color: #ff6b6b;
        color: white;
    }
    
    .user-avatar {
        background-color: #f8f9fa;
        border: 2px solid #dee2e6;
    }
    
    .message-content {
        max-width: 70%;
        padding: 15px;
        border-radius: 20px;
        position: relative;
    }
    
    .bot-message {
        background-color: #f8f9fa;
        margin-right: auto;
        color: black;
        border-bottom-left-radius: 5px;
    }
    
    .user-message {
        background-color: #4a90e2;
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 5px;
    }
    
    /* Updated input and controls styling */
    .input-container {
        max-width: 600px;
        margin: 0 auto;
    }
    
    .stTextInput > div > div > input {
        border-radius: 25px !important;
        padding: 10px 20px !important;
        border: 2px solid #e9ecef !important;
        background-color: white !important;
        color: black !important;
        width: 100% !important;
    }
    
    /* Center align controls */
    .controls-container {
        text-align: center;
        margin-top: 10px;
    }
    
    .controls-container .element-container {
        display: inline-block;
        margin: 0 10px;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    .nlp-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin-top: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        color: black;
    }
    
    .nlp-term {
        background-color: #ffffff;
        padding: 8px 12px;
        border-radius: 6px;
        margin: 5px 0;
        display: block;
        border-left: 3px solid #4a90e2;
        color: black;
    }
    
    .context-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 15px;
        margin-top: 10px;
        border-left: 4px solid #4a90e2;
        color: black;
    }
    
    /* Center align caption */
    .stCaption {
        text-align: center !important;
    }
    </style>
    """, unsafe_allow_html=True)

def format_message(role, content, nlp_info=None):
    """Format messages with chat bubble style"""
    avatar = "🤖" if role == "assistant" else "👤"
    message_class = "bot-message" if role == "assistant" else "user-message"
    avatar_class = "bot-avatar" if role == "assistant" else "user-avatar"
    
    message_html = f"""
        <div class="message">
            <div class="avatar {avatar_class}">{avatar}</div>
            <div class="message-content {message_class}">
                {content}
            </div>
        </div>
    """
    
    if role == "user" and nlp_info and st.session_state.show_nlp:
        message_html += f"""
            <div class="nlp-container">
                <h4>Query Analysis</h4>
                <div class="nlp-term">Original: {nlp_info['original']}</div>
                <div class="nlp-term">Processed: {nlp_info['processed']}</div>
                <h4>Term Analysis</h4>
        """
        
        for word, metadata in nlp_info['word_metadata'].items():
            if metadata.get('is_cyber_term'):
                message_html += f'<div class="nlp-term">🔒 Cyber Term: <strong>{word}</strong></div>'
            if metadata.get('ent_type'):
                message_html += f'<div class="nlp-term">📌 Entity ({metadata["ent_type"]}): <strong>{word}</strong></div>'
            
        message_html += "</div>"
    
    return message_html

# Main app
try:
    rag = initialize_rag()
    
    # Container for chat interface
    with st.container():
        st.markdown('<h1 style="text-align: center;">🤖 APT Intelligence Bot</h1>', unsafe_allow_html=True)
        
        # Display chat messages
        for message in st.session_state.messages:
            if message["role"] == "user":
                st.markdown(format_message("user", message["content"], message.get("nlp_info")), unsafe_allow_html=True)
            else:
                st.markdown(format_message("assistant", message["response"]["answer"]), unsafe_allow_html=True)
                
                if st.session_state.show_context and message["response"].get("context"):
                    with st.expander("📚 Supporting Context"):
                        st.markdown(f'<div class="context-container">{message["response"]["context"]}</div>',
                                  unsafe_allow_html=True)
        
        # Input handling
        def handle_input():
            if st.session_state.user_input:
                user_query = st.session_state.user_input
                
                start_time = time.time()
                response = rag.process_query(user_query)
                processing_time = time.time() - start_time
                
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
        
        # Create columns for centered input
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            # Chat input
            st.text_input(
                "",
                key="user_input",
                placeholder="Type your message here...",
                on_change=handle_input
            )
            
            # Centered controls container
            with st.container():
                st.markdown('<div class="controls-container">', unsafe_allow_html=True)
                
                # Create three columns for controls
                ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 1])
                
                with ctrl_col1:
                    st.session_state.show_context = st.checkbox("📚 Context", value=st.session_state.show_context)
                
                with ctrl_col2:
                    st.session_state.show_nlp = st.checkbox("🔍 Analysis", value=st.session_state.show_nlp)
                
                if "processing_time" in st.session_state:
                    with ctrl_col3:
                        st.caption(f"⚡ {st.session_state.processing_time:.2f}s")
                
                st.markdown('</div>', unsafe_allow_html=True)

except Exception as e:
    st.error(f"Error initializing the chatbot: {str(e)}")
    st.info("Please ensure Ollama service is running and all dependencies are installed.")

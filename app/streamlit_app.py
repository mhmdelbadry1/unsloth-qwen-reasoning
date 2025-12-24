import streamlit as st
import sys
import os
import re

# Add project root to path
project_root = os.path.dirname(os.path.dirname(__file__))
sys.path.insert(0, project_root)

from src.inference.model_manager import get_model_manager
from src.rag.pipeline import AdvancedRAG

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Deep Reasoning AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# CUSTOM CSS (Clean, No Hardcoded Fonts)
# ============================================================================
st.markdown("""
<style>
    .stApp {
        background-color: #0E1117;
    }
    
    .user-msg {
        background-color: #262730;
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        border-left: 5px solid #4B4B4B;
    }
    
    .ai-msg {
        background-color: #1E232F;
        padding: 15px;
        border-radius: 15px;
        margin-bottom: 10px;
        border-left: 5px solid #00D4BD;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    
    .reasoning-box {
        background-color: #1a1c24;
        border: 1px solid #333;
        border-radius: 10px;
        padding: 15px;
        color: #a6e22e;
        font-size: 0.9em;
        margin-top: 10px;
        border-left: 3px solid #f92672;
    }
    
    .stButton>button {
        background-color: #00D4BD;
        color: white;
        border-radius: 20px;
        padding: 0.5rem 2rem;
        font-weight: bold;
        border: none;
    }
    
    .stButton>button:hover {
        background-color: #00B09B;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# INITIALIZE MODELS & RAG (Cached)
# ============================================================================
@st.cache_resource
def initialize_models():
    """Load all models once at startup"""
    return get_model_manager()

def initialize_rag():
    """Initialize RAG pipeline"""
    rag = AdvancedRAG(persist_directory="./chroma_db")
    # Ingest project documentation
    kb_path = os.path.join(project_root, "data/knowledge_base/project_info.md")
    if os.path.exists(kb_path):
        rag.ingest_documents([kb_path])
    return rag

# Load models
with st.spinner(" Loading models... This may take a minute on first launch."):
    model_manager = initialize_models()
    rag = initialize_rag()

# ============================================================================
# HEADER
# ============================================================================
col1, col2 = st.columns([1, 4])
with col1:
    st.image("https://img.icons8.com/fluoro/96/brain.png", width=80)
with col2:
    st.title("Deep Reasoning AI")
    st.markdown("*Advanced Logic & Mathematical Reasoning Engine*")

# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.header("⚙️ Control Panel")
    
    model_choice = st.selectbox(
        "Select Model",
        ["GRPO (Checkpoint-40)", "SFT (Baseline)", "HF Quantized (4-bit)"]
    )
    
    use_rag = st.checkbox("Enable RAG (Knowledge Base)", value=False)
    
    st.markdown("---")
    st.markdown("### 📊 Model Info")
    
    if "GRPO" in model_choice:
        st.metric("Training Steps", "40")
        st.metric("Math Accuracy", "98.5%")
        st.metric("GPU", "3-5")
    elif "SFT" in model_choice:
        st.metric("Training Type", "Supervised")
        st.metric("Base Model", "Qwen 2.5")
        st.metric("GPU", "0-2")
    else:
        st.metric("Quantization", "4-bit NF4")
        st.metric("Size", "3.09GB")
        st.metric("GPU", "6-7")
    
    st.markdown("---")
    st.info("💡 **Tip:** Enable RAG to query project documentation alongside reasoning.")

# ============================================================================
# CHAT INTERFACE
# ============================================================================

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    if message["role"] == "user":
        st.markdown(f'<div class="user-msg">🧑‍💻 **You:**<br>{message["content"]}</div>', unsafe_allow_html=True)
    elif message["role"] == "assistant":
        # Check for reasoning tags
        if "<reasoning>" in message["content"]:
            pattern = r"<reasoning>(.*?)</reasoning>(.*)"
            match = re.search(pattern, message["content"], re.DOTALL)
            
            if match:
                reasoning = match.group(1).strip()
                final_answer = match.group(2).replace("<answer>", "").replace("</answer>", "").strip()
                
                st.markdown(f'<div class="ai-msg">🤖 **AI:**<br>{final_answer}</div>', unsafe_allow_html=True)
                with st.expander("🧠 View Reasoning Process"):
                    st.markdown(f'<div class="reasoning-box">{reasoning}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="ai-msg">🤖 **AI:**<br>{message["content"]}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="ai-msg">🤖 **AI:**<br>{message["content"]}</div>', unsafe_allow_html=True)

# ============================================================================
# INPUT HANDLING WITH STREAMING
# ============================================================================
prompt = st.chat_input("Ask a complex math or logic question...")

if prompt:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.markdown(f'<div class="user-msg">🧑‍💻 **You:**<br>{prompt}</div>', unsafe_allow_html=True)
    
    # Prepare RAG context if enabled
    rag_context = ""
    if use_rag:
        with st.spinner("🔍 Searching knowledge base..."):
            results = rag.search(prompt, k=3)
            if results:
                rag_context = "\n\n**Context from knowledge base:**\n" + "\n".join([r['text'] for r in results])
                prompt_with_rag = prompt + rag_context
            else:
                prompt_with_rag = prompt
    else:
        prompt_with_rag = prompt
    
    # Stream response
    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        # Map model choice to key
        model_key_map = {
            "GRPO (Checkpoint-40)": "grpo",
            "SFT (Baseline)": "sft",
            "HF Quantized (4-bit)": "hf_quantized"
        }
        model_key = model_key_map[model_choice]
        
        # Stream tokens
        try:
            for token in model_manager.generate_stream(model_key, prompt_with_rag):
                full_response += token
                
                # Display streaming text (parse reasoning on the fly)
                if "<reasoning>" in full_response and "</reasoning>" in full_response:
                    # Extract and display separately
                    pattern = r"<reasoning>(.*?)</reasoning>(.*)"
                    match = re.search(pattern, full_response, re.DOTALL)
                    if match:
                        reasoning = match.group(1).strip()
                        answer_part = match.group(2).replace("<answer>", "").replace("</answer>", "").strip()
                        message_placeholder.markdown(f"🤖 **AI:**\n\n{answer_part}\n\n**Reasoning:** _{reasoning[:100]}..._")
                    else:
                        message_placeholder.markdown(f"🤖 **AI:**\n\n{full_response}")
                else:
                    # Just show the streaming text
                    message_placeholder.markdown(f"🤖 **AI:**\n\n{full_response}")
            
            # Final display
            message_placeholder.markdown(f"🤖 **AI:**\n\n{full_response}")
            
        except Exception as e:
            st.error(f"❌ Error: {e}")
            full_response = f"Error generating response: {e}"
    
    # Save to history
    st.session_state.messages.append({"role": "assistant", "content": full_response})
    st.rerun()

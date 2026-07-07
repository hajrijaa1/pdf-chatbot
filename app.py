import streamlit as st
import os
import uuid

from pdf_processor import extract_text_from_pdf, clean_text, chunk_text
from embeddings import Embedder
from vector_store import ChromaStore
from llm_client import generate
from metrics import MetricsTracker

st.set_page_config(
    page_title="PDF Chatbot", 
    page_icon="💬", 
    layout="wide"
)

# ------------------ STIL ------------------
st.markdown("""
<style>
body, .stApp {
    background-color:#161B22;
    color:white;
}

input[type="text"] {
    background-color:#1a1d24 !important;
    color:white !important;
    border: 1px solid #2d3748 !important;        
    border-radius:10px !important;
}

/* Dugmad */
.stButton > button {
    background:#1f2937;
    color:white;
    border-radius: 10px; 
    border: 1px solid #2d3748;
}

/* FILE UPLOADER */
div[data-testid="stFileUploader"] button { 
    background-color: #1f2937 !important; 
    color: #ffffff !important; 
    border-radius: 10px !important;
    border: 1px solid #2d3748 !important;
} 

div[data-testid="stFileUploader"] button:hover { 
    background-color: #374151 !important; 
    border-color: #4f6bed !important;
}

/* Chat */
.chat-user { 
    background-color: #1f2937; 
    padding: 1rem; 
    border-radius: 14px; 
    margin-bottom: 0.5rem; 
} 
        
.chat-bot { 
    background-color: #1a1d24;
    padding: 1rem; 
    border-radius: 14px; 
    margin-bottom: 1rem; 
}
            
.stTextInput label,
.stFileUploader label {
    color: #B8C2CC !important;
    font-weight: 500;
}
            
</style>
""", unsafe_allow_html=True)

# ------------------ PATH ------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PERSIST_DIR = os.path.join(BASE_DIR, "chroma_db")
os.makedirs(PERSIST_DIR, exist_ok=True)

# ------------------ STATE ------------------
if "history" not in st.session_state:
    st.session_state.history = []

if "selected_chat" not in st.session_state: 
    st.session_state.selected_chat = None

if "embedder" not in st.session_state:
    st.session_state.embedder = Embedder("all-MiniLM-L6-v2")

if "store" not in st.session_state: 
    st.session_state.store = ChromaStore(persist_directory=PERSIST_DIR)

# ------------------ SIDEBAR ------------------
with st.sidebar:
    st.header("🕘 Historija razgovora")

    if st.button("🧹 Očisti historiju"): 
        st.session_state.history = []
        st.session_state.selected_chat = None 
        st.session_state.store.delete_all()  # 🔥 BITNO
        st.rerun()

    if not st.session_state.history: 
        st.caption("Nema razgovora") 
    else: 
        for chat in reversed(st.session_state.history): 
            if st.button(chat["q"][:50], key=chat["id"]): 
                st.session_state.selected_chat = chat["id"] 
                st.rerun()

# ------------------ TABOVI ------------------
tab_chat, tab_pregled = st.tabs(["💬 Razgovor", "📖 Pregled razgovora"])

# ------------------ CHAT TAB ------------------
with tab_chat:
    left, right = st.columns([1.1, 1.6])

    # PDF
    with left:
        st.subheader("📂 Dokumenti")

        files = st.file_uploader("Dodaj PDF", type=["pdf"], accept_multiple_files=True)

        if st.button("Indeksiraj dokumente"):
            if not files:
                st.warning("Dodaj PDF dokumente!")
            else:
                with st.spinner("Obrada..."):
                    for pdf in files:
                        with open(pdf.name, "wb") as f:
                            f.write(pdf.getbuffer())

                        text = clean_text(extract_text_from_pdf(pdf.name))
                        os.remove(pdf.name)

                        chunks = chunk_text(text, chunk_size=800, overlap=150)

                        ids = [str(uuid.uuid4()) for _ in chunks]
                        embeddings = st.session_state.embedder.embed(chunks)

                        st.session_state.store.add_documents(
                            ids=ids,
                            embeddings=embeddings,
                            documents=chunks,
                            metadatas=[{"source": pdf.name}] * len(chunks)
                        )
                st.success("Dokumenti su uspješno indeksirani!")

    # CHAT
    with right:
        st.subheader("💬 Razgovor")

        question = st.text_input("Postavi pitanje")

        if st.button("Pošalji pitanje") and question.strip():

            q_emb = st.session_state.embedder.embed([question])[0]
            res = st.session_state.store.query(q_emb, n_results=3)

            docs = res.get("documents", [[]])
            context = "\n\n".join(docs[0]) if docs and docs[0] else ""

            if not context:
                answer = "Informacija nije pronađena u dokumentu."
            else:
                prompt = f"""
Odgovori koristeći isključivo dati tekst.

PRAVILA:
- Odgovori SAMO na jedno pitanje
- NE generiši nova pitanja
- NE ponavljaj pitanje
- Odgovor mora biti na bosanskom jeziku
- Ako nema odgovora → napiši: Informacija nije pronađena u dokumentu.

TEKST:
{context}

PITANJE:
{question}

ODGOVOR:
"""

                tracker = MetricsTracker()
                tracker.start()

                with st.spinner("Razmišljam..."):
                    answer = generate(prompt, max_tokens=400, temperature=0.0)

                metrics = tracker.stop()

                # 🔥 CLEAN OUTPUT
                for stop_word in ["PITANJE:", "PRAVILA:", "TEKST:"]:
                    if stop_word in answer:
                        answer = answer.split(stop_word)[0].strip()

                if "ODGOVOR:" in answer:
                    answer = answer.split("ODGOVOR:")[-1].strip()

                # ukloni duplikate
                lines = list(dict.fromkeys(answer.split("\n")))
                answer = "\n".join(lines).strip()

            print("\n------- REZULTATI MJERENJA --------")
            print(f"Pitanje: {question}")
            print(f"Vrijeme odgovora: {metrics['response_time']} s")
            print(f"CPU opterećenje: {metrics['cpu_usage']} %")
            print(f"RAM potrošnja: {metrics['ram_usage']} MB")
            print("-----------------------------------\n")

            chat_id = str(uuid.uuid4())

            st.session_state.history.append({
                "id": chat_id,
                "q": question,
                "a": answer
            })

            st.session_state.selected_chat = chat_id
            st.rerun()

        if st.session_state.history:
            last = st.session_state.history[-1]

            st.markdown(f"""
            <div class="chat-user"><b>{last['q']}</b></div>
            <div class="chat-bot">{last['a']}</div>
            """, unsafe_allow_html=True)

# ------------------ PREGLED TAB ------------------
with tab_pregled: 
    st.subheader("📖 Pregled razgovora") 
    
    if not st.session_state.history:
         st.info("Još nema razgovora.") 
    else: 
        for chat in reversed(st.session_state.history): 
            st.markdown(f""" 
            <div class="chat-user"><b>{chat['q']}</b></div> 
            <div class="chat-bot">{chat['a']}</div>
            """, unsafe_allow_html=True)
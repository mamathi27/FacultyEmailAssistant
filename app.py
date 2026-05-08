import streamlit as st

# LangChain imports
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# Models
from langchain_community.llms import Ollama
from openai import OpenAI

import tempfile

# -------------------------------
# PAGE TITLE
# -------------------------------
st.title("📧 Faculty Email Assistant + 📚 Document Q&A")
# -------------------------------
# MODEL SELECTION
# -------------------------------

model_choice = st.sidebar.selectbox(
    "Choose AI Model",
    ["Ollama (Free)", "OpenAI"]
)

# -------------------------------
# EMAIL GENERATOR
# -------------------------------
st.header("📧 Email Generator")

name = st.text_input("Your Name", "Student")
request = st.text_area("What do you want to write?")
tone = st.selectbox("Tone", ["Formal", "Polite", "Casual"])

def generate_email(name, request, tone):
    if tone == "Formal":
        return f"""Dear Sir/Madam,

I would like to request permission regarding the following:

{request}.

I kindly request you to consider my situation and grant approval.

Thank you.

Sincerely,  
{name}
"""
    elif tone == "Polite":
        return f"""Dear Sir/Madam,

I hope you are doing well. I would like to request:

{request}.

I would be grateful for your consideration.

Thank you.

Regards,  
{name}
"""
    else:
        return f"""Hi,

I wanted to ask about:

{request}.

Thanks!

{name}
"""

if st.button("Generate Email"):
    email = generate_email(name, request, tone)
    st.subheader("Generated Email:")
    st.write(email)

# -------------------------------
# AUTO REPLY GENERATOR
# -------------------------------

st.header("📩 Auto Reply Generator")

received_email = st.text_area(
    "Paste received email here"
)

reply_tone = st.selectbox(
    "Reply Tone",
    ["Professional", "Friendly", "Short"]
)

if st.button("Generate Reply"):

    if model_choice == "Ollama (Free)":

        llm = Ollama(model="mistral")

        prompt = f"""
        Generate a {reply_tone} email reply to this email:

        {received_email}

        Keep the reply clear and professional.
        """

        reply = llm.invoke(prompt)

    else:

        client = OpenAI()

        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "You are an email reply assistant."
                },
                {
                    "role": "user",
                    "content": f"""
                    Generate a {reply_tone} reply to this email:

                    {received_email}
                    """
                }
            ]
        )

        reply = response.choices[0].message.content

    st.subheader("📨 Generated Reply")
    st.write(reply)
# -------------------------------
# DOCUMENT Q&A
# -------------------------------
st.header("📚 Document Q&A")

uploaded_file = st.file_uploader("Upload a PDF or TXT file")

query = st.text_input("Ask a question:")

# Model selector
model_choice = st.selectbox(
    "Choose AI Model",
    ["Ollama (Free)", "OpenAI (Paid)"]
)

# -------------------------------
# CREATE VECTOR DB
# -------------------------------
@st.cache_resource
def create_db(file):
    docs = []

    # Load PDF
    if file.name.endswith(".pdf"):
        from langchain_community.document_loaders import PyPDFLoader

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(file.read())
            loader = PyPDFLoader(tmp.name)
            docs = loader.load()

    # Load TXT
    else:
        text = file.read().decode("utf-8")
        docs = [Document(page_content=text)]

    # Remove empty docs
    docs = [doc for doc in docs if doc.page_content.strip() != ""]
    if not docs:
        return None

    # Split text
    splitter = CharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    split_docs = splitter.split_documents(docs)

    # Remove empty chunks
    split_docs = [doc for doc in split_docs if doc.page_content.strip() != ""]
    if not split_docs:
        return None

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # Create DB
    db = Chroma.from_documents(split_docs, embeddings)
    return db


# -------------------------------
# RUN Q&A
# -------------------------------
if uploaded_file:
    db = create_db(uploaded_file)

    if db is None:
        st.error("❌ Could not extract text from file. Try another document.")
    elif query:
        results = db.similarity_search(query, k=2)

        if not results:
            st.warning("No relevant content found.")
        else:
            context = "\n\n".join([doc.page_content for doc in results])

            st.subheader("📌 Answer:")

            # -------------------
            # OLLAMA (FREE)
            # -------------------
            if model_choice == "Ollama (Free)":
                try:
                    llm = Ollama(model="mistral", temperature=0.3)

                    prompt = f"""
                    Answer ONLY using the context below.

                    Context:
                    {context}

                    Question:
                    {query}
                    """

                    answer = llm.invoke(prompt)
                    st.write(answer)

                except Exception as e:
                    st.error("❌ Ollama not running. Run: ollama run mistral")

            # -------------------
            # OPENAI (PAID)
            # -------------------
            else:
                try:
                    client = OpenAI()

                    response = client.chat.completions.create(
                        model="gpt-4.1-mini",
                        messages=[
                            {"role": "system", "content": "Answer ONLY using the provided context."},
                            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"}
                        ]
                    )

                    answer = response.choices[0].message.content
                    st.write(answer)

                except Exception as e:
                    st.error("❌ OpenAI error: Check API key / billing")

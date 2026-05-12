import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from pypdf import PdfReader

# -------------------------------
# LANGCHAIN
# -------------------------------
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# -------------------------------
# LOAD ENV
# -------------------------------
load_dotenv()

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Faculty Email Assistant",
    page_icon="📧",
    layout="wide"
)

# -------------------------------
# TITLE
# -------------------------------
st.title("📧 Faculty Email Assistant + 📚 Document Q&A")

# -------------------------------
# LOAD API KEY
# -------------------------------
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("❌ GROQ_API_KEY not found in .env file")
    st.stop()

# -------------------------------
# INIT GROQ
# -------------------------------
client = Groq(api_key=api_key)

# -------------------------------
# SIDEBAR
# -------------------------------
st.sidebar.header("⚙ Settings")

model_name = st.sidebar.selectbox(
    "Choose Groq Model",
    [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ]
)

st.sidebar.success("✅ Groq Connected")

# =========================================================
# EMAIL GENERATOR + SEND EMAIL (CORRECTED)
# =========================================================

import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

st.header("📧 Email Generator")

name = st.text_input(
    "Your Name",
    "Student"
)

recipient = st.text_input(
    "Recipient Email"
)

request = st.text_area(
    "What do you want to write?"
)

tone = st.selectbox(
    "Tone",
    ["Formal", "Polite", "Casual"]
)

# -------------------------------
# GENERATE EMAIL
# -------------------------------
if st.button("Generate Email"):

    if request.strip() == "":
        st.warning("Please enter your request.")

    else:

        with st.spinner("Generating email..."):

            prompt = f"""
            Write a {tone} email.

            Sender Name:
            {name}

            Request:
            {request}

            IMPORTANT:
            - Return plain text only
            - Do NOT use markdown
            - Do NOT use **
            - First line should be:
              Subject: ...
            - Then write the email body
            """

            try:

                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a professional email assistant."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.5
                )

                generated_email = response.choices[0].message.content

                st.session_state.generated_email = generated_email

            except Exception as e:
                st.error(f"Error: {e}")

# -------------------------------
# SHOW GENERATED EMAIL
# -------------------------------
if "generated_email" in st.session_state:

    st.subheader("📨 Generated Email")

    edited_email = st.text_area(
        "Edit Email Before Sending",
        value=st.session_state.generated_email,
        height=350
    )

    # -------------------------------
    # EXTRACT SUBJECT
    # -------------------------------
    lines = edited_email.split("\n")

    subject = "AI Generated Email"

    if lines[0].lower().startswith("subject:"):
        subject = lines[0].replace("Subject:", "").strip()

        email_body = "\n".join(lines[1:]).strip()

    else:
        email_body = edited_email

    # -------------------------------
    # DOWNLOAD BUTTON
    # -------------------------------
    st.download_button(
        label="⬇ Download Email",
        data=edited_email,
        file_name="generated_email.txt",
        mime="text/plain"
    )

    # -------------------------------
    # SEND EMAIL
    # -------------------------------
    if st.button("Send Email"):

        if recipient.strip() == "":
            st.warning("Please enter recipient email.")

        else:

            try:

                sender_email = os.getenv("EMAIL_ADDRESS")
                sender_password = os.getenv("EMAIL_PASSWORD")

                # -------------------
                # CREATE EMAIL
                # -------------------
                msg = MIMEMultipart()

                msg["From"] = sender_email
                msg["To"] = recipient
                msg["Subject"] = subject

                msg.attach(
                    MIMEText(email_body, "plain")
                )

                # -------------------
                # CONNECT GMAIL SMTP
                # -------------------
                server = smtplib.SMTP(
                    "smtp.gmail.com",
                    587
                )

                server.starttls()

                server.login(
                    sender_email,
                    sender_password
                )

                server.send_message(msg)

                server.quit()

                st.success("✅ Email sent successfully!")

            except Exception as e:

                st.error(f"❌ Email failed: {e}")
# =========================================================
# AUTO REPLY GENERATOR
# =========================================================
st.header("📩 Auto Reply Generator")

received_email = st.text_area(
    "Paste received email here"
)

reply_tone = st.selectbox(
    "Reply Tone",
    ["Professional", "Friendly", "Short"]
)

if st.button("Generate Reply"):

    if received_email.strip() == "":
        st.warning("Please paste an email.")

    else:

        with st.spinner("Generating reply..."):

            prompt = f"""
            Generate a {reply_tone} email reply
            for the following email:

            {received_email}

            Keep the response clear and professional.
            """

            try:

                response = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an AI email reply assistant."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.4
                )

                reply = response.choices[0].message.content

                st.subheader("📨 Generated Reply")
                st.write(reply)

            except Exception as e:
                st.error(f"Error: {e}")

# =========================================================
# DOCUMENT Q&A
# =========================================================
st.header("📚 Document Q&A")

uploaded_file = st.file_uploader(
    "Upload PDF or TXT",
    type=["pdf", "txt"]
)

query = st.text_input(
    "Ask a question about the document"
)

# =========================================================
# CREATE VECTOR DB
# =========================================================
@st.cache_resource
def create_db(file):

    docs = []

    # -------------------
    # PDF FILE
    # -------------------
    if file.name.endswith(".pdf"):

        try:

            pdf_reader = PdfReader(file)

            text = ""

            for page in pdf_reader.pages:

                extracted = page.extract_text()

                if extracted:
                    text += extracted + "\n"

            if text.strip() == "":
                return None

            docs = [
                Document(page_content=text)
            ]

        except Exception as e:
            st.error(f"PDF Error: {e}")
            return None

    # -------------------
    # TXT FILE
    # -------------------
    else:

        try:

            text = file.read().decode("utf-8")

            if text.strip() == "":
                return None

            docs = [
                Document(page_content=text)
            ]

        except Exception as e:
            st.error(f"TXT Error: {e}")
            return None

    # -------------------
    # TEXT SPLITTING
    # -------------------
    splitter = CharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    split_docs = splitter.split_documents(docs)

    split_docs = [
        doc for doc in split_docs
        if doc.page_content.strip() != ""
    ]

    if not split_docs:
        return None

    # -------------------
    # EMBEDDINGS
    # -------------------
    try:

        embeddings = HuggingFaceEmbeddings(
            model_name="all-MiniLM-L6-v2"
        )

        db = Chroma.from_documents(
            split_docs,
            embeddings
        )

        return db

    except Exception as e:

        st.error(f"Embedding Error: {e}")
        return None

# =========================================================
# RUN DOCUMENT Q&A
# =========================================================
if uploaded_file:

    with st.spinner("Processing document..."):

        db = create_db(uploaded_file)

    if db is None:

        st.error("❌ Could not process document.")

    elif query:

        with st.spinner("Generating answer..."):

            try:

                # -------------------
                # RETRIEVAL
                # -------------------
                results = db.similarity_search(
                    query,
                    k=3
                )

                if not results:
                    st.warning("No relevant content found.")

                else:

                    context = "\n\n".join([
                        doc.page_content
                        for doc in results
                    ])

                    # -------------------
                    # PROMPT
                    # -------------------
                    prompt = f"""
                    Answer ONLY using the context below.

                    If the answer is not available,
                    say:
                    'Answer not found in document.'

                    Context:
                    {context}

                    Question:
                    {query}
                    """

                    # -------------------
                    # GROQ RESPONSE
                    # -------------------
                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": "You are a helpful document assistant."
                            },
                            {
                                "role": "user",
                                "content": prompt
                            }
                        ],
                        temperature=0.2
                    )

                    answer = response.choices[0].message.content

                    st.subheader("📌 Answer")
                    st.write(answer)

                    # -------------------
                    # SHOW SOURCES
                    # -------------------
                    with st.expander("📄 Retrieved Context"):

                        for i, doc in enumerate(results):

                            st.markdown(f"### Chunk {i+1}")
                            st.write(doc.page_content)

            except Exception as e:

                st.error(f"Error: {e}")

# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.caption("Built using Streamlit + LangChain + Groq")
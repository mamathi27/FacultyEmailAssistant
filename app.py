import os
import smtplib
import streamlit as st

from dotenv import load_dotenv

from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

from groq import Groq
from pypdf import PdfReader

# =========================================================
# LANGCHAIN
# =========================================================
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document

# =========================================================
# LOAD ENV
# =========================================================
load_dotenv()

# =========================================================
# PAGE CONFIG
# =========================================================
st.set_page_config(
    page_title="Faculty Email Assistant",
    page_icon="📧",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================
st.title("📧 Faculty Email Assistant + 📚 Document Q&A")

# =========================================================
# SHARED FILE UPLOAD
# =========================================================
st.header("📂 Upload Document")

shared_file = st.file_uploader(
    "Upload PDF or TXT File",
    type=["pdf", "txt"]
)

# =========================================================
# API KEY
# =========================================================
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    st.error("❌ GROQ_API_KEY missing in .env")
    st.stop()

# =========================================================
# GROQ CLIENT
# =========================================================
client = Groq(api_key=api_key)

# =========================================================
# SIDEBAR
# =========================================================
st.sidebar.header("⚙ Settings")

model_name = st.sidebar.selectbox(
    "Choose Model",
    [
        "llama-3.1-8b-instant",
        "llama-3.3-70b-versatile"
    ]
)

st.sidebar.success("✅ Groq Connected")

# =========================================================
# TABS
# =========================================================
tab1, tab2, tab3, tab4 = st.tabs([
    "📧 Email Generator",
    "📩 Auto Reply",
    "📚 Document Q&A",
    "📄 PDF Summarizer"
])

# =========================================================
# LOAD EMBEDDINGS
# =========================================================
@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

# =========================================================
# CREATE VECTOR DATABASE
# =========================================================
def create_db(file):

    # RESET FILE POINTER
    file.seek(0)

    docs = []

    # =====================================================
    # PDF
    # =====================================================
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

    # =====================================================
    # TXT
    # =====================================================
    else:

        try:

            file.seek(0)

            text = file.read().decode("utf-8")

            if text.strip() == "":
                return None

            docs = [
                Document(page_content=text)
            ]

        except Exception as e:

            st.error(f"TXT Error: {e}")
            return None

    # =====================================================
    # SPLIT TEXT
    # =====================================================
    splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

    split_docs = splitter.split_documents(docs)

    split_docs = [
        doc for doc in split_docs
        if doc.page_content.strip() != ""
    ]

    if not split_docs:
        return None

    # =====================================================
    # CREATE VECTOR DB
    # =====================================================
    try:

        embeddings = load_embeddings()

        db = Chroma.from_documents(
            split_docs,
            embeddings
        )

        return db

    except Exception as e:

        st.error(f"Embedding Error: {e}")
        return None

# =========================================================
# TAB 1 - EMAIL GENERATOR
# =========================================================
with tab1:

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

    # =====================================================
    # GENERATE EMAIL
    # =====================================================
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
                - No markdown
                - No **
                - First line should be:
                  Subject: ...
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

    # =====================================================
    # SHOW GENERATED EMAIL
    # =====================================================
    if "generated_email" in st.session_state:

        st.subheader("📨 Generated Email")

        edited_email = st.text_area(
            "Edit Email Before Sending",
            value=st.session_state.generated_email,
            height=350
        )

        lines = edited_email.split("\n")

        subject = "AI Generated Email"

        if lines[0].lower().startswith("subject:"):

            subject = lines[0].replace(
                "Subject:",
                ""
            ).strip()

            email_body = "\n".join(lines[1:]).strip()

        else:

            email_body = edited_email

        st.download_button(
            label="⬇ Download Email",
            data=edited_email,
            file_name="generated_email.txt",
            mime="text/plain"
        )

        # =================================================
        # SEND EMAIL
        # =================================================
        if st.button("Send Email"):

            if recipient.strip() == "":
                st.warning("Please enter recipient email.")

            else:

                try:

                    sender_email = os.getenv("EMAIL_ADDRESS")
                    sender_password = os.getenv("EMAIL_PASSWORD")

                    msg = MIMEMultipart()

                    msg["From"] = sender_email
                    msg["To"] = recipient
                    msg["Subject"] = subject

                    msg.attach(
                        MIMEText(email_body, "plain")
                    )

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
# TAB 2 - AUTO REPLY
# =========================================================
with tab2:

    st.header("📩 Auto Reply Generator")

    sender_name = st.text_input(
        "Your Name",
        "Student",
        key="reply_name"
    )

    reply_recipient = st.text_input(
        "Recipient Email",
        key="reply_recipient"
    )

    received_email = st.text_area(
        "Paste received email here",
        height=250
    )

    reply_tone = st.selectbox(
        "Reply Tone",
        ["Professional", "Friendly", "Short"]
    )

    # =====================================================
    # GENERATE REPLY
    # =====================================================
    if st.button("Generate Reply"):

        if received_email.strip() == "":
            st.warning("Please paste an email.")

        else:

            with st.spinner("Generating reply..."):

                prompt = f"""
                Generate a {reply_tone} email reply.

                IMPORTANT:
                - Return plain text only
                - No markdown
                - No **
                - First line should be:
                  Subject: Re: ...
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

                    generated_reply = response.choices[0].message.content

                    st.session_state.generated_reply = generated_reply

                except Exception as e:

                    st.error(f"Error: {e}")

    # =====================================================
    # SHOW GENERATED REPLY
    # =====================================================
    if "generated_reply" in st.session_state:

        st.subheader("📨 Generated Reply")

        edited_reply = st.text_area(
            "Edit Reply Before Sending",
            value=st.session_state.generated_reply,
            height=350
        )

        lines = edited_reply.split("\n")

        reply_subject = "AI Generated Reply"

        if lines[0].lower().startswith("subject:"):

            reply_subject = lines[0].replace(
                "Subject:",
                ""
            ).strip()

            reply_body = "\n".join(lines[1:]).strip()

        else:

            reply_body = edited_reply

        st.download_button(
            label="⬇ Download Reply",
            data=edited_reply,
            file_name="generated_reply.txt",
            mime="text/plain"
        )

        # =================================================
        # SEND REPLY
        # =================================================
        if st.button("Send Reply"):

            if reply_recipient.strip() == "":
                st.warning("Please enter recipient email.")

            else:

                try:

                    sender_email = os.getenv("EMAIL_ADDRESS")
                    sender_password = os.getenv("EMAIL_PASSWORD")

                    msg = MIMEMultipart()

                    msg["From"] = sender_email
                    msg["To"] = reply_recipient
                    msg["Subject"] = reply_subject

                    msg.attach(
                        MIMEText(reply_body, "plain")
                    )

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

                    st.success("✅ Reply sent successfully!")

                except Exception as e:

                    st.error(f"❌ Reply failed: {e}")

# =========================================================
# TAB 3 - DOCUMENT Q&A
# =========================================================
with tab3:

    st.header("📚 Document Q&A")

    if shared_file:

        query = st.text_input(
            "Ask a question about the document"
        )

        db = create_db(shared_file)

        if db is None:

            st.error("❌ Could not process document.")

        elif query:

            with st.spinner("Generating answer..."):

                try:

                    results = db.similarity_search(
                        query,
                        k=4
                    )

                    context = "\n\n".join([
                        doc.page_content[:1200]
                        for doc in results
                    ])

                    prompt = f"""
You are answering questions from a study book.

Use the provided context carefully and give educational answers.

Context:
{context}

Question:
{query}
"""

                    response = client.chat.completions.create(
                        model=model_name,
                        messages=[
                            {
                                "role": "system",
                                "content": "You are a document assistant."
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

                except Exception as e:

                    st.error(f"Error: {e}")

    else:

        st.info("Upload a document above to use Q&A.")

# =========================================================
# TAB 4 - PDF SUMMARIZER
# =========================================================
with tab4:

    st.header("📄 PDF Summarizer")

    if shared_file:

        if st.button(
            "Generate Summary",
            key="summary_button"
        ):

            with st.spinner("Generating summary..."):

                try:

                    # =====================================
                    # RESET FILE POINTER
                    # =====================================
                    shared_file.seek(0)

                    # =====================================
                    # READ PDF
                    # =====================================
                    if shared_file.name.endswith(".pdf"):

                        pdf_reader = PdfReader(shared_file)

                        full_text = ""

                        # READ FIRST 15 PAGES
                        for page in pdf_reader.pages[:15]:

                            extracted = page.extract_text()

                            if extracted:
                                full_text += extracted + "\n"

                    # =====================================
                    # TXT FILE
                    # =====================================
                    else:

                        shared_file.seek(0)

                        full_text = shared_file.read().decode("utf-8")

                    # =====================================
                    # LIMIT CONTEXT
                    # =====================================
                    context = full_text[:6000]

                    if context.strip() == "":

                        st.error("❌ Could not extract text.")

                    else:

                        # =================================
                        # BETTER SUMMARY PROMPT
                        # =================================
                        prompt = f"""
                        Summarize this study material.

                        Include:
                        - Main subject
                        - Important topics
                        - Skills covered
                        - Purpose of the document

                        Document:
                        {context}
                        """

                        response = client.chat.completions.create(
                            model=model_name,
                            messages=[
                                {
                                    "role": "system",
                                    "content": "You are a summarization assistant."
                                },
                                {
                                    "role": "user",
                                    "content": prompt
                                }
                            ],
                            temperature=0.3
                        )

                        summary = response.choices[0].message.content

                        st.subheader("📌 Summary")
                        st.write(summary)

                        # =================================
                        # DOWNLOAD SUMMARY
                        # =================================
                        st.download_button(
                            "⬇ Download Summary",
                            summary,
                            file_name="summary.txt"
                        )

                except Exception as e:

                    st.error(f"Error: {e}")

    else:

        st.info("Upload a document above to generate summary.")
# =========================================================
# FOOTER
# =========================================================
st.markdown("---")
st.caption("Built using Streamlit + LangChain + ChromaDB + Groq")
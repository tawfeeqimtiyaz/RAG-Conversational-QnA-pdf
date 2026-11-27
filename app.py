## RAG Q&A Conversation With PDF Including Chat History
import streamlit as st
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import hashlib
import os
import tempfile
import uuid


from dotenv import load_dotenv
# load_dotenv() puts HF_TOKEN (if present in .env) into os.environ; it is optional.
load_dotenv()


## Load the embedding model once per server process, not on every rerun
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings=load_embeddings()


def build_vectorstore(uploaded_files):
    """Returns (vectorstore or None, list of file names that had no readable text)."""
    documents=[]
    skipped=[]
    for uploaded_file in uploaded_files:
        # Each upload gets its own temp file, which is removed right after loading
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.getvalue())
            tmp_path=tmp.name
        try:
            docs=PyPDFLoader(tmp_path).load()
        except Exception:
            docs=[]  # corrupted or password-protected PDF
        finally:
            os.remove(tmp_path)
        # Scanned/image-only PDFs have no text layer, so nothing can be extracted
        docs=[d for d in docs if d.page_content.strip()]
        if not docs:
            skipped.append(uploaded_file.name)
        documents.extend(docs)

    # Chunks sized to fit all-MiniLM-L6-v2's ~256-token input limit
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    splits = text_splitter.split_documents(documents)
    if not splits:
        return None, skipped
    # Unique collection name so uploads never mix with older ones or other sessions
    vectorstore=Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        collection_name=f"pdfs_{uuid.uuid4().hex}",
    )
    return vectorstore, skipped


## set up Streamlit 
st.title("Conversational RAG With PDF uploads and chat history")
st.write("Upload Pdf's and chat with their content")

## Input the Groq API Key
api_key=st.text_input("Enter your Groq API key:",type="password")

## Check if groq api key is provided
if api_key:
    llm=ChatGroq(groq_api_key=api_key, model="openai/gpt-oss-120b")

    ## chat interface

    session_id=st.text_input("Session ID",value="default_session")
    ## statefully manage chat history

    if 'store' not in st.session_state:
        st.session_state.store={}

    uploaded_files=st.file_uploader("Choose A PDf file",type="pdf",accept_multiple_files=True)
    ## Process uploaded  PDF's
    if uploaded_files:
        # Rebuild the vector store only when the set of uploaded files changes
        files_key=tuple(hashlib.sha256(f.getvalue()).hexdigest() for f in uploaded_files)
        if st.session_state.get("files_key")!=files_key:
            # Forget the old store BEFORE deleting it, so if this rebuild is interrupted
            # (e.g. files changed mid-processing) the next rerun never deletes it twice
            st.session_state.pop("files_key", None)
            old_vectorstore=st.session_state.pop("vectorstore", None)
            if old_vectorstore is not None:
                try:
                    old_vectorstore.delete_collection()
                except ValueError:
                    pass  # collection was already deleted
            with st.spinner("Processing PDFs..."):
                vectorstore, skipped=build_vectorstore(uploaded_files)
            st.session_state.vectorstore=vectorstore
            st.session_state.skipped_files=skipped
            st.session_state.files_key=files_key

        if st.session_state.get("skipped_files"):
            st.warning(
                "No readable text found in: " + ", ".join(st.session_state.skipped_files)
                + ". These look like scanned/image PDFs (or are protected/corrupted) and were skipped."
            )
        if st.session_state.vectorstore is None:
            st.error("None of the uploaded PDFs contain extractable text. Please upload a text-based PDF.")
            st.stop()
        retriever = st.session_state.vectorstore.as_retriever()

        contextualize_q_system_prompt=(
            "Given a chat history and the latest user question"
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )
        contextualize_q_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", contextualize_q_system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
        
        history_aware_retriever=create_history_aware_retriever(llm,retriever,contextualize_q_prompt)

        ## Answer question

        # Answer question
        system_prompt = (
                "You are an assistant for question-answering tasks. "
                "Use the following pieces of retrieved context to answer "
                "the question. If you don't know the answer, say that you "
                "don't know. Use three sentences maximum and keep the "
                "answer concise."
                "\n\n"
                "{context}"
            )
        qa_prompt = ChatPromptTemplate.from_messages(
                [
                    ("system", system_prompt),
                    MessagesPlaceholder("chat_history"),
                    ("human", "{input}"),
                ]
            )
        
        question_answer_chain=create_stuff_documents_chain(llm,qa_prompt)
        rag_chain=create_retrieval_chain(history_aware_retriever,question_answer_chain)

        def get_session_history(session:str)->BaseChatMessageHistory:
            if session_id not in st.session_state.store:
                st.session_state.store[session_id]=ChatMessageHistory()
            return st.session_state.store[session_id]
        
        conversational_rag_chain=RunnableWithMessageHistory(
            rag_chain,get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your question:")
        if user_input:
            session_history=get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {"input": user_input},
                config={
                    "configurable": {"session_id":session_id}
                },  # constructs a key "abc123" in `store`.
            )
            st.write("Assistant:", response['answer'])
            st.write("Chat History:")
            for message in session_history.messages:
                role="You" if message.type=="human" else "Assistant"
                st.write(f"**{role}:** {message.content}")
else:
    st.warning("Please enter the GRoq API Key")

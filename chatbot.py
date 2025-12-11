from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
import gradio as gr
from dotenv import load_dotenv
import os

# load env
load_dotenv()
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise RuntimeError("Set the GOOGLE_API_KEY environment variable (Gemini API key).")

# configuration
DATA_PATH = r"data"
CHROMA_PATH = r"chroma_db"

# --- Embeddings (Gemini) ---
embeddings_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")

# --- LLM (Gemini chat model) ---
# pick a Gemini chat model name that fits your quota/needs. Example: "gemini-2.5" or "gemini-1.5-pro"
llm = ChatGoogleGenerativeAI(model="gemini-2.5", temperature=0.5)

# connect to the chromadb (ensure the collection was created using the same embedding function)
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)

# Set up the vectorstore retriever
num_results = 5
retriever = vector_store.as_retriever(search_kwargs={"k": num_results})

# call this function for every message added to the chatbot
def stream_response(message, history):
    # retrieve the relevant chunks based on the question asked
    # use the standard retriever method to get documents
    docs = retriever.get_relevant_documents(message)

    # assemble retrieved knowledge
    knowledge = ""
    for doc in docs:
        knowledge += doc.page_content + "\n\n"

    # prepare RAG prompt
    rag_prompt = f"""
    You are an assistant which answers questions based on knowledge provided to you.
    While answering, you don't use your internal knowledge, 
    but solely the information in the "The knowledge" section.
    You don't mention anything to the user about the provided knowledge.

    The question: {message}

    Conversation history: {history}

    The knowledge: {knowledge}
    """

    # stream the response to the Gradio App
    partial_message = ""
    # ChatGoogleGenerativeAI supports streaming tokens; iterate the stream similar to other LLMs
    for event in llm.stream(rag_prompt):
        # depending on LangChain version the stream yields objects with `.content` or `.text`
        # handle both just in case
        chunk = getattr(event, "content", None) or getattr(event, "text", None) or str(event)
        partial_message += chunk
        yield partial_message

# initiate the Gradio app
chatbot = gr.ChatInterface(
    stream_response,
    textbox=gr.Textbox(
        placeholder="Send to the LLM...",
        container=False,
        autoscroll=True,
        scale=7,
    ),
)

# launch the Gradio app
if __name__ == "__main__":
    chatbot.launch()

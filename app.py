import os
import streamlit as st
from typing import List, Dict
from collections import defaultdict
import faiss  # FAISS for vector storage
from langchain.docstore.document import Document
from langchain.embeddings import SentenceTransformerEmbeddings
from langchain.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain.schema import BaseRetriever
from langchain.chains import LLMChain
from langchain.schema.output_parser import StrOutputParser
from langchain.schema import OutputParserException

import google.generativeai as genai
from langchain_google_genai import ChatGoogleGenerativeAI  

# Pydantic for HierarchicalRetriever
from pydantic import Field

# Set page configuration at the top of the script
st.set_page_config(page_title="Tafsir Chatbot", page_icon="🕌", layout="wide")

# Custom CSS for styling
def add_custom_css():
    st.markdown("""
        <style>
        /* Hide Streamlit default header and footer */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}

        /* Custom font and background */
        @import url('https://fonts.googleapis.com/css2?family=Cairo&display=swap');
        body {
            font-family: 'Cairo', sans-serif;
            background-image: url('https://i.imgur.com/your-background-image.jpg');
            background-size: cover;
            background-attachment: fixed;
        }
        /* Style for the main content area */
        .main-content {
            background-color: rgba(255, 255, 255, 0.9);
            padding: 2rem;
            border-radius: 10px;
            max-width: 800px;
            margin: auto;
        }
        /* Style for the chat messages */
        .user-message, .bot-message {
            margin: 1rem 0;
            padding: 1rem;
            border-radius: 10px;
        }
        .user-message {
            background-color: #e1f5fe;
            text-align: right;
        }
        .bot-message {
            background-color: #fff9c4;
            text-align: left;
        }
        /* Style for the input box */
        .stTextInput > div > div > input {
            background-color: #f0f0f0;
            border-radius: 5px;
        }
        /* Scrollbar customization */
        ::-webkit-scrollbar {
            width: 8px;
        }
        ::-webkit-scrollbar-thumb {
            background: #888;
            border-radius: 4px;
        }
        ::-webkit-scrollbar-thumb:hover {
            background: #555;
        }
        </style>
        """, unsafe_allow_html=True)

# Define HierarchicalRetriever class
class HierarchicalRetriever(BaseRetriever):
    vector_databases: Dict[str, FAISS] = Field(...)

    def get_relevant_documents(self, query: str) -> List[Document]:
        # Determine if a specific tafsir is mentioned
        query_lower = query.lower()
        sources = []
        if 'ابن كثير' in query_lower:
            sources.append('ibno_katir')
        if 'الميسر' in query_lower:
            sources.append('moyassar')
        if 'القرطبي' in query_lower:
            sources.append('alqurtubi')
        
        # If no specific tafsir is mentioned, use all sources
        if not sources:
            sources = list(self.vector_databases.keys())
        
        # Retrieve documents from the selected sources
        all_docs = []
        for source in sources:
            retriever = self.vector_databases[source].as_retriever(search_type='similarity', search_kwargs={'k': 4})
            docs = retriever.get_relevant_documents(query)
            all_docs.extend(docs)
        
        return all_docs

    async def aget_relevant_documents(self, query: str) -> List[Document]:
        # Optional: Implement asynchronous retrieval if needed
        raise NotImplementedError("Asynchronous retrieval not implemented.")

# Function to format retrieved documents
def format_docs(docs: List[Document]) -> str:
    # Concatenate the contents of the documents
    formatted = '\n\n'.join([doc.page_content for doc in docs])
    return formatted

# Streamlit app
def main():
    # Apply custom CSS
    add_custom_css()

    # Sidebar content
    with st.sidebar:
        st.title("عن التطبيق")
        st.info("""
            هذا التطبيق يستخدم الذكاء الاصطناعي لتقديم تفسيرات للقرآن الكريم من مصادر متعددة.
            يمكنك طرح سؤالك وسيتم تزويدك بالإجابة المناسبة.
        """)

    # Use the provided API key
    GOOGLE_API_KEY = ''  # Replace with your actual API key

    # Configure Google Generative AI API Key
    genai.configure(api_key=GOOGLE_API_KEY)

    # Initialize the embeddings
    embeddings = SentenceTransformerEmbeddings(model_name='intfloat/multilingual-e5-small')

    # Load the FAISS vector stores
    @st.cache_resource(show_spinner=False)
    def load_vector_databases(faiss_db_dir: str, _embeddings: SentenceTransformerEmbeddings) -> Dict[str, FAISS]:
        loaded_databases = {}
        for source in ['ibno_katir', 'moyassar', 'alqurtubi']:
            faiss_path = os.path.join(faiss_db_dir, f"{source}_faiss.index")
            if os.path.exists(faiss_path):
                try:
                    vector_db = FAISS.load_local(faiss_path, _embeddings, allow_dangerous_deserialization=True)
                    loaded_databases[source] = vector_db
                except Exception as e:
                    st.error(f"Failed to load FAISS index for {source}: {e}")
            else:
                st.error(f"FAISS index for source {source} does not exist.")
        return loaded_databases

    faiss_db_dir = 'db/tafassir_db'
    vector_databases = load_vector_databases(faiss_db_dir, embeddings)

    # Initialize the hierarchical retriever
    hierarchical_retriever = HierarchicalRetriever(vector_databases=vector_databases)

    # Define the prompt template
    prompt_template = PromptTemplate(
        input_variables=["context", "question"],
        template="""أنت مساعد ذكي ومتخصص في تفسير القرآن. إذا ذُكر في السؤال تفسير معين، فاستخدم ذلك التفسير فقط للإجابة على السؤال. وإذا لم يُذكر تفسير محدد، فقدم الإجابة باستخدام التفاسير الثلاثة التالية، مع ذكر تفسير كل منهم بشكل منفصل:

1. تفسير الميسر
2. تفسير ابن كثير
3. تفسير القرطبي

السؤال: {question}

السياق: {context}

الإجابة:"""
    )

    # Initialize the Language Model (Google Generative AI)
    llm = ChatGoogleGenerativeAI(model='gemini-pro', google_api_key=GOOGLE_API_KEY)

    # Create an LLMChain with the prompt and the language model
    llm_chain = LLMChain(
        llm=llm,
        prompt=prompt_template,
        output_key="answer",
        output_parser=StrOutputParser()
    )

    # Initialize session state for chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []

    # Main content area
    with st.container():
        st.markdown("<div class='main-content'>", unsafe_allow_html=True)

        st.title("🕌 مساعد التفسير الذكي")

        # Display chat messages from history
        for message in st.session_state.chat_history:
            if message['role'] == 'user':
                st.markdown(f"<div class='user-message'>{message['content']}</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='bot-message'>{message['content']}</div>", unsafe_allow_html=True)

        # Text input for the user's query with placeholder text
        query = st.text_input("💬 أدخل سؤالك هنا:", key="input_field", placeholder="ما تفسير الآية {إياك نعبد وإياك نستعين}؟")

        # Add a button to submit the query
        if st.button("إرسال السؤال"):
            if query:
                # Add user's message to chat history
                st.session_state.chat_history.append({'role': 'user', 'content': query})

                # Process the query and get the answer
                answer = process_query(query, hierarchical_retriever, llm_chain)

                # Add assistant's response to chat history
                st.session_state.chat_history.append({'role': 'assistant', 'content': answer})

                # Rerun the app to display new messages
                st.experimental_rerun()

        st.markdown("</div>", unsafe_allow_html=True)

# Function to process the query
def process_query(query, retriever, llm_chain):
    try:
        # Step 1: Retrieve relevant documents
        retrieved_docs = retriever.get_relevant_documents(query)
        if not retrieved_docs:
            return "لم يتم العثور على تفسيرات ذات صلة."

        # Step 2: Format the documents
        context = format_docs(retrieved_docs)

        # Step 3: Prepare the prompt
        prompt_input = {
            "context": context,
            "question": query
        }

        # Step 4: Generate the answer
        answer = llm_chain.run(prompt_input)

        return answer

    except OutputParserException as e:
        return f"حدث خطأ في معالجة الإجابة: {e}"
    except Exception as e:
        return f"حدث خطأ أثناء معالجة سؤالك: {e}"

# Run the app
if __name__ == "__main__":
    main()

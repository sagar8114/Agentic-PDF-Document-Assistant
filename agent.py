from dotenv import load_dotenv
from langchain_groq import ChatGroq

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    SystemMessage
)
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode
from typing import Annotated, Sequence, TypedDict, List, Literal
from langchain_community.document_loaders import PyPDFLoader
from langchain_chroma import Chroma
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pydantic import BaseModel, Field


class model_output_parser(BaseModel):
    answer: Literal["yes", "no"] = Field(
        description="yes if the generated answer is backed by the document, no if the generated output is not backed by the document"
    )


# Setting up the environment and initializing the ChatGroq model
print("Starting the app...")
load_dotenv()
print("Environment variables loaded.")
llm = ChatGroq(model="llama-3.1-8b-instant", temperature=0.7)
print("ChatGroq model initialized.")

# importing file and creating a vector store
print("Loading PDF document...")
loader = PyPDFLoader("temp.pdf")
docs = loader.load()
print("PDF document loaded.")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
splits = text_splitter.split_documents(docs)

embeddings_model = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},  # Use "cuda" if you have a GPU
    encode_kwargs={"normalize_embeddings": True},
)


vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings_model)
db_retriever = vectorstore.as_retriever(search_kwargs={"k": 5})


# Creating Agent


class AgentState(TypedDict):
    question: str
    document: List[str]
    generation: str
    needs_rewrite: bool
    is_pdf_query: bool


def ask_question(state: AgentState) -> AgentState:
    """Prompts the user for a question and stores it in the state."""
    if state.get("question"):
        q = input(
            "Question was not related to Document Search. Try again!\nEnter a query: "
        )
    # else:
    #     q = input("\nEnter a query: ")
    return {"question": q, "needs_rewrite": False}


def query_analyser(state: AgentState) -> str:
    """Classifies question in pdf_search or general query"""
    system_input = SystemMessage(content="""
                      You are a routing bot that decides if a user's question needs to be answered by searching a provided document/PDF.
                      Rules for Classification:
                      - Output "yes" if the user mentions words like "document", "pdf", "file", "text", or asks to "search for" ,"summarize", or "find topics" or askes some questions containing 'what','how','when','whom',etc.
                      - Output "no" ONLY if it is a casual greeting (e.g., "What is the capital of France?", "Write a python script", "Hello", etc.).
                      Give output strictly in yes or no only.""")
    response = llm.invoke(
        [system_input] + [HumanMessage(content=str(state["question"]))]
    )
    if "yes" in str(response.content).strip().lower():
        state["is_pdf_query"] = True
        return "yes"
    else:
        state["is_pdf_query"] = False
        return "no"


def retriever(state: AgentState) -> AgentState:
    """Retrieves relevant documents using the pre-built VectorDB."""
    query = state["question"]

    print(f"Retrieving documents for: {query}")

    # The db_retriever automatically embeds the query and does the similarity search
    retrieved_docs = db_retriever.invoke(query)

    # Langchain returns Document objects, so we extract the text content to store in our state
    doc_texts = [doc.page_content for doc in retrieved_docs]

    print(f"Retrieved {len(doc_texts)} documents")
    return {"document": doc_texts}


def doc_grader(state: AgentState) -> AgentState:
    """Filterouts the irrelivent info from doc that is not related to querry"""
    print("Grading retrieved documents...")
    if not state["document"]:
        return state
    filtered_doc = []
    for doc in state["document"]:
        system_input = SystemMessage(
            content="""
                      You gets a user query and the document as input.
                      you have to classify whether the document contains the relavent info for the query or not.
                      read all the content of the document very carefully.
                      Give output in 'yes' or 'no' only
                      your output must contain yes or no based on the classification you do"""
        )
        response = llm.invoke(
            [system_input]
            + [
                HumanMessage(
                    content=f"query:{str(state['question'])}\n document:{str(doc)}"
                )
            ]
        )
        if "yes" in str(response.content).strip().lower():
            filtered_doc.append(doc)
    # state['document']=filtered_doc
    print(f"Found {len(filtered_doc)} relevant documents...")
    return {"document": filtered_doc}


def generator(state: AgentState) -> AgentState:
    """Generates output from the filtered document using the user query"""
    print("Generating response...")
    if not state["document"]:
        state["generation"] = "I don't have relevent information about the query"
        return state

    system_prompt = """You are an assistant that takes a user query and document as an input.
                    You have to use only the document to answer the query.
                    if you dont know the answer just say you dont know."""
    if state.get("needs_rewrite"):
        system_prompt += """\nWARNING: Your previous answer was flagged for hallucination.
                            You MUST stick strictly to the facts in the provided document and avoid making up ANY information."""
    system_input = SystemMessage(content=system_prompt)

    response = llm.invoke(
        [system_input]
        + [
            HumanMessage(
                content=f"query:{str(state['question'])}\ndocument:{str(state['document'])}"
            )
        ]
    )
    return {"generation": str(response.content), "needs_rewrite": False}


def hallucination_checker(state: AgentState) -> AgentState:
    """Uses LLM to check whether the generated output is hallucinated or not"""
    print("--- Checking Hallucinations... ---")

    if not state.get("document"):
        print(f"AI: {state.get('generation')}")
        return {"needs_rewrite": False}

    parser = JsonOutputParser(pydantic_object=model_output_parser)
    system_input = SystemMessage(content=f"""
        You are an auditor.
        Look at given source documents and the generated answer. Is the answer is generated by the info provided in the document?
        Format instructions:    {parser.get_format_instructions()}""")

    content_str = (
        f"Document: {str(state['document'])}\nGeneration: {str(state['generation'])}"
    )
    response = llm.invoke([system_input] + [HumanMessage(content=content_str)])
    print(f"\nIs reponse backed by document?: {response.content}\n")
    if "no" in str(response.content).strip().lower():
        print("-> Hallucination detected, initiating rewrite...")
        return {"needs_rewrite": True}

    print(f"No Hallucinations found...\n\nAI: {state['generation']}\n\n")
    return {"needs_rewrite": False}


# Creating the StateGraph and adding nodes
graph = StateGraph(AgentState)

graph.add_node("ask_question", ask_question)
graph.add_node("query_analyser", lambda x: x)
graph.add_node("retriever", retriever)
graph.add_node("generator", generator)
graph.add_node("document_grader", doc_grader)
graph.add_node("hallucination_checker", hallucination_checker)

graph.set_entry_point("ask_question")

# Mapping the flow of the agent
graph.add_edge(START, "ask_question")
graph.add_edge("ask_question", "query_analyser")
graph.add_conditional_edges(
    "query_analyser", query_analyser, {"yes": "retriever", "no": "ask_question"}
)
graph.add_edge("retriever", "document_grader")
graph.add_edge("document_grader", "generator")
graph.add_edge("generator", "hallucination_checker")
graph.add_conditional_edges(
    "hallucination_checker",
    lambda x: x["needs_rewrite"],
    {False: END, True: "generator"},
)

app = graph.compile()

# invoking the graph
while True:
    app.invoke(
        {"question": "search for the stock market crash date in the document", "document": [], "generation": "", "needs_rewrite": False}
    )
    input("Press Enter to ask another question or Ctrl+C to exit...")

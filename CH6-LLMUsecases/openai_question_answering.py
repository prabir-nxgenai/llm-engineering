# Same question-answering example as question_answering.py, but the LLM is called
# through the OpenAI API using LangChain's ChatOpenAI wrapper.
#
# IMPORTANT: the OPENAI_API_KEY environment variable must be set before running this script.
#   Linux/macOS:  export OPENAI_API_KEY="sk-..."
#   Windows:      set OPENAI_API_KEY=sk-...
# Never hard-code the key in this file.

import os

# Import Required Modules
from langchain_core.prompts import PromptTemplate  # For creating structured prompts with variables
from langchain_core.output_parsers import StrOutputParser  # To return the answer as plain text
from langchain_openai.chat_models import ChatOpenAI  # To call an OpenAI chat model

# OPENAI_API_KEY must be present in the environment. Fail early with a clear message.
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Export it in your environment and run again.")


# Initialize the OpenAI Model
# - 'model' specifies the OpenAI model name (same model used in openai_python_library.py)
llm = ChatOpenAI(model="gpt-6-luna")


# Define the Question-Answering Prompt Template
# Create a PromptTemplate that accepts two variables: 'context' and 'question'
# - 'context' provides background information to help the model answer accurately
# - 'question' is the query that the model will attempt to answer
qa_prompt = PromptTemplate(
    input_variables=["context", "question"],  # Declare the placeholders needed
    template="Given the following context: {context} \nAnswer the question: {question}"  # Template structure
)


# Build the Question-Answering Chain
# Link the prompt to the model using LangChain's piping syntax (| operator)
# - The chain formats the inputs into a full prompt, sends it to the model,
#   and returns the answer as a plain string
qa_chain = qa_prompt | llm | StrOutputParser()


# Define Context and Question
# Context: The background information that will assist the model in answering
context = (
    "LangChain is an open-source Python framework designed to simplify the development of applications powered by large language models (LLMs). "
    "It provides a suite of tools for constructing complex workflows by combining LLMs with external data sources, APIs, memory management, and user inputs. "
    "LangChain enables developers to build sophisticated chains, agents, retrieval-augmented generation (RAG) pipelines, and conversational agents. "
    "By modularizing components like prompt templates, document loaders, and vector stores, it makes LLM-powered apps easier to build, debug, and deploy. "
    "It also promotes responsible AI practices by encouraging grounded responses based on trusted documents, reducing hallucination risks. "
    "LangChain has quickly become a go-to toolkit for startups, enterprises, and researchers exploring real-world LLM applications across industries like education, healthcare, and finance."
)


# Question: What we want to ask the model, based on the provided context
question = "What is LangChain?"


# Invoke the Chain to Generate the Answer
# Run the chain by passing a dictionary that maps variables to their actual values
# - 'invoke' triggers the flow: formatting → model call → response
answer = qa_chain.invoke({"context": context, "question": question})


# Output the Result
# Print the model's answer to the console
print("Answer:", answer)

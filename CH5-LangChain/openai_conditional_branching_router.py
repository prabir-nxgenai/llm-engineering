# Same conditional-routing example as conditional_branching_router.py, but the LLM is called
# through the OpenAI API using LangChain's ChatOpenAI wrapper.
#
# IMPORTANT: the OPENAI_API_KEY environment variable must be set before running this script.
#   Linux/macOS:  export OPENAI_API_KEY="sk-..."
#   Windows:      set OPENAI_API_KEY=sk-...
# Never hard-code the key in this file.

import os

# Import necessary modules
from langchain_core.prompts import ChatPromptTemplate  # For creating structured prompt templates
from langchain_core.output_parsers import StrOutputParser
from langchain_openai.chat_models import ChatOpenAI  # Interface to call an OpenAI chat model
from langchain_core.runnables import RunnableBranch  # For conditional branching based on model output

# OPENAI_API_KEY must be present in the environment. Fail early with a clear message.
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Export it in your environment and run again.")

# Initialize the Model
# - 'model' specifies the OpenAI model name (same model used in openai_python_library.py)
llm = ChatOpenAI(model="gpt-6-luna")


# Define Prompt Templates for Different Product Types
# Template for products related to MEAT
meat_product_template = ChatPromptTemplate.from_messages([
    ("system", "You are a grocery store assistant."),
    ("human", "Direct the shopper to the meat department if she is looking for meat products: {product}.")
])

# Template for products related to VEGETABLES
vegetable_product_template = ChatPromptTemplate.from_messages([
    ("system", "You are a grocery store assistant."),
    ("human", "Direct the shopper to the vegetable department if she is looking for vegetables: {product}.")
])

# Template for products related to DAIRY
dairy_product_template = ChatPromptTemplate.from_messages([
    ("system", "You are a grocery store assistant."),
    ("human", "Direct the shopper to the dairy department if she is looking for dairy: {product}.")
])

# Default template for OTHER products (not meat, vegetable, or dairy)
customer_service_template = ChatPromptTemplate.from_messages([
    ("system", "You are a grocery store assistant."),
    ("human", "Direct the shopper to the customer service department if she is not looking for meat, vegetable or dairy: {product}.")
])

# Define Classification Prompt Template
# Template that asks the model to classify the customer's requested product
product_classification_template = ChatPromptTemplate.from_messages([
    ("system", "You are a grocery store assistant."),
    ("human", "Classify the customer product as meat, vegetable, dairy, or customer service: {product}.")
])

# Define Branches Based on Product Classification
# RunnableBranch handles conditional logic:
# Based on the classification, it routes the flow to the correct prompt and response chain
branches = RunnableBranch(
    (
        lambda x: "meat" in x,  # If 'meat' is in the model's classification
        meat_product_template | llm | StrOutputParser()
    ),
    (
        lambda x: "vegetable" in x,  # If 'vegetable' is in the model's classification
        vegetable_product_template | llm | StrOutputParser()
    ),
    (
        lambda x: "dairy" in x,  # If 'dairy' is in the model's classification
        dairy_product_template | llm | StrOutputParser()
    ),
    # Default branch (fallback if none of the above match)
    customer_service_template | llm | StrOutputParser()
)

# Define the Classification Chain
# First classify the product using the classification template
product_classification_chain = product_classification_template | llm | StrOutputParser()

# Chain together classification and branching
# 1. Classify the input
# 2. Based on the classification, follow the correct branch
chain = product_classification_chain | branches

# Simulate Conversations and Test Different Scenarios
# ----- Test 1: Meat Product -----
customer_request_meat = "Hi, I am looking for honey ham, where will I find it?"
result = chain.invoke({"product": customer_request_meat})
print("Meat Request: ", result)

# ----- Test 2: Vegetable Product -----
customer_request_vegetable = "Do you sell french cut beans?"
result = chain.invoke({"product": customer_request_vegetable})
print("Vegetable Request: ", result)

# ----- Test 3: Dairy Product -----
customer_request_dairy = "Hello, I need some greek yogurt, do you have any?"
result = chain.invoke({"product": customer_request_dairy})
print("Dairy Request: ", result)

# ----- Test 4: Default (Other Product) -----
customer_request_default = "Do you sell band-aid?"
result = chain.invoke({"product": customer_request_default})
print("Not Meat, Vegetable or Dairy Request: ", result)

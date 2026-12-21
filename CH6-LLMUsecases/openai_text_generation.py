# Same text-generation example as text_generation.py, but the LLM is called
# through the OpenAI API using LangChain's ChatOpenAI wrapper.
#
# IMPORTANT: the OPENAI_API_KEY environment variable must be set before running this script.
#   Linux/macOS:  export OPENAI_API_KEY="sk-..."
#   Windows:      set OPENAI_API_KEY=sk-...
# Never hard-code the key in this file.

import os

# Import Required Modules
from langchain_core.prompts import PromptTemplate  # To create structured prompt templates for the LLM
from langchain_core.output_parsers import StrOutputParser  # To return the story as plain text
from langchain_openai.chat_models import ChatOpenAI  # To call an OpenAI chat model

# OPENAI_API_KEY must be present in the environment. Fail early with a clear message.
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Export it in your environment and run again.")


# Initialize the OpenAI Model
# - 'model' specifies the OpenAI model name (same model used in openai_python_library.py)
llm = ChatOpenAI(model="gpt-6-luna")


# Define the Prompt Template for Story Generation
# Define a PromptTemplate that dynamically injects a 'topic' into a story request
# - 'input_variables' defines which variables will be passed into the template
# - 'template' defines the text structure where the variable {topic} will be inserted
prompt = PromptTemplate(
    input_variables=["topic"],  # The placeholder variable name expected when running the template
    template="Write a short story about {topic}."  # How the input will be framed when sent to the model
)


# Build the Generation Chain
# Create a LangChain Expression Language (LCEL) sequence
# - Pipe (|) connects the prompt to the model, then the output is parsed to plain text
generation_chain = prompt | llm | StrOutputParser()


# Execute the Chain to Generate Text
# Provide an input for the 'topic' variable and run the chain
# - 'invoke' triggers the pipeline to format the prompt and generate a response
#generated_text = generation_chain.invoke({"topic": "a cat who explores outer space"})
generated_text = generation_chain.invoke({"topic": "a bear who does not like honey!"})


# Output the Generated Text
# Print the generated short story to the console
print(generated_text)

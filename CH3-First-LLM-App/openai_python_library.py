# Same example as ollama_python_library.py, but the LLM is called through the OpenAI API
# using LangChain's ChatOpenAI wrapper.
#
# IMPORTANT: the OPENAI_API_KEY environment variable must be set before running this script.
#   Linux/macOS:  export OPENAI_API_KEY="sk-..."
# Never hard-code the key in this file.

import os

from langchain_openai.chat_models import ChatOpenAI

# OPENAI_API_KEY must be present in the environment. Fail early with a clear message.
if not os.getenv("OPENAI_API_KEY"):
    raise SystemExit("OPENAI_API_KEY is not set. Export it in your environment and run again.")

# Define a function to query the OpenAI model with a user prompt
def query_openai(prompt, model_name="gpt-6-luna"):
    """
    Sends a prompt to the specified OpenAI model and returns the response.

    Args:
        prompt (str): The user's input/question to send to the model.
        model_name (str): The OpenAI model to query.

    Returns:
        AIMessage: The model's response object (use .content for the text).
    """
    model = ChatOpenAI(model=model_name)

    # invoke() takes a plain string (treated as a single user message)
    # or a list of messages. It returns an AIMessage.
    return model.invoke(prompt)


# Test the function by asking "What is the capital of France?"
response = query_openai("What is the capital of France?")

# The text of the answer is in .content; the rest of the object holds metadata.
print(response.content)

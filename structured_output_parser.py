from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate

GOOGLE_API_KEY = "AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"

# 1️⃣ JSON Parser
parser = JsonOutputParser()

# 2️⃣ Prompt
prompt = PromptTemplate(
    template="""
    Explain the following concept in JSON format.

    Concept: {concept}

    Respond strictly in JSON with keys:
    - topic
    - difficulty
    - summary
    """,
    input_variables=["concept"],
)

# 3️⃣ LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY,
)

# 4️⃣ Chain
chain = prompt | llm | parser

# 5️⃣ Run
result = chain.invoke({"concept": "Binary Search"})

print(result)
print(type(result))

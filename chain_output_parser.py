from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

GOOGLE_API_KEY = "AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"

# 1️⃣ Prompt
prompt = PromptTemplate(
    template="Explain {topic} in one simple sentence.",
    input_variables=["topic"]
)

# 2️⃣ LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

# 3️⃣ Output Parser
parser = StrOutputParser()

# 4️⃣ Chain (THIS IS THE KEY)
chain = prompt | llm | parser

# 5️⃣ Invoke
result = chain.invoke({"topic": "Large Language Models"})

print(result)
print(type(result))

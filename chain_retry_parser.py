from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Any
import time

GOOGLE_API_KEY = "AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"

# 1️⃣ Define schema
class InterviewQA(BaseModel):
    question: str = Field(description="Interview question")
    answer: str = Field(description="Clear explanation")
    difficulty: str = Field(description="Easy, Medium, or Hard")

# 2️⃣ Parser
parser = PydanticOutputParser(pydantic_object=InterviewQA)

# 3️⃣ Prompt
prompt = PromptTemplate(
    template="""
    Answer the interview question clearly.

    Question: {question}

    {format_instructions}
    """,
    input_variables=["question"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    }
)

# 4️⃣ LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=GOOGLE_API_KEY
)

# 5️⃣ Base chain
chain = prompt | llm | parser

# 6️⃣ Manual retry wrapper (CORE IDEA 🔥)
def invoke_with_retry(
    chain,
    input_data: dict,
    max_retries: int = 3,
    delay: float = 1.0
) -> Any:
    last_error = None

    for attempt in range(1, max_retries + 1):
        try:
            print(f"Attempt {attempt}")
            return chain.invoke(input_data)
        except Exception as e:
            last_error = e
            print(f"Retrying due to error: {e}")
            time.sleep(delay)

    raise last_error


# 7️⃣ Run
if __name__ == "__main__":
    result = invoke_with_retry(
        chain,
        {"question": "What is bias-variance tradeoff?"}
    )

    print("\nFinal Output:")
    print(result)
    print(type(result))

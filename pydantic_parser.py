from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from pydantic import BaseModel, Field

# 🔐 PUT YOUR REAL KEY HERE
GOOGLE_API_KEY = "AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"

# 1️⃣ Schema
class ProductReview(BaseModel):
    product_name: str = Field(description="Name of the product")
    sentiment: str = Field(description="Positive, Negative, or Neutral")
    summary: str = Field(description="Short summary of the review")

# 2️⃣ Parser
parser = PydanticOutputParser(pydantic_object=ProductReview)

# 3️⃣ Prompt
prompt = PromptTemplate(
    template="""
    Analyze the review and return structured output.

    Review:
    {review}

    {format_instructions}
    """,
    input_variables=["review"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

# 4️⃣ Gemini LLM (KEY PASSED EXPLICITLY ✅)
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key="AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"
)

# 5️⃣ Chain
chain = prompt | llm | parser

# 6️⃣ Run
result = chain.invoke({
    "review": "The iPhone 15 has an excellent camera but average battery life."
})

print(result)

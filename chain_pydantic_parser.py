from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

GOOGLE_API_KEY = "AIzaSyA8AvNwLagNZGaI1GWnJ3XdQwwQc3_bMho"

# 1️⃣ Schema
class ConceptExplanation(BaseModel):
    topic: str = Field(description="Topic name")
    definition: str = Field(description="Clear definition")
    difficulty: str = Field(description="Easy, Medium, or Hard")
    example: str = Field(description="Simple example")

def build_chain():
    parser = PydanticOutputParser(pydantic_object=ConceptExplanation)

    prompt = PromptTemplate(
        template="""
        Explain the concept clearly.

        Concept: {concept}

        {format_instructions}
        """,
        input_variables=["concept"],
        partial_variables={
            "format_instructions": parser.get_format_instructions()
        }
    )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=GOOGLE_API_KEY
    )

    return prompt | llm | parser


if __name__ == "__main__":
    chain = build_chain()
    result = chain.invoke({"concept": "Overfitting in Machine Learning"})
    print(result)
    print(type(result))

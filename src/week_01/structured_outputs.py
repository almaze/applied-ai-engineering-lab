import os
from dotenv import load_dotenv
from google import genai
from google.genai import types
from typing import Literal
from pydantic import BaseModel, Field, ValidationError

load_dotenv()


class TransactionClassification(BaseModel):
    transaction: str = Field(min_length=3)

    category: Literal[
        "Travel",
        "Office Supplies",
        "Utilities",
        "Professional Services",
        "Equipment",
        "Other",
    ]

    confidence: float = Field(ge=0.0, le=1.0)

    reasoning: str = Field(min_length=10)


def classify_transaction(transaction: str) -> TransactionClassification:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY was not found.")

    client = genai.Client(api_key=api_key)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=f"""
            Classify the following financial transaction:
            Transaction: {transaction}
            Select exactly one category from this approved list:
            - Travel
            - Office Supplies
            - Utilities
            - Professional Services
            - Equipment
            - Other
            Classification requirements:
            1. Select only from the six approved categories.
            2. Do not create new categories.
            3. Provide a confidence score between 0 and 1.
            4. Explain briefly why the transaction belongs to the selected category.
            5. If the transaction is ambiguous or insufficiently described,
               use Other and explain the uncertainty.
            """,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
            response_schema=TransactionClassification,
        ),
    )

    if response.parsed is None:
        raise ValueError("Gemini did not return a parsed response.")

    return response.parsed


if __name__ == "__main__":
    transaction = "Annual subscription for cloud hosting services"

    result = classify_transaction(transaction)

    print("\nGEMINI STRUCTURED RESPONSE")
    print(result.model_dump_json(indent=2))

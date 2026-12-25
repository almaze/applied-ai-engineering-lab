import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found.")

client = genai.Client(api_key=api_key)

MODEL = "gemini-3.5-flash-lite"

CATEGORIES = [
    "Travel",
    "Office Supplies",
    "Utilities",
    "Professional Services",
    "Equipment",
    "Other",
]

transactions = [
    "Flight ticket for regional business meeting",
    "Purchase of printer paper and toner",
    "Monthly electricity bill",
    "Payment for external legal advisory services",
    "Purchase of desktop computers",
    "Annual cloud hosting subscription",
    "Staff hotel accommodation during business travel",
    "Purchase of office chairs",
    "Monthly internet subscription",
    "Payment for statutory audit services",
    "Purchase of company vehicles",
    "Restaurant expense for client entertainment",
    "Office cleaning services",
    "Purchase of accounting software licence",
    "Unspecified payment to a supplier",
]


def classify_transaction(description: str) -> str:

    prompt = f"""
    You are a financial transaction classification assistant.

    TASK:
    Classify the transaction into exactly one approved category.

    APPROVED CATEGORIES:
    {CATEGORIES}

    TRANSACTION:
    {description}

    RULES:
    1. Return exactly one category from the approved list.
    2. Do not invent categories.
    3. Do not invent missing transaction information.
    4. If the description is ambiguous or insufficient,
       classify it as Other.
    5. Return only the category name.
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1
        ),
    )

    result = (response.text or "").strip()

    if result not in CATEGORIES:
        return "INVALID_MODEL_OUTPUT"

    return result


if __name__ == "__main__":

    print("FINANCIAL TRANSACTION CLASSIFICATION")
    print("=" * 65)

    for index, transaction in enumerate(transactions, start=1):

        category = classify_transaction(transaction)

        print(f"\n{index}. Transaction: {transaction}")
        print(f"   Classification: {category}")
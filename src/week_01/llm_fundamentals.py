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

scenario = """
Supplier: ABC Technologies
Invoice amount: NGN 1,250,000
Purchase order amount: NGN 1,000,000
Description: Supply of computer equipment.
"""

prompts = {
    "Basic prompt": f"""
    Analyse this financial transaction.

    {scenario}
    """,

    "Detailed prompt": f"""
    You are a financial transaction analyst.

    Analyse the following transaction:
    {scenario}

    Identify:
    1. The invoice amount.
    2. The purchase order amount.
    3. The difference between both amounts.
    4. Whether a discrepancy exists.
    5. A brief explanation of the discrepancy.

    Do not invent missing information.
    """,

    "Constrained prompt": f"""
    You are a financial transaction analyst.

    Analyse this transaction:
    {scenario}

    Return your answer using exactly these headings:

    Invoice Amount:
    Purchase Order Amount:
    Reported Variance:
    Discrepancy Status:
    Explanation:

    Do not invent missing information.
    Do not assume the discrepancy has been approved.
    """
}

for name, prompt in prompts.items():

    print("\n" + "=" * 60)
    print(name.upper())
    print("=" * 60)

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.2
        )
    )

    print(response.text)

    usage = response.usage_metadata

    if usage:
        print("\nToken Usage:")
        print(f"Input tokens: {usage.prompt_token_count}")
        print(f"Output tokens: {usage.candidates_token_count}")
        print(f"Total tokens: {usage.total_token_count}")
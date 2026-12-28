
import os
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. INITIALIZE GEMINI CLIENT
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY was not found.")

client = genai.Client(api_key=api_key)


# --------------------------------------------------
# 2. DEFINE PYDANTIC MODELS
# --------------------------------------------------

class FinancialTransaction(BaseModel):
    description: str = Field(min_length=5)
    vendor: str = Field(min_length=2)
    amount: float = Field(gt=0)
    currency: str = "NGN"


class TransactionAnalysis(BaseModel):
    transaction_summary: str = Field(min_length=10)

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

    vendor_verified: bool

    requires_review: bool


# --------------------------------------------------
# 3. SIMULATED VENDOR DATABASE
# --------------------------------------------------

vendors = {
    "Amazon Web Services": {
        "vendor_id": "VEN-001",
        "status": "Active",
    },
    "Microsoft": {
        "vendor_id": "VEN-002",
        "status": "Active",
    },
    "ABC Technologies Ltd": {
        "vendor_id": "VEN-003",
        "status": "Inactive",
    },
}


# --------------------------------------------------
# 4. VENDOR VERIFICATION FUNCTION
# --------------------------------------------------

def verify_vendor(vendor_name: str) -> dict:
    vendor = vendors.get(vendor_name)

    if vendor is None:
        return {
            "vendor_name": vendor_name,
            "verified": False,
            "reason": "Vendor not found in the supplier register.",
        }

    return {
        "vendor_name": vendor_name,
        "vendor_id": vendor["vendor_id"],
        "verified": vendor["status"] == "Active",
        "status": vendor["status"],
    }


# --------------------------------------------------
# 5. DECLARE GEMINI FUNCTION TOOL
# --------------------------------------------------

verify_vendor_function = types.FunctionDeclaration(
    name="verify_vendor",
    description=(
        "Check whether a vendor exists in the supplier "
        "register and whether its account is active."
    ),
    parameters={
        "type": "OBJECT",
        "properties": {
            "vendor_name": {
                "type": "STRING",
                "description": "The exact name of the vendor to verify.",
            }
        },
        "required": ["vendor_name"],
    },
)

vendor_tool = types.Tool(
    function_declarations=[verify_vendor_function]
)


# --------------------------------------------------
# 6. MAIN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    # Create transaction input
    transaction = FinancialTransaction(
        description="Monthly cloud hosting subscription",
        vendor="Amazon Web Services",
        amount=150000,
        currency="NGN",
    )

    print("TRANSACTION INPUT")
    print(transaction.model_dump_json(indent=4))

    # Prepare the user prompt
    user_prompt = f"""
    Analyze the following financial transaction.

    Transaction details:
    Description: {transaction.description}
    Vendor: {transaction.vendor}
    Amount: {transaction.amount}
    Currency: {transaction.currency}

    Instructions:
    1. Classify the transaction using the approved categories.
    2. Use the verify_vendor tool to verify the vendor.
    3. Base vendor_verified on the actual tool result.
    4. Set requires_review to true if the vendor is not verified.
    5. Explain your classification and assessment.
    6. Do not claim that a transaction has been approved or paid.
    """

    # --------------------------------------------------
    # 7. FIRST GEMINI CALL: REQUEST FUNCTION CALLING
    # --------------------------------------------------

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=user_prompt,
        config=types.GenerateContentConfig(
            tools=[vendor_tool],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            ),
            temperature=0.1,
        ),
    )

    # --------------------------------------------------
    # 8. EXECUTE GEMINI'S FUNCTION REQUEST
    # --------------------------------------------------

    if response.function_calls:

        function_call = response.function_calls[0]

        print("\nFUNCTION REQUESTED")
        print("Function:", function_call.name)
        print("Arguments:", function_call.args)

        if function_call.name != "verify_vendor":
            raise ValueError(
                f"Unexpected function: {function_call.name}"
            )

        if not function_call.args:
            raise ValueError("Function arguments are missing.")

        # Execute the Python function
        vendor_result = verify_vendor(
            **function_call.args
        )

        print("\nFUNCTION RESULT")
        print(vendor_result)

        # Package the function result for Gemini
        function_response = types.Part.from_function_response(
            name=function_call.name,
            response=vendor_result,
        )

        # --------------------------------------------------
        # 9. SECOND GEMINI CALL: STRUCTURED ANALYSIS
        # --------------------------------------------------

        final_response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=user_prompt)
                    ],
                ),
                response.candidates[0].content,
                types.Content(
                    role="user",
                    parts=[function_response],
                ),
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,
                response_mime_type="application/json",
                response_schema=TransactionAnalysis,
            ),
        )

        # --------------------------------------------------
        # 10. VALIDATE AND DISPLAY FINAL ANALYSIS
        # --------------------------------------------------

        analysis = final_response.parsed

        if analysis is None:
            raise ValueError(
                "Gemini did not return a valid transaction analysis."
            )

        print("\nSTRUCTURED TRANSACTION ANALYSIS")
        print(analysis.model_dump_json(indent=4))

    else:
        print("Gemini did not request vendor verification.")
        print(response.text)

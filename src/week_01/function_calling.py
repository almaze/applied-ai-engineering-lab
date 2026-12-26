import os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

# Simulated invoice database
invoices = {
    "INV-2045": {
        "supplier": "ABC Technologies Ltd",
        "amount": 250000,
        "currency": "NGN",
        "status": "Pending Approval",
    },
    "INV-2046": {
        "supplier": "XYZ Consulting Ltd",
        "amount": 450000,
        "currency": "NGN",
        "status": "Paid",
    },
}


def get_invoice(invoice_id: str) -> dict:
    """Retrieve an invoice using its unique ID."""

    invoice = invoices.get(invoice_id)

    if invoice is None:
        return {
            "error": f"Invoice {invoice_id} was not found."
        }

    return {
        "invoice_id": invoice_id,
        **invoice,
    }

def main():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise ValueError("GEMINI_API_KEY was not found.")

    client = genai.Client(api_key=api_key)

    # 1. Define the function Gemini is allowed to request.
    get_invoice_function = types.FunctionDeclaration(
        name="get_invoice",
        description=(
            "Retrieve an invoice record using its unique invoice ID."
        ),
        parameters={
            "type": "OBJECT",
            "properties": {
                "invoice_id": {
                    "type": "STRING",
                    "description": "The unique invoice identifier.",
                }
            },
            "required": ["invoice_id"],
        },
    )

    # 2. Register the function as a tool.
    invoice_tool = types.Tool(
        function_declarations=[get_invoice_function]
    )

    # 3. Send the user's request to Gemini.
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=(
            "Look up invoice INV-2045 and tell me its current status."
        ),
        config=types.GenerateContentConfig(
            tools=[invoice_tool],
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            ),
            temperature=0.1,
        ),
    )

    # 4. Inspect and execute Gemini's function request.
    if response.function_calls:
        for function_call in response.function_calls:

            print("\nFUNCTION REQUESTED")
            print("Function:", function_call.name)
            print("Arguments:", function_call.args)

            if function_call.name == "get_invoice":
                invoice_id = function_call.args["invoice_id"]

                # Execute the Python function.
                invoice_result = get_invoice(invoice_id)

                print("\nFUNCTION EXECUTION RESULT")
                print(invoice_result)

                # 5. Return the function result to Gemini.
                function_response = types.Part.from_function_response(
                    name=function_call.name,
                    response=invoice_result,
                )

                final_response = client.models.generate_content(
                    model="gemini-3.5-flash-lite",
                    contents=[
                        response.candidates[0].content,
                        types.Content(
                            role="user",
                            parts=[function_response],
                        ),
                    ],
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                    ),
                )

                print("\nGEMINI FINAL RESPONSE")
                print(final_response.text)

            else:
                print("Unrecognised function requested:", function_call.name)

    else:
        print("No function call was requested.")
        print("Response:", response.text)

if __name__ == "__main__":
    main()
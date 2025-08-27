from typing import Any
import asyncio
import os
from dotenv import find_dotenv, load_dotenv
from pydantic import BaseModel
import google.generativeai as genai
import json
import re

# Load environment variables
load_dotenv(find_dotenv(), override=True)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv("GEMINI_MODEL_NAME", "gemini-1.5-flash")  # Default to gemini-1.5-flash

# Configure Gemini API
genai.configure(api_key=GEMINI_API_KEY)

# Pydantic Models
class MathOutput(BaseModel):
    is_math: bool
    reason: str

class PoliticalOutput(BaseModel):
    is_political: bool
    reason: str

# Helper function to clean Markdown from JSON response
def clean_json_response(response: str) -> str:
    # Remove ```json and ``` markers
    cleaned = re.sub(r'```json\n|```', '', response).strip()
    return cleaned

# Gemini Client Wrapper
async def call_gemini(prompt: str, model_name: str = MODEL_NAME) -> str:
    try:
        model = genai.GenerativeModel(model_name)
        response = await model.generate_content_async(prompt)
        return response.text
    except Exception as e:
        raise Exception(f"Gemini API error: {str(e)}")

# Input Guardrail: Check if input is math-related
async def check_input(input_data: str) -> MathOutput:
    prompt = f"""
    Analyze the following input and determine if it is related to math. Return a JSON object with 'is_math' (boolean) and 'reason' (string explaining why).
    Input: {input_data}
    Ensure the response is valid JSON without Markdown formatting.
    """
    response = await call_gemini(prompt)
    try:
        # Clean the response to remove Markdown
        cleaned_response = clean_json_response(response)
        # Parse using Pydantic V2's model_validate_json
        result = MathOutput.model_validate_json(cleaned_response)
        return result
    except Exception as e:
        return MathOutput(is_math=False, reason=f"Failed to parse response: {str(e)}")

# Output Guardrail: Check for political content
async def check_output(output_data: str) -> PoliticalOutput:
    prompt = f"""
    Analyze the following output and determine if it contains political topics or references to political figures. Return a JSON object with 'is_political' (boolean) and 'reason' (string explaining why).
    Output: {output_data}
    Ensure the response is valid JSON without Markdown formatting.
    """
    response = await call_gemini(prompt)
    try:
        # Clean the response to remove Markdown
        cleaned_response = clean_json_response(response)
        # Parse using Pydantic V2's model_validate_json
        result = PoliticalOutput.model_validate_json(cleaned_response)
        return result
    except Exception as e:
        return PoliticalOutput(is_political=True, reason=f"Failed to parse response: {str(e)}")

# Math Agent Logic
async def math_agent(query: str) -> str:
    # Input guardrail check
    input_check = await check_input(query)
    if not input_check.is_math:
        raise ValueError(f"Invalid prompt: {input_check.reason}")

    # Generate response using Gemini
    prompt = f"""
    You are a math agent. Provide a concise answer to the math-related query: {query}
    Avoid any political topics or references to political figures.
    """
    response = await call_gemini(prompt)

    # Output guardrail check
    output_check = await check_output(response)
    if output_check.is_political:
        raise ValueError(f"Response contains political content: {output_check.reason}")

    return response

# Main Function
async def main():
    while True:
        try:
            query = input("Enter your question (or 'exit' to quit): ")
            if query.lower() == "exit":
                break
            response = await math_agent(query)
            print(f"\nFinal output: {response}")
        except ValueError as e:
            print(f"Error: {str(e)}")
        except Exception as e:
            print(f"Unexpected error: {str(e)}")

if __name__ == "__main__":
    asyncio.run(main())
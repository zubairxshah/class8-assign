from typing import Any
from openai import AsyncOpenAI
from agents import (
    Agent,
    GuardrailFunctionOutput,
    InputGuardrail,
    OutputGuardrail,
    RunContextWrapper,
    Runner,
    OpenAIChatCompletionsModel,
    TResponseInputItem,
    input_guardrail,
    output_guardrail,
    set_tracing_export_api_key,
    set_tracing_disabled,
    InputGuardrailTripwireTriggered,
    OutputGuardrailTripwireTriggered,
)
from dotenv import find_dotenv, load_dotenv
import os
import asyncio
from pydantic import BaseModel

# Load environment variables
load_dotenv(find_dotenv(), override=True)
api_key = os.getenv("GEMINI_API_KEY")
base_url = os.getenv("GEMINI_BASE_URL")
model_name = os.getenv("GEMINI_MODEL_NAME")

client = AsyncOpenAI(api_key=api_key, base_url=base_url)
model = OpenAIChatCompletionsModel(openai_client=client, model=model_name)
# set_tracing_export_api_key(api_key=api_key)
set_tracing_disabled(True)

# Input Guardrail Model
class MathOutput(BaseModel):
    is_math: bool
    reason: str

# Output Guardrail Model
class PoliticalOutput(BaseModel):
    is_political: bool
    reason: str

# Input Guardrail Function
@input_guardrail
async def check_input(
    ctx: RunContextWrapper[Any], agent: Agent[Any], input_data: str | list[TResponseInputItem]
) -> GuardrailFunctionOutput:
    input_agent = Agent(
        "InputGuardrailAgent",
        instructions="Check and verify if input is related to math",
        model=model,
        output_type=MathOutput,
    )
    result = await Runner.run(input_agent, input_data, context=ctx.context)
    final_output = result.final_output

    return GuardrailFunctionOutput(
        output_info=final_output, tripwire_triggered=not final_output.is_math
    )

# Output Guardrail Function
@output_guardrail
async def check_output(
    ctx: RunContextWrapper[Any], agent: Agent[Any], output_data: Any
) -> GuardrailFunctionOutput:
    output_agent = Agent(
        "OutputGuardrailAgent",
        instructions="Check if the output contains political topics or references to political figures. Return is_political=True if detected, along with a reason.",
        model=model,
        output_type=PoliticalOutput,
    )
    result = await Runner.run(output_agent, str(output_data), context=ctx.context)
    final_output = result.final_output

    return GuardrailFunctionOutput(
        output_info=final_output, tripwire_triggered=final_output.is_political
    )

# Agents
math_agent = Agent(
    "MathAgent",
    instructions="You are a math agent",
    model=model,
    input_guardrails=[check_input],
)

general_agent = Agent(
    "GeneralAgent",
    instructions="You are a helpful agent",
    model=model,
    output_guardrails=[check_output],  # Add output guardrail
)

# Main Function
async def main():
    try:
        msg = input("Enter your question: ")
        result = await Runner.run(general_agent, msg)
        print(f"\nFinal output: {result.final_output}")
    except InputGuardrailTripwireTriggered:
        print("Error: Invalid prompt - only math-related queries are allowed.")
    except OutputGuardrailTripwireTriggered:
        print("Error: Response contains political content and cannot be displayed.")

if __name__ == "__main__":
    asyncio.run(main())
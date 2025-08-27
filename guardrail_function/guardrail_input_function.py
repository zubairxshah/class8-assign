from agents import input_guardrail, RunContextWrapper, GuardrailFunctionOutput, Runner
from my_agent.guardrail_agent import guardrial_agent
from hotel_info.hotels import hotels

from hotel_utils import extract_hotel_name

@input_guardrail
async def guardrial_input_function(ctx: RunContextWrapper, agent, input):
    # Check if query is hotel-related using the guardrail agent
    result = await Runner.run(guardrial_agent, input=input, context=ctx.context)
    
    # Allow the query if it's about hotels (even general hotel queries)
    return GuardrailFunctionOutput(
        output_info=result.final_output,
        tripwire_triggered=not result.final_output.is_query_about_valid_hotel
    )
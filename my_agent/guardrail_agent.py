from agents import Agent
from my_config.gemini_config import MODEL
from data_schema.myDataSchema import MyDataType

guardrial_agent = Agent(
    name="Guardrail Agent for Hotels",
    instructions="""
    Check if the user query is related to hotels, hotel booking, room availability, hotel services, or general hotel information.
    Return is_query_about_valid_hotel=True for ANY hotel-related query.
    Examples of valid queries: 'available hotels', 'room booking', 'hotel information', 'Hotel Sannata rooms', etc.
    """,
    model=MODEL,
    output_type=MyDataType
)
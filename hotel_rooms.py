from typing import Any
from openai import AsyncOpenAI
from agents import Agent, Runner, OpenAIChatCompletionsModel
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

# Hotel Data Structure
class HotelInfo(BaseModel):
    name: str
    location: str
    rooms_available: int
    price_per_night: float
    amenities: list[str]

# Sample Hotel Data
HOTELS = [
    HotelInfo(
        name="Ocean Breeze",
        location="Miami, FL",
        rooms_available=10,
        price_per_night=150.0,
        amenities=["pool", "wifi", "beach access"],
    ),
    HotelInfo(
        name="Mountain Retreat",
        location="Aspen, CO",
        rooms_available=5,
        price_per_night=200.0,
        amenities=["ski access", "fireplace", "spa"],
    ),
]

# Dynamic Instructions
def get_dynamic_instructions(hotel_data: list[HotelInfo]) -> str:
    hotel_details = "\n".join(
        f"Hotel: {h.name}, Location: {h.location}, Rooms Available: {h.rooms_available}, "
        f"Price per Night: ${h.price_per_night}, Amenities: {', '.join(h.amenities)}"
        for h in hotel_data
    )
    return f"""
    You are a hotel booking assistant. Use the following hotel information to answer user queries or process bookings:
    {hotel_details}
    
    - Respond to queries about hotel details (e.g., location, price, amenities).
    - For booking requests, check room availability and confirm if possible.
    - If the user specifies a hotel name, provide information or process actions for that hotel only.
    - If no hotel is specified, list all available hotels.
    """

# Hotel Agent
hotel_agent = Agent(
    "HotelAgent",
    instructions=get_dynamic_instructions(HOTELS),
    model=model,
)

# Main Function
async def main():
    while True:
        query = input("Enter your query (e.g., 'Tell me about Ocean Breeze' or 'Book a room at Mountain Retreat') or 'exit' to quit: ")
        if query.lower() == "exit":
            break
        result = await Runner.run(hotel_agent, query)
        print(f"\nResponse: {result.final_output}")

if __name__ == "__main__":
    asyncio.run(main())
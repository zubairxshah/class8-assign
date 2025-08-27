from agents import Runner, set_tracing_disabled, InputGuardrailTripwireTriggered
from my_agent.hotel_assistant import hotel_assistant

set_tracing_disabled(True)

def main():
    print("🏨 Welcome to Hotel Booking Assistant!")
    print("Ask me about Hotel Sannata, Hotel Serenity, or Hotel Grande")
    print("Type 'quit' to exit\n")
    
    # Context will be maintained automatically by Runner
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'bye']:
                print("Thank you for using Hotel Booking Assistant!")
                break
                
            if not user_input:
                continue
                
            res = Runner.run_sync(
                starting_agent=hotel_assistant,
                input=user_input
            )
            
            print(f"Assistant: {res.final_output}\n")
            
        except InputGuardrailTripwireTriggered as e:
            print(f"Sorry: {e}\n")
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}\n")

if __name__ == "__main__":
    main()
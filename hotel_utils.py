from hotel_info.hotels import hotels

def extract_hotel_name(query):
    """Extract the hotel name from the user's query."""
    query = query.lower()
    for hotel_name in hotels.keys():
        if hotel_name.lower() in query:
            return hotel_name
    return None
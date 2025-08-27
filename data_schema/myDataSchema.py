from pydantic import BaseModel

class MyDataType(BaseModel):
    is_query_about_valid_hotel: bool
    details: str
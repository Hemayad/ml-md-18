from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field, EmailStr, ConfigDict
from typing import Literal
from re import fullmatch
app = FastAPI(
     title="Student Registration API",
     description="API with rigorous Pydantic validation",
     version="1.0"
)
# Pydantic validation schema
class StudentInput(BaseModel):    
     model_config = ConfigDict(        
          str_strip_whitespace=True,        
          extra="forbid"    
     )    
     name: str = Field(        
         min_length=2,        
         max_length=50,        
         description="Student full name"    
     )    
     age: int = Field(ge=16, le=100)    
     email: EmailStr    
     phone: str = Field(        
        pattern=r"^[6-9][0-9]{9}$",        
        description="10-digit Indian mobile number"   
     )    
     course: Literal["BSc", "BCom", "BA", "BCA"]    
     marks: float = Field(ge=0, le=100)
     @classmethod
     def validate_name(cls, value):
         if not fullmatch(r"[A-Za-z ]+", value):
            raise ValueError(
                "Name must contain only letters and spaces"
            )
         return value
#

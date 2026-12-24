from pydantic import BaseModel, EmailStr, AnyUrl, Field
from typing import List, Dict, Optional,Union, Annotated

class Patient(BaseModel):
  name: Annotated [str, Field(max_length=50, title="Name of the patient", description="Give the name of the patient in less than 50 char", examples=["Naim", "Mim"])]
  age: int 
  email: EmailStr
  linkdin: AnyUrl
  weight: Union[int, float] = Field(gt=0)
  married: bool = False
  allergies: Optional[List[str]] = None #Two level validation 
  contact_details: Dict[str, str]

def insert_patient_data(patient: Patient):
  print(patient.name)
  print(patient.age)
  print(patient.email)
  print(patient.weight)
  print(patient.married)
  print(patient.allergies)
  print(patient.contact_details)
  print("Patient added")


def update_patient_data(patient: Patient):
  print(patient.name)
  print(patient.age)
  print(patient.weight)
  print("Patient Update succesfully")


patient_info = {
    "name": "naim sheikh",
    "age": 25,
    "email": "hello@gmail.com",  # was "emai"
    "linkdin": "https://www.linkdin.com",
    "weight": 80.1,
    "allergies": ["pollen", "dust"],
    "contact_details": {"email": "abc@gmail.com", "phone": "01303202218"},
}


patient1 = Patient(**patient_info)

insert_patient_data(patient1)

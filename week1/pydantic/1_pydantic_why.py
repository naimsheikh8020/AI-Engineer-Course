from pydantic import BaseModel
from typing import List, Dict

class Patient(BaseModel):
  name: str
  age: int
  weight: float
  married: bool
  allergies: List[str] #Two level validation 
  contact_details: Dict[str, str]

def insert_patient_data(patient: Patient):
  print(patient.name)
  print(patient.age)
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


patient_info = {"name": "naim sheikh", "age": 25, "weight": 80.1, "married": False, "allergies": ['pllen', 'dust'], "contact_details": {'email': 'abc@gmail.com', 'phone':'01303202218'}}

patient1 = Patient(**patient_info)

insert_patient_data(patient1)

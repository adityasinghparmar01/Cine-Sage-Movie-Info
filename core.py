# here we will use templates to create a prompt for the model and then we will pass the prompt to the model to get the response from the model
# if you do same work and prompts or specific tasks  then use templates to create a prompt for the model and then pass the prompt to the model to get the response from the model
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel # for making class
from typing import List,Optional
from langchain_core.output_parsers import PydanticOutputParser # using parsers like 10 and 10 yr old are diff  

load_dotenv()
from langchain_mistralai import ChatMistralAI


model = ChatMistralAI(model = 'mistral-small-2506')


# schema
class Movie(BaseModel):
    title: str 
    release_year : Optional[int]
    genre: List[str]
    director: Optional[str]
    cast: List[str]
    rating: Optional[float]
    summary: str


# parser check ki AI ne schema ko follow kiya hai ya nahi agar follow kiya hai to usko parse kar do aur agar follow nahi kiya hai to error de do
# json format me response aayega to usko parse kar do aur agar json format me response nahi aaya to error de do
# json format is format in which the output is in the form of key value pair and the keys are the same as the attributes of the class and the values are the values of the attributes of the class
# parse means ki AI ne jo response diya hai usko class ke format me convert kar do aur agar AI ne class ke format me response nahi diya hai to error de do
parser = PydanticOutputParser(pydantic_object=Movie)


prompt = ChatPromptTemplate.from_messages([
    ('system',"""
Extract movie information from the paragraph
     {format_instructions}
"""),
("human","{paragraph}")
]
)
 


para = input("Give your paragraph : ")

final_prompt = prompt.invoke(
    {"paragraph" : para,
     'format_instructions': parser.get_format_instructions()
     }
)

response = model.invoke(final_prompt)
movie_data = parser.parse(response.content)

print(movie_data)

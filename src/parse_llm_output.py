from typing import TypeVar, Type, Any
from pydantic import BaseModel
import json


T = TypeVar('T', bound=BaseModel)

class InvalidOutput(BaseModel):
    invalid_answer: Any
    
def parse_llm_output(output: str, model_class: Type[T]) -> T:
    """
    Parse LLM output into a specified Pydantic model structure.
    
    Args:
        output: String output from the LLM
        model_class: The Pydantic model class to parse into
        
    Returns:
        An instance of model_class if valid data was found, InvalidAnswer otherwise
    """ 
    try:    
        # print('CLEANINIG: ', output)    
        cleaned_output = output.replace("```json", "").replace('```', '').strip()
        cleaned_output =  cleaned_output.replace('\\"', '"').rsplit('}', 1)[0] + '}'
        cleaned_output = cleaned_output.split('{', 1)[-1]
        cleaned_output = '{' + cleaned_output
                
        if cleaned_output.startswith('"') and cleaned_output.endswith('"'):
            cleaned_output = cleaned_output[1:-1]
        elif cleaned_output.startswith("'") and cleaned_output.endswith("'"):
            cleaned_output = cleaned_output[1:-1]        
        # Try to parse with model_validate_json first
        return model_class.model_validate_json(cleaned_output)
        
    except Exception as e:
        print(f'Parsing error: {e}')
        return InvalidOutput(**{"invalid_answer": output})
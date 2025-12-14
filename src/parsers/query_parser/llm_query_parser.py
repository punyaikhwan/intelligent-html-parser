"""
LLM-based query parser using OpenAI API for entity and attribute extraction.
"""
import logging
from typing import List, Tuple, Optional, Dict
import json
import re
import os

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logging.warning("OpenAI library not available. LLM fallback will be disabled.")

# Import settings
try:
    from settings import Settings
except ImportError:
    # Fallback configuration if settings.py is not available
    class Settings:
        OPENAI_API_KEY = os.getenv('OPENAI_API_KEY')
        OPENAI_MODEL = os.getenv('OPENAI_MODEL', 'gpt-3.5-turbo')
        OPENAI_MAX_TOKENS = int(os.getenv('OPENAI_MAX_TOKENS', '150'))
        OPENAI_TEMPERATURE = float(os.getenv('OPENAI_TEMPERATURE', '0.1'))


class LLMQueryParser:
    """LLM-based query parser using OpenAI API for entity and attribute extraction."""
    
    def __init__(self, model_name: str = None):
        logging.info("Initializing LLM Query Parser...")
        """
        Initialize the LLM query parser.
        
        Args:
            model_name: OpenAI model name (defaults to value from settings)
        """
        self.model_name = model_name or Settings.OPENAI_MODEL
        self.api_key = Settings.OPENAI_API_KEY
        self.client = None
        self._available = False
        
        if OPENAI_AVAILABLE and self.api_key:
            logging.info("Setting up OpenAI client for LLM query parser.")
            self._setup_openai()
    
    def _setup_openai(self):
        """Setup OpenAI client."""
        try:
            self.client = OpenAI(api_key=self.api_key)
            self._available = True
            logging.info("OpenAI client configured successfully.")
        except Exception as e:
            logging.error(f"Failed to setup OpenAI client: {e}")
            self._available = False
    
    def is_available(self) -> bool:
        """Check if the LLM parser is available and configured."""
        return OPENAI_AVAILABLE and self._available and self.client is not None
    
    def parse_query(self, query: str) -> Tuple[Optional[str], List[str], Dict[str, int]]:
        """
        Parse query using LLM approach to extract entity and attributes.
        
        Args:
            query: Natural language query string
            
        Returns:
            Tuple of (entity, attributes_list, token_usage)
            where token_usage is a dict with 'input' and 'output' keys
        """
        if not self.is_available():
            logging.warning("LLM parser not available, returning empty results.")
            return None, [], {"input": 0, "output": 0}
        
        try:
            # Create a prompt for entity and attribute extraction
            prompt = self._create_prompt(query)
            logging.info(f"Entity Attributes Prompt: {prompt}")
            response_text, token_usage = self._generate_response(prompt)
            logging.info(f"LLM Parser Response: {response_text}")
            entity, attributes = self._parse_response(response_text)
            
            return entity, attributes, token_usage
            
        except Exception as e:
            logging.error(f"Error in LLM query parsing: {e}")
            return None, [], {"input": 0, "output": 0}
    
    def _create_prompt(self, query: str) -> str:
        """Create a prompt for entity and attribute extraction."""
        prompt = f"""Extract the main entity (singular noun) and its attributes/properties from the following query.

Query: "{query}"

Please respond in JSON format with exactly this structure:
{{
    "entity": "main_entity_name",
    "attributes": ["attribute1", "attribute2", "attribute3"]
}}

Rules:
- Entity should be a single, lowercase noun (e.g., "book", "job", "product")
- Attributes should be lowercase property names (e.g., "title", "price", "author")
- Include all relevant attributes mentioned or implied in the query
- If no specific attributes are mentioned, infer common ones for that entity type"""
        return prompt
    
    def _generate_response(self, prompt: str) -> Tuple[str, Dict[str, int]]:
        """Generate response using OpenAI API.
        
        Returns:
            Tuple of (response_text, token_usage) where token_usage contains 'input' and 'output' keys
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert at extracting structured data from natural language queries. Always respond with valid JSON format."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                max_tokens=Settings.OPENAI_MAX_TOKENS,
                temperature=Settings.OPENAI_TEMPERATURE
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Extract token usage information
            token_usage = {
                "input": response.usage.prompt_tokens if response.usage else 0,
                "output": response.usage.completion_tokens if response.usage else 0
            }
            
            return response_text, token_usage
            
        except Exception as e:
            logging.error(f"OpenAI API call failed: {e}")
            raise e

    def _parse_response(self, response_text: str) -> Tuple[str, List[str]]:
        """Parse the OpenAI response to extract entity and attributes."""
        entity = ""
        attributes = []

        try:
            # Try to parse as JSON first
            response_json = json.loads(response_text)
            
            if isinstance(response_json, dict):
                entity = response_json.get("entity", "").strip().lower()
                attributes_list = response_json.get("attributes", [])
                
                if isinstance(attributes_list, list):
                    attributes = [attr.strip().lower() for attr in attributes_list if isinstance(attr, str) and attr.strip()]
                elif isinstance(attributes_list, str):
                    # Handle case where attributes is a string instead of list
                    attributes = [attr.strip().lower() for attr in attributes_list.split(',') if attr.strip()]
            
        except json.JSONDecodeError:
            # Fallback to regex parsing if JSON parsing fails
            logging.warning("Failed to parse JSON response, trying regex fallback")
            try:
                # Try regex patterns for JSON-like structure
                entity_match = re.search(r'"entity"\s*:\s*"([^"]+)"', response_text, re.IGNORECASE)
                attributes_match = re.search(r'"attributes"\s*:\s*\[([^\]]+)\]', response_text, re.IGNORECASE)
                
                if entity_match:
                    entity = entity_match.group(1).strip().lower()
                
                if attributes_match:
                    attributes_str = attributes_match.group(1)
                    # Extract quoted strings from the array
                    attr_matches = re.findall(r'"([^"]+)"', attributes_str)
                    attributes = [attr.strip().lower() for attr in attr_matches if attr.strip()]
                    
            except Exception as e:
                logging.error(f"Error parsing response with regex fallback: {e}")
        
        except Exception as e:
            logging.error(f"Error parsing LLM response: {e}")
        
        return entity, attributes

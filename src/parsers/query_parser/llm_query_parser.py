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
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logging.warning("OpenAI-compatible library not available. LLM fallback will be disabled.")

# Import settings
try:
    from settings import Settings
except ImportError:
    # Fallback configuration if settings.py is not available
    class Settings:
        QUERY_LLM_BASE_URL = os.getenv('QUERY_LLM_BASE_URL', 'https://api.openai.com/v1')
        QUERY_LLM_API_KEY = os.getenv('QUERY_LLM_API_KEY')
        QUERY_LLM_MODEL = os.getenv('QUERY_LLM_MODEL', 'gpt-3.5-turbo')
        QUERY_LLM_MAX_TOKENS = int(os.getenv('QUERY_LLM_MAX_TOKENS', '150'))
        QUERY_LLM_TEMPERATURE = float(os.getenv('QUERY_LLM_TEMPERATURE', '0.1'))


class LLMQueryParser:
    """LLM-based query parser using OpenAI-compatible API for entity and attribute extraction."""
    
    def __init__(self, model_name: str = None):
        logging.info("Initializing LLM Query Parser...")
        """
        Initialize the LLM query parser.
        
        Args:
            model_name: LLM model name (defaults to value from settings)
        """
        self.model_name = model_name or Settings.QUERY_LLM_MODEL
        self.api_key = Settings.QUERY_LLM_API_KEY
        self.base_url = Settings.QUERY_LLM_BASE_URL
        self.client = None
        self._available = False
        
        if LLM_AVAILABLE and self.api_key:
            logging.info("Setting up OpenAI-compatible client for LLM query parser.")
            self._setup_llm_client()
    
    def _setup_llm_client(self):
        """Setup OpenAI-compatible client."""
        try:
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
            self._available = True
            logging.info(f"OpenAI-compatible client configured successfully for {self.base_url}")
        except Exception as e:
            logging.error(f"Failed to setup OpenAI-compatible client: {e}")
            self._available = False
    
    def is_available(self) -> bool:
        """Check if the LLM parser is available and configured."""
        return LLM_AVAILABLE and self._available and self.client is not None
    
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
        prompt = f"""Extract the main entity (singular noun) and its attributes/properties.

Query: "Get the job's title, company, and location"
Answer:
{{
    "entity": "job",
    "attributes": ["title", "company", "location"]
}}

Query: "Show me the product name, price, and availability"
Answer:
{{
    "entity": "product",
    "attributes": ["name", "price", "availability"]
}}

Query: "{query}"
Answer:
"""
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
                max_tokens=Settings.QUERY_LLM_MAX_TOKENS,
                temperature=Settings.QUERY_LLM_TEMPERATURE
            )
            
            response_text = response.choices[0].message.content.strip()
            
            # Extract token usage information
            token_usage = {
                "input": response.usage.prompt_tokens if response.usage else 0,
                "output": response.usage.completion_tokens if response.usage else 0
            }
            
            return response_text, token_usage
            
        except Exception as e:
            logging.error(f"LLM API call failed: {e}")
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

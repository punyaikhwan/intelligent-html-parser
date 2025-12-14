"""
Main HTML parser orchestrator that coordinates query parsing, HTML analysis, and data extraction.
"""
import logging
import time
from typing import Dict, List, Any
from bs4 import BeautifulSoup

from utils import noun

# Import our custom parsers
from parsers.query_parser.llm_query_parser import LLMQueryParser
from parsers.ml_html_parser.llm_parser import LLMHTMLParser


class IntelligentHTMLParser:
    """
    Main parser that orchestrates the entire HTML parsing pipeline.
    """
    
    def __init__(self):
        """
        Initialize the intelligent HTML parser.
        """

        self.llm_html_parser = LLMHTMLParser()
        self.llm_query_parser = LLMQueryParser()
        
        # Setup logging
        logging.basicConfig(level=logging.INFO)

    def parse(self, html: str, query: str) -> Dict[str, Any]:
        """
        Main parsing method that orchestrates the entire pipeline.
        
        Args:
            html: HTML string to parse
            query: Natural language query describing what to extract

        Returns:
            Dictionary with results, message, and metadata
        """
        start_time = time.time()
        
        try:
            # Priority 1: Check for JSON scripts first (highest priority)
            logging.info("Starting HTML parsing...")
            
            entity, attributes, query_token_usage = self.llm_query_parser.parse_query(query)
            if not entity and not attributes:
                return self._create_error_response(
                    "Could not extract entity and attributes from query",
                    time.time() - start_time
                )
        
            logging.info(f"Extracted entity: {entity}, attributes: {attributes} using LLM query parser")
            
            logging.info("Using LLM-based HTML extraction method.")
            results, extraction_token_usage = self.llm_html_parser.parse_html(html, query, attributes)
            processing_time = time.time() - start_time
            approaches_used = {
                "query_parsing": {
                    "method": "llm",
                },
                "html_parsing": "llm"
            }

            token_usage = {
                "input": query_token_usage["input"] + extraction_token_usage["input"],
                "output": query_token_usage["output"] + extraction_token_usage["output"],
            }


            return self._create_success_response(
                entity,
                attributes,
                results,
                processing_time,
                approaches_used,
                token_usage         
            )
        except Exception as e:
            logging.error(f"Error in parsing: {e}")
            return self._create_error_response(
                f"Parsing error: {str(e)}",
                time.time() - start_time
            )

    def _create_success_response(self, entity: str, attributes: List[str], results: List[Dict[str, Any]], 
                               processing_time: float, approaches_used: Dict[str, str], token_usage: Dict[str, int]) -> Dict[str, Any]:
        """Create a successful response following the specified format."""
        # Format results according to the specification
        entity_plural = noun._pluralize_noun(entity)
        message = f"Found {len(results)} {entity} on this page"
        if len(results) > 1:
            message = f"Found {len(results)} {entity_plural} on this page"

        response = {
            "results": {
                entity_plural: results
            },
            "message": message,
            "metadata": {
                "processing_time_ms": round(processing_time * 1000),
                "entity": entity,
                "attributes_requested": attributes,
                "approaches_used": approaches_used,
                "token_usage": token_usage,
            }
        }
        
        return response
    
    def _create_error_response(self, error_message: str, processing_time: float) -> Dict[str, Any]:
        """Create an error response."""
        response = {
            "results": {},
            "message": error_message,
            "metadata": {
                "processing_time_ms": round(processing_time * 1000),
                "model_used": "custom-html-parser-v1",
                "error": True
            }
        }
        
        return response
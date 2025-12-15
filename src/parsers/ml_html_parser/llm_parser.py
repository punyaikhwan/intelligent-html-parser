"""
ML-based query parser using OpenAI-compatible API.
"""
import logging
import json
import os
from typing import Any, Dict, List, Tuple, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

from bs4 import BeautifulSoup

from settings import Settings
from utils import save_json
from utils.html_utils import HTMLUtils

try:
    from openai import OpenAI
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    logging.error("OpenAI-compatible library not available. ML parser can't be performed.")


# Import settings
try:
    from settings import Settings
except ImportError:
    # Fallback configuration if settings.py is not available
    class Settings:
        HTML_LLM_BASE_URL = os.getenv('HTML_LLM_BASE_URL', 'https://api.openai.com/v1')
        HTML_LLM_API_KEY = os.getenv('HTML_LLM_API_KEY')
        HTML_LLM_MODEL = os.getenv('HTML_LLM_MODEL', 'gpt-3.5-turbo')
        HTML_LLM_MAX_TOKENS = int(os.getenv('HTML_LLM_MAX_TOKENS', '150'))
        HTML_LLM_TEMPERATURE = float(os.getenv('HTML_LLM_TEMPERATURE', '0.1'))

class LLMHTMLParser:
    """ML-based html parser using OpenAI-compatible API for entity and attribute extraction."""
    
    def __init__(self, model_name: str = None):
        """
        Initialize the ML html parser.
        
        Args:
            model_name: LLM model name (e.g., "gpt-3.5-turbo", "gpt-4", "llama3.2")
        """
        self.model_name = model_name or Settings.HTML_LLM_MODEL
        self.api_key = Settings.HTML_LLM_API_KEY
        self.base_url = Settings.HTML_LLM_BASE_URL
        self._available = False
        self.html_utils = HTMLUtils()
        self.client = None
        
        if LLM_AVAILABLE and self.api_key:
            logging.info("Setting up OpenAI-compatible client for ML HTML parser.")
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
        return LLM_AVAILABLE and self._available and self.api_key is not None

    def parse_html(self, html: str, query: str, attributes: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Parse html string based on query.
        
        Args:
            html: HTML string to parse
            query: Natural language query string
            attributes: List of attributes to extract
            
        Returns:
            Tuple of (results, token_usage) where token_usage has 'input' and 'output' keys
        """
        if not self.is_available():
            logging.warning("ML parser not available, returning empty results.")
            return [], {"input": 0, "output": 0}
        
        # Initialize token usage tracking
        total_token_usage = {"input": 0, "output": 0}
        
        try:
            soup = BeautifulSoup(html, 'html.parser')
        
            # Clean up html from text property tags, to make text extraction easier
            for tag in soup.find_all(self.html_utils.TEXT_PROPERTY_TAGS):
                if len(tag.attrs) == 0:
                    tag.unwrap()

            results = []
            # Two approaches:
            # 1. Find repeated structures that might represent entities. If found, extract attributes from each.
            # 2. If no repeated structures, search for likely containers that might hold the entity. If found, extract attributes but return only one set with highest confidence.
            
            results, token_usage = self._parse_html_from_repeated_structures(soup, query, attributes)
            total_token_usage["input"] += token_usage["input"]
            total_token_usage["output"] += token_usage["output"]
            
            if results and len(results) > 0:
                return results, total_token_usage
                
            likely_results, likely_token_usage = self._parse_html_from_likely_containers(soup, query, attributes)
            total_token_usage["input"] += likely_token_usage["input"]
            total_token_usage["output"] += likely_token_usage["output"]
            
            if likely_results and len(likely_results) > 0:
                return likely_results, total_token_usage
            return [], total_token_usage
            
        except Exception as e:
            logging.error(f"Error in ML html parsing: {e}")
            return [], total_token_usage

    def _parse_html_from_repeated_structures(self, soup: BeautifulSoup, query: str, attributes: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        """
        Parse html by identifying repeated structures and extracting attributes.
        
        Args:
            soup: BeautifulSoup object of the HTML
            query: Natural language query string
        Returns:
           Tuple of (results, token_usage)
        """

        results = []
        total_token_usage = {"input": 0, "output": 0}
        
        if not self.is_available():
            logging.warning("ML parser not available, returning empty results.")
            return results, total_token_usage
        
        container_groups = self.html_utils.find_repeated_structures(soup)
        if container_groups and len(container_groups) > 0:
            map_groups_to_filled_attrs = {}
            map_groups_to_confidence = {}
            highest_confidence_count = 0
            
            # Process each two first group container in parallel
            with ThreadPoolExecutor(max_workers=min(4, len(container_groups))) as executor:
                future_to_group = {
                    executor.submit(self._process_group, group_idx, containers, query, attributes): group_idx
                    for group_idx, containers in enumerate(container_groups)
                }
                
                for future in as_completed(future_to_group):
                    group_idx = future_to_group[future]
                    try:
                        filled_attrs_count, confidence, token_usage = future.result()
                        # Accumulate token usage from evaluation phase
                        total_token_usage["input"] += token_usage["input"]
                        total_token_usage["output"] += token_usage["output"]
                        
                        if filled_attrs_count > 0:
                            map_groups_to_filled_attrs[group_idx] = filled_attrs_count
                            map_groups_to_confidence[group_idx] = confidence

                            if confidence > 0.9:
                                highest_confidence_count += 1
                            
                            if highest_confidence_count >= 3:
                                logging.info("Early stopping: Found 3 groups with confidence > 0.9")
                                break
                    except Exception as e:
                        logging.error(f"Error processing group {group_idx}: {e}")
                        continue

        for group_idx, count in map_groups_to_filled_attrs.items():
            logging.info(f"Group {group_idx} has {count} attributes found with confidence {map_groups_to_confidence.get(group_idx, 0.0)}.")

        if not map_groups_to_filled_attrs:
            logging.info("No promising group of containers found based on attributes.")
            return results, total_token_usage
        
        # Find the most promising groups (this can be adjusted to return more than one group, but considering performance, we will take only the top one)
        promising_group = self._find_top_promising_groups(
            map_groups_to_filled_attrs, 
            map_groups_to_confidence, 
            container_groups,
            top_k=1
        )

        logging.info(f"Top promising group: {[idx for idx, _ in promising_group]}")

        # Process all top 3 groups and calculate average confidence for each
        group_results = {}
        group_avg_confidences = {}

        for group_idx, _ in promising_group:
            logging.info(f"Extracting attributes from all containers in group {group_idx}.")
            containers = container_groups[group_idx]
            logging.info(f"Group {group_idx} has {len(containers)} containers.")
            group_confidences = []
            group_extracted_results = []
            
            # Process containers in parallel
            with ThreadPoolExecutor(max_workers=min(4, len(containers))) as executor:
                future_to_container = {
                    executor.submit(self._extract_attributes_from_container, str(container), query): container
                    for container in containers
                }
                
                for future in as_completed(future_to_container):
                    try:
                        extracted_attrs, confidence, token_usage = future.result()
                        total_token_usage["input"] += token_usage["input"]
                        total_token_usage["output"] += token_usage["output"]
                        if extracted_attrs and len(extracted_attrs) > 0:
                            group_extracted_results.append(extracted_attrs)
                            group_confidences.append(confidence)
                    except Exception as e:
                        logging.error(f"Error processing container: {e}")
                        continue
            
            if group_extracted_results:
                group_results[group_idx] = group_extracted_results
                avg_confidence = sum(group_confidences) / len(group_confidences) if group_confidences else 0.0
                group_avg_confidences[group_idx] = avg_confidence
                logging.info(f"Group {group_idx} average confidence: {avg_confidence}")
        
        # Return results from group with highest average confidence
        if group_avg_confidences:
            best_group_idx = max(group_avg_confidences, key=group_avg_confidences.get)
            best_avg_confidence = group_avg_confidences[best_group_idx]
            logging.info(f"Best group {best_group_idx} with average confidence: {best_avg_confidence}")
            return group_results[best_group_idx], total_token_usage
            
        return results, total_token_usage

    def _parse_html_from_likely_containers(self, soup: BeautifulSoup, query: str, attributes: List[str]) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
        total_token_usage = {"input": 0, "output": 0}
        
        containers = self.html_utils.find_likely_entity_container(soup)
        if containers and len(containers) > 0:
            # Extract attributes from each container and return the one with most attributes found
            best_result = None
            best_confidence = 0.0
            best_attributes_found = 0
            results = []
            for container in containers:
                logging.info(f"===============Extracting attributes from container ==================\n{str(container)}")
                extracted_attrs, confidence, token_usage = self._extract_attributes_from_container(container, query, attributes)
                total_token_usage["input"] += token_usage["input"]
                total_token_usage["output"] += token_usage["output"]
                logging.info(f"Extracted attributes from container: {extracted_attrs}")
                results.append((extracted_attrs, confidence))

            logging.info("Evaluating extracted attributes from likely containers.")
            for extracted_attrs, confidence in results:
                logging.info(f"Extracted attributes from likely container: {extracted_attrs} with confidence: {confidence}")
                found_attrs = [attr for attr, value in extracted_attrs.items() if value is not None and value != ""]  
                logging.info(f"Calculating overall confidence score for attributes.")
                if len(found_attrs) > best_attributes_found or (len(found_attrs) == best_attributes_found and confidence > best_confidence):
                    best_attributes_found = len(found_attrs)
                    best_confidence = confidence
                    best_result = extracted_attrs
            
            logging.info(f"Best result: {best_result} with {best_attributes_found} attributes found and confidence {best_confidence}.")
            
            if best_result and best_attributes_found > 0:
                # keep only attributes and values without similarity score
                cleaned_result = {attr: (value.Value if value is not None else None) for attr, value in best_result.items()}
                return [cleaned_result], total_token_usage
                
        return [], total_token_usage

    def _process_group(self, group_idx: int, containers: List, query: str, attributes: List[str]) -> Tuple[int, float, Dict[str, int]]:
        """Process a group of containers to evaluate their attributes in parallel."""
        logging.info(f"=============Evaluating group {group_idx} with {len(containers)} containers.==============")
        evaluation_token_usage = {"input": 0, "output": 0}
        
        if containers and len(containers) > 0:            
            # we need to ensure that the containers are holding the attributes we are looking for
            # And since this is a repeated structure, we can assume that if one container has the attributes, others will have them too
            # So we will check the two first containers only, to save processing time and get good enough score

            total_score = 0.0
            total_attributes_found = 0
            for i in range(min(2, len(containers))):
                container = containers[i]
                extracted_attrs, confidence, token_usage = self._extract_attributes_from_container(container, query, attributes)
                # Accumulate token usage from evaluation calls
                evaluation_token_usage["input"] += token_usage["input"]
                evaluation_token_usage["output"] += token_usage["output"]
                logging.info(f"Extracted attributes from container {i} from group {group_idx}: {extracted_attrs} with confidence: {confidence}")
                found_attrs = [attr for attr, value in extracted_attrs.items() if value is not None]    
                # Only consider attributes that are in the requested attributes list
                found_attrs = [attr for attr in found_attrs if attr in attributes]

                logging.info(f"Found {len(found_attrs)} in container {i} from group {group_idx}.")
                 # only consider if all attributes are found
                if len(found_attrs) > 0:
                    total_attributes_found += len(found_attrs)
                    total_score += confidence

            avg_score = total_score / min(2, len(containers))
            avg_found_attributes = total_attributes_found / min(2, len(containers))
            logging.info(f"Group {group_idx} has average {avg_found_attributes} attributes found with average confidence {avg_score}.")
            return total_attributes_found, avg_score, evaluation_token_usage
        return 0, 0.0, evaluation_token_usage

    def _find_top_promising_groups(self, map_groups_to_filled_attrs: Dict[int, int], 
                                   map_groups_to_confidence: Dict[int, float], 
                                   container_groups: List, top_k: int = 3) -> List[Tuple[int, float]]:
        """
        Find the top K groups with the highest confidence and maximum attributes found.
        
        Args:
            map_groups_to_filled_attrs: Mapping of group index to number of filled attributes
            map_groups_to_confidence: Mapping of group index to confidence score
            container_groups: List of container groups
            top_k: Number of top groups to return
            
        Returns:
            List of tuples (group_index, score) sorted by score descending
        """
        # group_scores = []
        
        # for group_idx, count in map_groups_to_filled_attrs.items():
        #     confidence = map_groups_to_confidence.get(group_idx, 0.0)
        #     number_of_containers = len(container_groups[group_idx])
            
        #     # Calculate composite score: confidence * attributes_count * container_count
        #     score = confidence * count * number_of_containers
        #     group_scores.append((group_idx, score))
        
        # # Sort by score descending and return top K
        # group_scores.sort(key=lambda x: x[1], reverse=True)

        # use only confidence and attributes count for scoring
        group_scores = []
        for group_idx, count in map_groups_to_filled_attrs.items():
            confidence = map_groups_to_confidence.get(group_idx, 0.0)
            
            # Calculate composite score: confidence * attributes_count
            score = confidence * count
            group_scores.append((group_idx, score))
        # Sort by score descending and return top K
        group_scores.sort(key=lambda x: x[1], reverse=True)
        return group_scores[:top_k]

    def _find_most_promising_group(self, map_groups_to_filled_attrs: Dict[int, int], 
                                   map_groups_to_confidence: Dict[int, float], 
                                   container_groups: List) -> int:
        """
        Find the group with the highest confidence and maximum attributes found.
        
        Args:
            map_groups_to_filled_attrs: Mapping of group index to number of filled attributes
            map_groups_to_confidence: Mapping of group index to confidence score
            container_groups: List of container groups
            
        Returns:
            Index of the most promising group, or -1 if none found
        """
        top_groups = self._find_top_promising_groups(
            map_groups_to_filled_attrs, 
            map_groups_to_confidence, 
            container_groups, 
            top_k=1
        )
        return top_groups[0][0] if top_groups else -1

    def _extract_attributes_from_container(self, sub_html: str, query: str, attributes: List[str]) -> Tuple[Dict[str, Any], float, Dict[str, int]]:
        """
        Parse html string based on query.
        
        Args:
            query: Natural language query string
            
        Returns:
           Tuple of (attributes, confidence, token_usage)
        """
        if not self.is_available():
            logging.warning("ML parser not available, returning empty results.")
            return {}, 0.0, {"input": 0, "output": 0}

        try:
            # Create a prompt for attribute extraction
            prompt = self._create_html_parser_prompt(sub_html, attributes)
            results, confidence, token_usage = self._generate_response(prompt)
            logging.info(f"Extracted attributes: {results} with confidence: {confidence}")
            parsed_results = self._parse_response(results)
            logging.info(f"Parsed attributes: {parsed_results}")

            return parsed_results, confidence, token_usage

        except Exception as e:
            logging.error(f"Error in ML query parsing: {e}")
            return {}, 0.0, {"input": 0, "output": 0}

    def _create_html_parser_prompt(self, html: str, attributes: List[str]) -> str:
        """Create a prompt for HTML parsing."""
        prompt = f"""Analyze the following HTML content and extract the requested attributes.

HTML Content:
{html}

Attributes: {", ".join(attributes)}

Instructions:
1. Extract all relevant attributes and their values from the HTML
2. Return the results in JSON format with key-value pairs
3. Use null for values that cannot be found or extracted
4. Be precise and only extract information that is clearly present in the HTML
5. If multiple similar entities exist, focus on the most relevant one

Return only the JSON response without additional text or explanations.

Example Response:
{{
    "attribute1": "value1",
    "attribute2": "value2",
    "attribute3": null
}}

"""
        return prompt
    
    
    def _generate_response(self, prompt: str) -> Tuple[str, float, Dict[str, int]]:
        """Generate response using OpenAI API.
        
        Returns:
            Tuple of (content, confidence, token_usage) where token_usage has 'input' and 'output' keys
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are an expert HTML parser that extracts structured data from HTML content."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=1000,
                temperature=0.1,  # Low temperature for more consistent results
                top_p=0.9
            )
            
            content = response.choices[0].message.content.strip()
            
            # Extract token usage information
            token_usage = {
                "input": response.usage.prompt_tokens if response.usage else 0,
                "output": response.usage.completion_tokens if response.usage else 0
            }
            
            # Calculate confidence based on finish_reason and other indicators
            finish_reason = response.choices[0].finish_reason
            if finish_reason == "stop":
                confidence = 0.9  # High confidence for complete responses
            elif finish_reason == "length":
                confidence = 0.7  # Medium confidence for truncated responses
            else:
                confidence = 0.5  # Lower confidence for other cases
                
            # Adjust confidence based on response quality
            if content and self._is_valid_json_response(content):
                confidence = min(confidence + 0.1, 1.0)
            else:
                confidence = max(confidence - 0.2, 0.1)
                
            return content, confidence, token_usage
            
        except Exception as e:
            logging.error(f"Error calling LLM API: {e}")
            return "", 0.0, {"input": 0, "output": 0}

    def _is_valid_json_response(self, response: str) -> bool:
        """Check if the response is valid JSON."""
        try:
            json.loads(response)
            return True
        except json.JSONDecodeError:
            return False
    
    def _parse_response(self, response: str) -> Dict[str, Any]:
        """Parse the model response into structured data."""
        try:
            # First try to parse as JSON
            if self._is_valid_json_response(response):
                return json.loads(response)
            
            # If not valid JSON, try to extract JSON from the response
            # Look for JSON-like content within the response
            import re
            json_match = re.search(r'\{[^{}]*\}', response)
            if json_match:
                json_str = json_match.group()
                try:
                    return json.loads(json_str)
                except json.JSONDecodeError:
                    pass
            
            # Fallback: parse key-value pairs manually
            result = {}
            lines = response.split('\n')
            for line in lines:
                if ':' in line:
                    # Try to extract key-value pairs
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        key = parts[0].strip().strip('"').strip("'").strip('*').strip('-')
                        value = parts[1].strip().strip('"').strip("'").strip(',')
                        if key and value and value.lower() not in ['null', 'none', '']:
                            result[key] = value
            
            return result
            
        except Exception as e:
            logging.error(f"Error parsing response: {e}")
            return {}
import json
from typing import Dict, Any, List, Optional
from langchain_core.documents import Document


class DataConverter:
    """Convert primary inventory and enriched VIN DB into documents.

    The converter will prefer fields from the primary feed and fall back
    to the enriched VIN DB for missing data.
    """

    def __init__(self, primary_feed_path: str, enriched_db_path: str = "data/vin_enriched.json"):
        self.primary_feed_path = primary_feed_path
        self.enriched_db_path = enriched_db_path

    def _load_json(self, path: str) -> Optional[Any]:
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None

    @staticmethod
    def _extract_vin(item: Any) -> Optional[str]:
        if isinstance(item, str):
            return item
        if isinstance(item, dict):
            for k in ("vin", "VIN", "Vin"):
                if k in item and item[k]:
                    return str(item[k])
        return None

    def convert(self) -> List[Document]:
        docs: List[Document] = []

        primary = self._load_json(self.primary_feed_path) or []
        enriched_db = self._load_json(self.enriched_db_path) or {}

        # Normalize primary into a list
        if isinstance(primary, dict):
            # try common keys holding lists
            for key in ("inventory", "vehicles", "data", "results", "cars"):
                if key in primary and isinstance(primary[key], list):
                    primary_list = primary[key]
                    break
            else:
                primary_list = [primary]
        elif isinstance(primary, list):
            primary_list = primary
        else:
            primary_list = []

        for item in primary_list:
            vin = self._extract_vin(item) or "UNKNOWN"
            vin_norm = vin.upper()

            enriched = enriched_db.get(vin_norm, {})

            def field(key_primary_candidates, enriched_key=None):
                # key_primary_candidates: str or tuple of str
                if isinstance(key_primary_candidates, str):
                    candidates = (key_primary_candidates,)
                else:
                    candidates = tuple(key_primary_candidates)

                if isinstance(item, dict):
                    for k in candidates:
                        if k in item and item[k]:
                            return item[k]

                if enriched_key and enriched and enriched.get(enriched_key):
                    return enriched.get(enriched_key)

                return "N/A"

            content_lines = [f"Type: Vehicle Record", f"VIN: {vin_norm}"]
            # A small set of common fields merged
            content_lines += [f"Make: {field(('make','Make'), 'Make')}", f"Model: {field(('model','Model'), 'Model')}", f"Year: {field(('year','modelYear','ModelYear'), 'ModelYear')}"]
            content_lines += [f"Trim: {field('trim', 'Trim')}", f"Body Class: {field(('body_class','BodyClass'), 'BodyClass')}"]
            content_lines += [f"Fuel Type: {field(('fuel_type','FuelTypePrimary'), 'FuelTypePrimary')}"]
            content_lines += [f"Transmission: {field('transmission', 'TransmissionStyle')}", f"Drive Type: {field('drive_type', 'DriveType')}"]

            content = "\n".join(content_lines)

            metadata: Dict[str, Any] = {
                "type": "vehicle",
                "vin": vin_norm,
                "make": field(('make','Make'), 'Make'),
                "model": field(('model','Model'), 'Model'),
                "year": field(('year','modelYear','ModelYear'), 'ModelYear'),
            }

            docs.append(Document(page_content=content, metadata=metadata))

        return docs


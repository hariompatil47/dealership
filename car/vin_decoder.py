import requests 
from typing import Optional, Dict, Any

VPIC_BASE = "https://vpic.nhtsa.dot.gov/api/vehicles" 

def decode_vin(vin: str) -> Optional[Dict[str, Any]]: 
    """Decode a VIN using the NHTSA VPIC API. Returns the parsed result dict 
    (first item in Results) or None on error. """

    if not vin: 
        return None 

    url = f"{VPIC_BASE}/DecodeVinValuesExtended/{vin}?format=json"

    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()
        data = response.json()
        results = data.get("Results", [])
        if results:
            return results[0] 
        return None 
    except Exception: return None
import json
import os
from typing import List, Dict, Any
from pathlib import Path

from .vin_decoder import decode_vin


class SecondaryVinStore:
    """
    Simple JSON-backed store:
        VIN (uppercase)  -> decoded VIN details

    Stored by default at:  data/vin_enriched.json
    """

    def __init__(self, path: str = "data/vin_enriched.json"):
        self.path = path
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        self._db: Dict[str, Dict[str, Any]] = {}
        self._load()

    # ---------------- internal helpers ---------------- #

    def _load(self):
        if not os.path.exists(self.path):
            self._db = {}
            return

        try:
            with open(self.path, "r", encoding="utf-8") as f:
                self._db = json.load(f)
        except Exception:
            self._db = {}

    def _save(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self._db, f, indent=2, ensure_ascii=False)

    # ---------------- public API ---------------- #

    def get(self, vin: str) -> Dict[str, Any]:
        """Return decoded info if present, else {}."""
        return self._db.get(vin.upper(), {})

    def update_from_inventory(
        self,
        inventory: List[Dict[str, Any]]
    ) -> Dict[str, Dict[str, Any]]:
        """
        Detect NEW VINs → decode → persist.

        inventory may contain:
          - VIN strings
          - dicts containing vin/VIN/Vin key
        """

        for item in inventory:
            # Extract VIN
            if isinstance(item, str):
                vin = item
            elif isinstance(item, dict):
                vin = next(
                    (item[k] for k in ("vin", "VIN", "Vin") if k in item and item[k]),
                    None,
                )
            else:
                vin = None

            if not vin:
                continue

            vin_norm = vin.upper()

            # Already decoded -> skip
            if vin_norm in self._db:
                continue

            # Decode from NHTSA API
            decoded = decode_vin(vin_norm)
            if decoded:
                self._db[vin_norm] = decoded

        self._save()
        return self._db


# ------------------------------------------------------------------------- #
#                            DATA INGESTOR                                  #
# ------------------------------------------------------------------------- #

class DataIngestor:
    """
    High-level manager for secondary (VIN) enrichment.

    Typical usage:
        ing = DataIngestor()
        records = ing.ingest(inventory_path="data/inventory.json")
    """

    def __init__(self, enriched_db_path: str = "data/vin_enriched.json"):
        self.secondary = SecondaryVinStore(path=enriched_db_path)

    # ---------------- inventory helpers ---------------- #

    def update_secondary_from_file(
        self,
        inventory_file: str
    ) -> Dict[str, Dict[str, Any]]:
        """
        Load inventory JSON → decode new VINs.

        Supported formats:
          - list of VIN strings
          - list of vehicle dicts
          - dict containing list in: inventory/vehicles/data/results/cars
        """

        with open(inventory_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, dict):
            for key in ("inventory", "vehicles", "data", "results", "cars"):
                if key in data and isinstance(data[key], list):
                    inventory = data[key]
                    break
            else:
                # single vehicle dict?
                if any(k.lower() == "vin" for k in data):
                    inventory = [data]
                else:
                    inventory = next(
                        (v for v in data.values() if isinstance(v, list)),
                        [],
                    )

        elif isinstance(data, list):
            inventory = data

        else:
            inventory = []

        return self.secondary.update_from_inventory(inventory)

    # ---------------- main entry ---------------- #

    def ingest(
        self,
        load_existing: bool = True,
        inventory_path: str = "data/your_inventory.json"
    ):
        """
        Refresh VIN store (if inventory exists) and return
        enriched primary records (primary + VIN merge).

        NOTE: This returns LIST OF ENRICHED RECORDS.
        Vector store building happens AFTER this step.
        """

        # Decode VINs only if inventory exists
        if inventory_path and Path(inventory_path).exists():
            self.update_secondary_from_file(inventory_path)
        else:
            print("⚠️ No primary inventory file found — skipping VIN sync.")

        # Avoid circular import
        from .data_converter import DataConverter

        converter = DataConverter(
            inventory_path,
            enriched_db_path=self.secondary.path
        )

        return converter.convert()




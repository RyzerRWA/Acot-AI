"""
Refresh DLD project status (progress, inspections, developer / management contacts) in public.propai_project_status.
The market refresh does this too; run it by hand to update the statuses alone. Counts requests in the shared _budget row.

    python scripts/propai_project_status.py
"""
import os

import httpx
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
import propai_sync  # noqa: E402  reads the settings loaded above

if __name__ == "__main__":
    with httpx.Client(base_url=os.environ["PROPAI_BASE_URL"], timeout=120,
                      headers={"x-api-key": os.environ["PROPAI_API_KEY"], "Accept": "application/json"}) as client:
        print("done" if propai_sync.run_status(client) else "stopped early, re-run to continue")

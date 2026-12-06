import os
import sys
import json
import httpx
import fastapi

def tightly_coupled_helper(data):
    return json.dumps({"env": dict(os.environ), "path": sys.path, "data": data})

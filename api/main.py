import hashlib
import hmac
import os
import subprocess
import tempfile
from fastapi import FastAPI, Header, HTTPException, Request
from github import Github
from api.pr_analyzer import analyze_pr, format_pr_comment

app = FastAPI(title="Architectural Drift Predictor")

@app.get("/health")
def health():
    return {"status": "ok"}

def verify_signature(payload: bytes, signature_header: str | None):
    secret = os.environ.get("GITHUB_WEBHOOK_SECRET", "").encode()
    if not secret:
        return  # Skip verification if secret not set during local testing
    if not signature_header:
        raise HTTPException(status_code=403, detail="Missing X-Hub-Signature-256")
    expected = "sha256=" + hmac.new(secret, msg=payload, digestmod=hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, signature_header):
        raise HTTPException(status_code=403, detail="Invalid signature")

@app.post("/webhook")
async def github_webhook(request: Request, x_hub_signature_256: str | None = Header(None)):
    payload = await request.body()
    verify_signature(payload, x_hub_signature_256)

    event = await request.json()
    if event.get("action") not in {"opened", "synchronize"} or "pull_request" not in event:
        return {"status": "ignored"}

    repo_full_name = event["repository"]["full_name"]
    clone_url = event["repository"]["clone_url"]
    pr_number = event["pull_request"]["number"]
    head_sha = event["pull_request"]["head"]["sha"]
    token = os.environ["GITHUB_TOKEN"]

    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(["git", "clone", "--depth", "80", clone_url, tmpdir], check=True)
        subprocess.run(["git", "-C", tmpdir, "fetch", "origin", head_sha], check=True)
        subprocess.run(["git", "-C", tmpdir, "checkout", head_sha], check=True)

        gh = Github(token)
        repo = gh.get_repo(repo_full_name)
        pr = repo.get_pull(pr_number)
        changed_files = [f.filename for f in pr.get_files() if f.filename.endswith(".py")]

        if not changed_files:
            return {"status": "no python files modified"}

        results = analyze_pr(tmpdir, head_sha, changed_files)
        pr.create_issue_comment(format_pr_comment(results))

    return {"status": "commented", "pr": pr_number}
# capstone demo drift trigger

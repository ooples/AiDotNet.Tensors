"""Cancel only active pull_request runs whose PR is confirmed closed."""
import json
import os
import subprocess
from urllib.parse import urlencode


def api(path):
    return json.loads(subprocess.check_output(["gh", "api", path]))


def pages(path, **params):
    page = 1
    while True:
        query = urlencode(dict(params, per_page=100, page=page))
        result = api(f"{path}?{query}")
        rows = result["workflow_runs"] if isinstance(result, dict) else result
        yield from rows
        if len(rows) < 100:
            return
        page += 1


def closed_pr(run, repo):
    if run["event"] != "pull_request" or run["status"] == "completed":
        return None
    linked = run.get("pull_requests") or []
    if len(linked) == 1:
        pr = api(f"{repo}/pulls/{linked[0]['number']}")
    else:
        # Merged runs can have no PR links. Reject ambiguous or reused branches.
        source = run.get("head_repository")
        if linked or not source or not run.get("head_branch"):
            return None
        head = f"{source['owner']['login']}:{run['head_branch']}"
        candidates = list(pages(f"{repo}/pulls", state="all", head=head))
        if len(candidates) != 1:
            return None
        pr = candidates[0]
        if (pr["head"]["sha"] != run["head_sha"]
                or (pr["head"]["repo"] or {}).get("id") != source["id"]):
            return None
    if pr["state"] == "closed" and pr.get("closed_at") and run["created_at"] <= pr["closed_at"]:
        return pr["number"]
    return None


def main():
    repo = "repos/" + os.environ["GITHUB_REPOSITORY"]
    path = repo + "/actions/runs"
    # Snapshot before cancelling so removal from a page cannot skip a run.
    ids = {run["id"] for status in ("queued", "in_progress", "pending", "waiting", "requested")
           for run in pages(path, event="pull_request", status=status)}
    for run_id in sorted(ids):
        url = f"{path}/{run_id}"
        number = closed_pr(api(url), repo)
        if number is None:
            continue
        print(f"Cancelling run {run_id} of closed PR #{number}", flush=True)
        result = subprocess.run(["gh", "api", "-X", "POST", url + "/cancel", "--silent"])
        if result.returncode and api(url)["status"] != "completed":
            result.check_returncode()


if __name__ == "__main__":
    main()

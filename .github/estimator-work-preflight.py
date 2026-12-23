"""List upstream activity since the merge before the estimator note."""
import concurrent.futures
import json
import re
import subprocess

REPO = "repos/gogipav14/moljax"
CUTOFF = "2026-12-22T04:09:09Z"
AUTHOR = "gvourvachakis"
MAINTAINER = "gogipav14"


def api(*args):
    return json.loads(subprocess.check_output(["gh", "api", *args], text=True))


def pages(path):
    return [
        row
        for page in api("--paginate", "--slurp", f"{REPO}/{path}")
        for row in page
    ]


query = """
query {
  repository(owner:"gogipav14", name:"moljax") {
    pullRequests(first:100) {
      pageInfo { hasNextPage }
      nodes {
        number
        reviews(first:100) {
          pageInfo { hasNextPage }
          nodes { author { login } submittedAt updatedAt url body }
        }
      }
    }
  }
}
"""
with concurrent.futures.ThreadPoolExecutor() as pool:
    issues_f = pool.submit(pages, "issues?state=all&per_page=100")
    comments_f = pool.submit(pages, f"issues/comments?since={CUTOFF}&per_page=100")
    review_comments_f = pool.submit(pages, f"pulls/comments?since={CUTOFF}&per_page=100")
    reviews_f = pool.submit(api, "graphql", "-f", "query=" + query)
    tag_f = pool.submit(api, f"{REPO}/tags?per_page=1")
    issues = issues_f.result()
    authors = {r["number"]: r["user"]["login"].lower() for r in issues}
    counts = dict.fromkeys(("issue", "pull_request", "issue_comment", "review_comment", "review"), 0)
    stops = []

    def report(kind, number, login, timestamp, url):
        counts[kind] += 1
        print(kind, number, login, timestamp, url)

    def check_review_or_comment(kind, number, login, at, url, body):
        if login.lower() == MAINTAINER and at > CUTOFF and authors[number] == AUTHOR:
            stops.append((kind, number, url, body))

    for row in issues:
        kind = "pull_request" if "pull_request" in row else "issue"
        if row["updated_at"] > CUTOFF:
            report(kind, row["number"], row["user"]["login"], row["updated_at"], row["html_url"])
        if row["created_at"] > CUTOFF and re.search(
            r"(?<![\w-])GVourvachakis(?![\w-])", re.sub(r"https?://[^\s)<>]+", "", row["title"] + "\n" + (row["body"] or "")), re.I
        ):
            stops.append((kind, row["number"], row["html_url"], row["title"], row["body"]))
    for kind, field, response in (
        ("issue_comment", "issue_url", comments_f.result()),
        ("review_comment", "pull_request_url", review_comments_f.result()),
    ):
        for row in response:
            if row["updated_at"] > CUTOFF:
                number = int(row[field].rsplit("/", 1)[-1])
                login = row["user"]["login"]
                report(kind, number, login, row["updated_at"], row["html_url"])
                check_review_or_comment(kind, number, login, row["created_at"], row["html_url"], row["body"])
    prs = reviews_f.result()["data"]["repository"]["pullRequests"]
    assert not prs["pageInfo"]["hasNextPage"]
    for pr in prs["nodes"]:
        assert not pr["reviews"]["pageInfo"]["hasNextPage"]
        for row in pr["reviews"]["nodes"]:
            at = row["updatedAt"] or row["submittedAt"] or ""
            if at > CUTOFF:
                login = (row["author"] or {}).get("login", "")
                report("review", pr["number"], login, at, row["url"])
                check_review_or_comment("review", pr["number"], login, row["submittedAt"] or "", row["url"], row["body"])
    print("updated", counts)
    newest = max((x for x in issues if "pull_request" in x), key=lambda x: x["number"])
    print("latest PR", newest["number"], newest["state"], newest["html_url"])
    print("open PRs", [(x["number"], x["html_url"]) for x in issues if "pull_request" in x and x["state"] == "open"])
    print("newest tag", [(x["name"], x["commit"]["sha"]) for x in tag_f.result()])
    print("Pavlov stops:", stops)
    raise SystemExit(bool(stops))

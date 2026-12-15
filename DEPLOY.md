# Deploying to Cloud Run with hard spend limits

The result is a public URL that refreshes itself twice a week (Tuesday and Friday 06:00 UTC).
It is built so that even sustained abuse stays inside Google's free tier, and a spend cap
pauses the service if anything does start to cost money.

## How spend is limited

| Layer | What it does | Where |
|---|---|---|
| App quotas | 60 requests/minute, 1,000/day across all users; plans one at a time, 30/day. Excess gets HTTP 429. With 1 instance these counters are global. | `fpl/api.py` |
| Worst case under abuse | 30 plans x ~90 vCPU-s x 30 days = ~81k vCPU-s, under the free 180k. 1,000 requests/day x ~75 KB max = ~2 GB/month outbound, about $0.12 past the free 1 GB. | (math) |
| Cloud Run | `--max-instances 1`, scale to zero, CPU billed only during requests, no startup boost, 1 GiB memory | `deploy.yml` |
| Spend cap ($1) | Google pauses Cloud Run for the rest of the month once estimated Cloud Run cost passes $1. Nothing is deleted, and it resets on the 1st. | step 6 below |
| Alert budget ($1) | Emails you at 50/90/100% of $1 for the *whole project* (covers the meters the cap doesn't) | step 6 below |
| Logs | Request logs excluded (a flood can't bill logging); app access log off | step 5, `Dockerfile` |
| Image storage | Registry keeps only the latest image (~300 MB, under the free 0.5 GB) | step 3 |
| Credentials | No keys anywhere. GitHub signs in with short-lived tokens, and only from `main` of this repo. The app's own identity has **no** permissions. | step 4 |

Honest limits:
- The spend cap acts on *estimated* cost and isn't instant. Overage between the trigger and
  the pause is billed. The app quotas keep that worst case to cents.
- Max instances is honored as a priority, but Google says a sudden surge can briefly create an
  extra instance.
- One heavy user can use up the daily quotas, making the app say "try again tomorrow". That is
  the trade-off for a bill that can't grow.

## Your steps (about 20 minutes)

### 1. Project and billing (browser)
1. Go to https://console.cloud.google.com and create a project, e.g. `fpl-engine`. Note its
   **Project ID**.
2. Go to Billing and link a billing account to the project (this is where the card goes).
   Charges stay at $0 within the free tier.

### 2. Open Cloud Shell
Click the terminal icon (top right of the console, "Activate Cloud Shell"). Paste everything
below into it. Set your project ID on the first line:

```bash
P=your-project-id
R=us-central1
REPO=pranav797/fpl-engine
gcloud config set project $P
N=$(gcloud projects describe $P --format='value(projectNumber)')
gcloud services enable run.googleapis.com artifactregistry.googleapis.com \
  iam.googleapis.com iamcredentials.googleapis.com sts.googleapis.com
```

### 3. Image registry that keeps one image
```bash
gcloud artifacts repositories create fpl --repository-format=docker --location=$R
cat > policy.json <<'EOF'
[
  {"name": "keep-latest", "action": {"type": "Keep"}, "mostRecentVersions": {"keepCount": 1}},
  {"name": "delete-older", "action": {"type": "Delete"}, "condition": {"tagState": "any"}}
]
EOF
gcloud artifacts repositories set-cleanup-policies fpl --location=$R --policy=policy.json --no-dry-run
```

### 4. Identities (least privilege, no keys)
```bash
# the app runs as this: no roles at all
gcloud iam service-accounts create fpl-runtime --display-name="fpl-engine runtime (no permissions)"
# GitHub deploys as this
gcloud iam service-accounts create deployer --display-name="GitHub deployer"
D=deployer@$P.iam.gserviceaccount.com
gcloud projects add-iam-policy-binding $P --member=serviceAccount:$D --role=roles/run.admin
gcloud artifacts repositories add-iam-policy-binding fpl --location=$R \
  --member=serviceAccount:$D --role=roles/artifactregistry.writer
gcloud iam service-accounts add-iam-policy-binding fpl-runtime@$P.iam.gserviceaccount.com \
  --member=serviceAccount:$D --role=roles/iam.serviceAccountUser

# let GitHub Actions from this repo's main branch (only) act as the deployer
gcloud iam workload-identity-pools create github --location=global --display-name=GitHub
gcloud iam workload-identity-pools providers create-oidc fpl-engine --location=global \
  --workload-identity-pool=github --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref \
  --attribute-condition="assertion.repository=='$REPO' && assertion.ref=='refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding $D --role=roles/iam.workloadIdentityUser \
  --member=principalSet://iam.googleapis.com/projects/$N/locations/global/workloadIdentityPools/github/attribute.repository/$REPO

echo "GCP_PROJECT=$P"
echo "GCP_WIF_PROVIDER=projects/$N/locations/global/workloadIdentityPools/github/providers/fpl-engine"
```

### 5. Don't log request floods
```bash
gcloud logging sinks update _Default \
  --add-exclusion='name=cloud-run-requests,filter=LOG_ID("run.googleapis.com/requests")'
```

### 6. Spend cap + alert (browser)
Go to **Billing → Budgets & alerts → Create budget**:
1. **Spend cap:** choose *Spend cap enforcement*, name it `cloud-run-cap`. Scope: your project,
   service **Cloud Run**. Target amount **$1**. Finish.
2. **Alert:** create a second budget with *Alerts only*, name it `project-alert`. Scope: your
   project, all services. Amount **$1**. Keep the 50/90/100% thresholds and email alerts.
   Finish.

### 7. Connect GitHub
Copy the two `echo` lines from step 4 into the repo's **Settings → Secrets and variables →
Actions → Variables** tab as `GCP_PROJECT` and `GCP_WIF_PROVIDER`. These are identifiers, not
secrets. Or send them over and they'll be set for you with `gh`.

### 8. First deploy
In GitHub go to **Actions → deploy → Run workflow**. When it's green, get the URL:
```bash
gcloud run services describe fpl-engine --region=$R --format='value(status.url)'
```

## If the cap triggers
The site returns errors until the 1st of next month, when the cap resets by itself. To restore
it sooner, edit the `cloud-run-cap` budget and choose **Lift spend cap** (takes up to an hour).
Then check the Billing reports to see what triggered it.

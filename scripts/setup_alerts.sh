#!/usr/bin/env bash
# Cloud Monitoring alerting for ResearchPulse (MS4). Usage: just setup-alerts   (safe to re-run: updates in place)
#
# Reads from .env: GCP_PROJECT   project that runs the Cloud Run services and the Vertex AI jobs
#                  GCP_REGION    Cloud Run region
#                  ALERT_EMAIL   where the alert e-mails go
#
# Who runs this: your own gcloud login with roles/monitoring.editor and roles/logging.configWriter on the project.
# Needs the gcloud alpha component for alert policies (`gcloud components install alpha`, or the
# google-cloud-cli-alpha package).
#
# What it creates (all names start with researchpulse, so a re-run finds and updates them):
#   notification channel  "ResearchPulse alerts" -> e-mail to ALERT_EMAIL
#   log-based metrics     researchpulse_api_errors        api log lines with severity >= ERROR (5xx, exceptions)
#                         researchpulse_data_freshness    api WARNINGs "data is stale" / "warehouse ... is newer"
#                         researchpulse_model_monitoring  WARNINGs "model monitoring: ..." from the trends stage
#                                                         (Vertex AI job) or the api (/api/meta)
#   uptime checks         api /health and the frontend /, every 15 min from 3 regions
#   alert policies        one per metric above (fires on any matching line in 5 min, auto-closes after 30 min)
#                         + one per uptime check (failing for 10 min)
#
# Cost: log-based metrics, alert policies and uptime checks are within the free tier at this volume. Cloud Run
# bills CPU only while a request is processed (default), so the uptime pings cost a few cold starts, no idle time.
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${ALERT_EMAIL:?set ALERT_EMAIL in .env}"
P="--project=$GCP_PROJECT"
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT

gcloud services enable monitoring.googleapis.com logging.googleapis.com $P

# ---------------------------------------------------------------- notification channel
CHANNEL=$(gcloud alpha monitoring channels list $P --filter='displayName="ResearchPulse alerts"' --format='value(name)' | head -1)
if [ -z "$CHANNEL" ]; then
  CHANNEL=$(gcloud alpha monitoring channels create $P --display-name="ResearchPulse alerts" --type=email \
    --channel-labels=email_address="$ALERT_EMAIL" --format='value(name)')
fi
echo "notification channel: $CHANNEL ($ALERT_EMAIL)"

# ---------------------------------------------------------------- log-based metrics
API='resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api"'
metric() {  # name, description, filter
  if gcloud logging metrics describe "$1" $P >/dev/null 2>&1; then
    gcloud logging metrics update "$1" $P --description="$2" --log-filter="$3" >/dev/null
  else
    gcloud logging metrics create "$1" $P --description="$2" --log-filter="$3" >/dev/null
  fi
  echo "log metric: $1"
}
metric researchpulse_api_errors "api log lines with severity >= ERROR (5xx, unhandled exceptions)" \
  "$API AND severity>=ERROR"
metric researchpulse_data_freshness "data freshness WARNINGs of the api (stale snapshot, warehouse newer than snapshot)" \
  "$API AND severity=WARNING AND (jsonPayload.message:\"data is stale\" OR jsonPayload.message:\"is newer than the served trends snapshot\")"
# Vertex AI jobs log plain text (textPayload), Cloud Run logs JSON (jsonPayload.message): match both
metric researchpulse_model_monitoring "model monitoring WARNINGs (input / prediction drift, low realized precision)" \
  "(resource.type=\"ml_job\" OR resource.type=\"cloud_run_revision\") AND severity=WARNING AND (textPayload:\"model monitoring:\" OR jsonPayload.message:\"model monitoring:\")"

# ---------------------------------------------------------------- alert policies
policy() {  # display name, policy json file
  local name; name=$(gcloud alpha monitoring policies list $P --filter="displayName=\"$1\"" --format='value(name)' | head -1)
  if [ -n "$name" ]; then
    gcloud alpha monitoring policies update "$name" $P --policy-from-file="$2" >/dev/null
  else
    gcloud alpha monitoring policies create $P --policy-from-file="$2" >/dev/null
  fi
  echo "alert policy: $1"
}
log_condition() {  # metric name, resource type
  cat <<EOF
{"displayName": "$1 on $2", "conditionThreshold": {
  "filter": "metric.type=\"logging.googleapis.com/user/$1\" AND resource.type=\"$2\"",
  "aggregations": [{"alignmentPeriod": "300s", "perSeriesAligner": "ALIGN_SUM", "crossSeriesReducer": "REDUCE_SUM"}],
  "comparison": "COMPARISON_GT", "thresholdValue": 0, "duration": "0s", "trigger": {"count": 1}}}
EOF
}
log_policy() {  # display name, documentation, conditions json (comma separated)
  cat > "$TMP/p.json" <<EOF
{"displayName": "$1", "combiner": "OR", "conditions": [$3],
 "documentation": {"content": "$2", "mimeType": "text/markdown"},
 "alertStrategy": {"autoClose": "1800s"}, "notificationChannels": ["$CHANNEL"]}
EOF
  policy "$1" "$TMP/p.json"
}
log_policy "ResearchPulse: api errors" \
  "The api logged ERROR lines (5xx or an unhandled exception). Logs Explorer: severity>=ERROR on researchpulse-api; see docs/monitoring.md." \
  "$(log_condition researchpulse_api_errors cloud_run_revision)"
log_policy "ResearchPulse: data freshness" \
  "The served trends snapshot is stale or older than the warehouse: did the nightly run or the training pipeline fail? Check just nightly-status and GET /api/meta (freshness)." \
  "$(log_condition researchpulse_data_freshness cloud_run_revision)"
log_policy "ResearchPulse: model monitoring" \
  "Input drift, prediction drift or low realized precision@k of the trend model. Details: GET /api/meta (model_monitoring) and trends/<sid>/monitoring.json; W&B summary monitoring/*." \
  "$(log_condition researchpulse_model_monitoring ml_job), $(log_condition researchpulse_model_monitoring cloud_run_revision)"

# ---------------------------------------------------------------- uptime checks + their policies
uptime() {  # display name, service, path
  local host check
  host=$(gcloud run services describe "$2" $P --region="$GCP_REGION" --format='value(status.url)' | sed 's#https://##')
  [ -n "$host" ] || { echo "skip uptime check $1: service $2 not deployed"; return; }
  check=$(gcloud monitoring uptime list-configs $P --filter="displayName=\"$1\"" --format='value(name)' | head -1)
  if [ -z "$check" ]; then
    gcloud monitoring uptime create "$1" $P --resource-type=uptime-url \
      --resource-labels=host="$host",project_id="$GCP_PROJECT" --protocol=https --path="$3" \
      --period=15 --timeout=60 >/dev/null
    check=$(gcloud monitoring uptime list-configs $P --filter="displayName=\"$1\"" --format='value(name)' | head -1)
  fi
  echo "uptime check: $1 -> https://$host$3"
  cat > "$TMP/u.json" <<EOF
{"displayName": "ResearchPulse: $1 failing", "combiner": "OR", "conditions": [{
  "displayName": "$1 failing", "conditionThreshold": {
  "filter": "metric.type=\"monitoring.googleapis.com/uptime_check/check_passed\" AND resource.type=\"uptime_url\" AND metric.label.check_id=\"${check##*/}\"",
  "aggregations": [{"alignmentPeriod": "1200s", "perSeriesAligner": "ALIGN_NEXT_OLDER",
                    "crossSeriesReducer": "REDUCE_COUNT_FALSE", "groupByFields": ["resource.label.*"]}],
  "comparison": "COMPARISON_GT", "thresholdValue": 1, "duration": "600s", "trigger": {"count": 1}}}],
 "documentation": {"content": "$2 does not answer $3 from at least 2 regions. Cloud Run console -> $2 -> Logs.", "mimeType": "text/markdown"},
 "alertStrategy": {"autoClose": "1800s"}, "notificationChannels": ["$CHANNEL"]}
EOF
  policy "ResearchPulse: $1 failing" "$TMP/u.json"
}
uptime "researchpulse-api-health" researchpulse-api /health
uptime "researchpulse-frontend" researchpulse-frontend /

echo "done. Cloud Console -> Monitoring -> Alerting shows the policies; test one with: just smoke-cloud (no alert) or"
echo "  curl \"\$(gcloud run services describe researchpulse-api $P --region=$GCP_REGION --format='value(status.url)')/api/topics/999\"  (404 = WARNING only, no alert)"

#!/bin/sh
set -e

WEBHOOK_FILE=/tmp/slack_webhook_url

if [ -z "$SLACK_WEBHOOK_URL" ]; then
  echo "WARNING: SLACK_WEBHOOK_URL is not set; Slack alerts will not fire." >&2
  echo "https://hooks.slack.com/services/placeholder" > "$WEBHOOK_FILE"
else
  echo "$SLACK_WEBHOOK_URL" > "$WEBHOOK_FILE"
fi

exec /bin/alertmanager "$@"

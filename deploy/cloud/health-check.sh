set -e
URL="${1:?Public HTTPS base URL required}"
curl --fail --show-error --silent --max-time 10 "$URL/health"
printf '\n'
curl --fail --show-error --silent --max-time 10 "$URL/ready"
printf '\n'

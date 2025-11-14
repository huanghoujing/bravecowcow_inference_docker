set -e

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
CONTAINER_TAG="bravecowcow"
sudo docker build --build-arg UID=$(id -u) --no-cache --platform=linux/amd64 -t "$CONTAINER_TAG" "$SCRIPT_DIR"

# Example Output:
# REPOSITORY      TAG       IMAGE ID       CREATED          SIZE
# bravecowcow   latest    fd430bd7380a   13 minutes ago   6.46GB
sudo docker images

